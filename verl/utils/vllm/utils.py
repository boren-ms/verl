# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


from msgspec import field
from packaging import version as vs

try:
    from vllm.lora.lora_model import LoRAModel
except ImportError:
    from vllm.lora.models import LoRAModel

from vllm.lora.request import LoRARequest
from vllm.lora.utils import get_adapter_absolute_path
from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager

from verl.third_party.vllm import get_version


class TensorLoRARequest(LoRARequest):
    peft_config: dict = field(default=None)
    lora_tensors: dict = field(default=None)


def _on_other_pp_rank(model, name: str) -> bool:
    """True when ``name`` lies under a ``PPMissingLayer`` (owned by another pipeline-parallel rank)."""
    from vllm.model_executor.models.utils import PPMissingLayer

    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        try:
            module = model.get_submodule(".".join(parts[:i]))
        except AttributeError:
            return False
        if isinstance(module, PPMissingLayer):
            return True
    return False


def _is_moe(wrapper) -> bool:
    from vllm.lora import layers

    return isinstance(wrapper, getattr(layers, "FusedMoEWithLoRA", ()))


def _is_3d_moe(wrapper) -> bool:
    from vllm.lora import layers

    return isinstance(wrapper, getattr(layers, "FusedMoE3DWithLoRA", ()))


def moe_lora_names(manager) -> set[str]:
    """Names below fused MoE LoRA layers that ``manager`` actually loads.

    vLLM packs a 2D ``FusedMoEWithLoRA`` from ``manager.packed_modules[experts]`` (one entry per
    expert and sub-module, built from the model's expert structure). A 3D ``FusedMoE3DWithLoRA``
    reads the pair ``experts`` (own name, down_proj) + ``experts.base_layer`` (gate_up_proj); the
    pair is checked by ``malformed_lora_modules``. Not supported (reported): ``experts.base_layer``
    under a 2D layer (mixed MoE LoRA format), per-expert names under a 3D layer.
    """
    names: set[str] = set()
    for name, layer in manager.modules.items():
        if _is_moe(layer):
            names.update([f"{name}.base_layer"] if _is_3d_moe(layer) else manager.packed_modules.get(name, ()))
    return names


def unwrapped_lora_modules(
    adapter_modules, wrapped_modules, packed_modules_mapping, model=None, moe_names=()
) -> list[str]:
    """Adapter modules that have no vLLM LoRA layer to load into on this rank (sorted).

    ``LoRAModelManager.activate_adapter`` only visits wrapped modules, so an adapter module
    with neither its own wrapper, a packed owner (``q_proj`` -> ``qkv_proj``) nor a place in a
    fused MoE layer (``moe_names``, see ``moe_lora_names``: in-range expert ids and known
    sub-modules only) is dropped silently. ``adapter_modules`` are vLLM-side names (after
    ``hf_to_vllm_mapper``). With ``model``, modules under a ``PPMissingLayer`` belong to another
    pipeline-parallel rank and are not reported.
    """
    wrapped = set(wrapped_modules)
    moe_names = set(moe_names)
    owners: dict[str, list[str]] = {}
    for owner, subs in (packed_modules_mapping or {}).items():
        for sub in subs:
            owners.setdefault(sub, []).append(owner)
    missing = []
    for name in adapter_modules:
        if name in wrapped or name in moe_names:
            continue
        parent, _, leaf = name.rpartition(".")
        if any(f"{parent}.{owner}" in wrapped for owner in owners.get(leaf, [])):
            continue
        if model is not None and _on_other_pp_rank(model, name):
            continue
        missing.append(name)
    return sorted(missing)


def colliding_lora_tensors(tensor_names, weights_mapper=None) -> list[str]:
    """Adapter tensors that map to the same vLLM LoRA weight (sorted messages).

    ``LoRAModel.from_lora_tensors`` keys each tensor by its mapped module name and lora_A / lora_B,
    so a later tensor silently replaces an earlier one (e.g. ``experts.base_layer.lora_A`` and
    ``experts.lora_A`` when the model's ``hf_to_vllm_mapper`` strips ``base_layer.``).
    """
    from vllm.lora.utils import is_base_embedding_weights, parse_fine_tuned_lora_name

    seen: dict[tuple[str, bool], list[str]] = {}
    for t in tensor_names:
        if not is_base_embedding_weights(t):
            seen.setdefault(parse_fine_tuned_lora_name(t, weights_mapper), []).append(t)
    return sorted(f"{m} lora_{'A' if a else 'B'}: {sorted(ts)}" for (m, a), ts in seen.items() if len(ts) > 1)


def malformed_lora_modules(loras, packed_modules_mapping, wrapped_modules=None) -> list[str]:
    """Adapter modules vLLM would silently load as a zero delta, overwrite or never apply (sorted messages).

    A module with only one of lora_A / lora_B (``set_lora`` keeps zeros for the other half); a
    packed owner given together with its own sub-modules (``in_proj_qkvz`` and ``in_proj_z``: the
    packing of the sub-modules replaces the owner's weights); a module whose own LoRA layer wraps a
    base weight that is not 2-D (e.g. a conv kernel read directly by the kernel: a linear delta
    B @ A cannot be added to it, and the wrapper's LoRA path is never run); a 3D MoE LoRA that is
    not the complete pair ``experts`` + ``experts.base_layer`` (vLLM skips a lone half).
    """
    bad = []
    for name, w in loras.items():
        layer = (wrapped_modules or {}).get(name)
        if _is_moe(layer) and not _is_3d_moe(layer):
            bad.append(f"{name}: a 2D MoE LoRA layer loads only per-expert names ({name}.<expert>.<proj>)")
        if _is_3d_moe((wrapped_modules or {}).get(name)) and f"{name}.base_layer" not in loras:
            bad.append(f"{name}: 3D MoE LoRA without {name}.base_layer (gate_up_proj)")
        if name.endswith(".base_layer") and _is_3d_moe((wrapped_modules or {}).get(name[: -len(".base_layer")])):
            if name[: -len(".base_layer")] not in loras:
                bad.append(f"{name}: 3D MoE LoRA without {name[: -len('.base_layer')]} (down_proj)")
        layer = (wrapped_modules or {}).get(name)
        weight = getattr(getattr(layer, "base_layer", None), "weight", None)
        if weight is not None and not _is_moe(layer) and weight.dim() != 2:
            bad.append(
                f"{name}: vLLM cannot apply this LoRA (base weight shape {tuple(weight.shape)} is not a 2-D "
                "linear weight; a linear B @ A delta cannot be added to it and would have no effect)"
            )
        if w.lora_a is None or w.lora_b is None:
            bad.append(f"{name}: lora_{'A' if w.lora_a is None else 'B'} missing")
        parent, _, leaf = name.rpartition(".")
        prefix = f"{parent}." if parent else ""
        subs = [s for s in (packed_modules_mapping or {}).get(leaf, []) if s != leaf and f"{prefix}{s}" in loras]
        if subs:
            bad.append(f"{name}: packed owner given together with its sub-modules {subs}")
    return sorted(bad)


class VLLMHijack:
    @staticmethod
    def hijack():
        def hijack__load_adapter(self, lora_request: TensorLoRARequest) -> LoRAModel:
            """
            based on vllm.lora.worker_manager.WorkerLoRAManager._load_adapter, support load adapter with lora tensors

            Reason:
            VLLM does not support adding LoRA from tensors directly. It only supports adding LoRA via file paths.
            To synchronize the LoRA tensors of the actor model, we need to find a workaround to enable VLLM to
            load memory-based LoRA tensors.
            """
            try:
                supported_lora_modules = self._adapter_manager.supported_lora_modules
                packed_modules_mapping = self._adapter_manager.packed_modules_mapping
                expected_lora_modules: list[str] = []
                for module in supported_lora_modules:
                    if module in packed_modules_mapping:
                        expected_lora_modules.extend(packed_modules_mapping[module])
                    else:
                        expected_lora_modules.append(module)

                expected_lora_modules = list(set(expected_lora_modules))

                lora_tensors = None
                from vllm.lora.peft_helper import PEFTHelper

                if isinstance(lora_request, TensorLoRARequest):
                    peft_config = lora_request.peft_config
                    lora_tensors = lora_request.lora_tensors
                    peft_helper = PEFTHelper.from_dict(peft_config)
                else:
                    lora_path = get_adapter_absolute_path(lora_request.lora_path)

                    peft_helper = PEFTHelper.from_local_dir(lora_path, self.max_position_embeddings)

                # Validates the LoRA configuration against requirements before
                # loading weights, throwing an exception if validation fails.
                peft_helper.validate_legal(self.lora_config)

                # For some models like Qwen2VL, we need to use hf_to_vllm_mapper
                # to ensure correct loading of lora weights.
                model = self._adapter_manager.model
                hf_to_vllm_mapper = None
                if hasattr(model, "hf_to_vllm_mapper") and model.hf_to_vllm_mapper is not None:
                    hf_to_vllm_mapper = model.hf_to_vllm_mapper
                    if is_version_ge(minver="0.25.0"):
                        hf_to_vllm_mapper = hf_to_vllm_mapper.get_unstacked_mapper()

                lora_request_kwargs = {
                    "peft_helper": peft_helper,
                    "lora_model_id": lora_request.lora_int_id,
                    "device": "cpu",
                    "dtype": self.lora_config.lora_dtype,
                    "weights_mapper": hf_to_vllm_mapper,
                }
                if hasattr(self, "embedding_padding_modules"):
                    lora_request_kwargs["embedding_modules"] = self.embedding_modules
                    lora_request_kwargs["embedding_padding_modules"] = self.embedding_padding_modules
                else:
                    lora_request_kwargs["model_vocab_size"] = self.vocab_size
                if hasattr(self.lora_config, "lora_extra_vocab_size"):
                    lora_request_kwargs["target_embedding_padding"] = (
                        self.vocab_size + self.lora_config.lora_extra_vocab_size
                    )
                if isinstance(lora_request, TensorLoRARequest):
                    colliding = colliding_lora_tensors(lora_tensors, hf_to_vllm_mapper)
                    if colliding:
                        raise ValueError(
                            f"{len(colliding)} LoRA weights are given by more than one adapter tensor "
                            f"(one would silently replace the other): {colliding[:8]}"
                        )
                    lora = self._lora_model_cls.from_lora_tensors(
                        tensors=lora_tensors,
                        **lora_request_kwargs,
                    )
                else:
                    lora = self._lora_model_cls.from_local_checkpoint(
                        lora_path,
                        expected_lora_modules,
                        **lora_request_kwargs,
                    )
            except Exception:
                raise

            malformed = malformed_lora_modules(
                lora.loras, self._adapter_manager.packed_modules_mapping, self._adapter_manager.modules
            )
            if malformed:
                raise ValueError(f"{len(malformed)} malformed LoRA adapter modules: {malformed[:8]}")

            dropped = unwrapped_lora_modules(
                lora.loras,
                self._adapter_manager.modules,
                self._adapter_manager.packed_modules_mapping,
                model=self._adapter_manager.model,
                moe_names=moe_lora_names(self._adapter_manager),
            )
            if dropped:
                raise ValueError(
                    f"{len(dropped)} LoRA adapter modules have no LoRA layer in vLLM and would be silently "
                    f"ignored (check the model's packed_modules_mapping / LoRA support): {dropped[:8]}"
                )

            if getattr(lora, "extra_vocab_size", 0) > getattr(self.lora_config, "lora_extra_vocab_size", 0):
                raise ValueError(
                    f"LoRA added vocab size {lora.extra_vocab_size} is greater than lora_extra_vocab_size "
                    f"{self.lora_config.lora_extra_vocab_size}."
                )
            return lora

        def do_hijack(target_cls, target_method_name, hooking_method):
            setattr(target_cls, target_method_name, hooking_method)

        do_hijack(LRUCacheWorkerLoRAManager, "_load_adapter", hijack__load_adapter)


def is_version_ge(pkg: str = "vllm", minver: str = "0.7.3"):
    """check if the package version is greater than or equal to the minimum version"""
    return vs.parse(get_version(pkg)) >= vs.parse(minver)


# Whether the installed vLLM ships ``BaseLayerWithLoRA.load_weights`` (landed in
# #39935 / ``b50fdebce0``). On newer vLLM the LoRA layer's ``load_weights``
# delegates to ``AutoWeightsLoader(base_layer)`` and expects inner names without
# ``.base_layer.``; on released vLLM (False) the model's ``load_weights``
# recurses into the ``base_layer`` child and matches the suffixed name.
_HAS_LORA_LOAD_WEIGHTS = False

try:
    from vllm.lora.layers.base import BaseLayerWithLoRA

    _HAS_LORA_LOAD_WEIGHTS = "load_weights" in BaseLayerWithLoRA.__dict__
except ImportError:
    pass


def resolve_weight_name(model, name: str, model_weight_names: set[str]) -> str:
    """Reconcile an incoming weight-sync name with the live vLLM namespace.

    Toggles one ``.base_layer`` segment (strip it for non-LoRA-wrapped modules
    on all vLLM versions and for LoRA-wrapped modules on newer vLLM; add it for
    LoRA-wrapped leaves on released vLLM) and routes packed routed-expert
    aliases under the LoRA ``base_layer`` so ``AutoWeightsLoader`` reaches
    ``MoERunner.load_weights``.

    The mapper / ``packed_modules_mapping`` are consulted only to *decide* the
    toggle; the return is always the unmapped name (vLLM's ``load_weights`` does
    the stacking -- returning a mapped name would double-map, e.g.
    ``in_proj_qkvz`` -> ``in_proj_qkvzz``, corrupting shard_id).
    """
    mapper = getattr(model, "hf_to_vllm_mapper", None)
    packed = getattr(model, "packed_modules_mapping", None) or {}
    leaf = name.rsplit(".", 1)[-1]
    is_leaf = leaf in {"weight", "bias"} or leaf.endswith(("_weight", "_bias"))

    def _exists(candidate: str) -> bool:
        if candidate in model_weight_names:
            return True
        if mapper is not None:
            mapped = mapper.apply_list([candidate])
            mapped = mapped[0] if mapped else candidate
            if mapped != candidate and mapped in model_weight_names:
                return True
        # Packed-owner lookup (q/k/v -> qkv) via packed_modules_mapping.
        # Hoisted out of the mapper guard so models with
        # packed_modules_mapping but no hf_to_vllm_mapper (e.g. Llama) also
        # reach it.
        if packed and "." in candidate:
            parts = candidate.split(".")
            mi = -3 if len(parts) >= 3 and parts[-2] == "base_layer" else -2
            if -mi <= len(parts):
                # packed is {owner: [unpacked,...]}; invert to {unpacked: owner}.
                rev = {u: p for p, us in packed.items() for u in us}
                owner = rev.get(parts[mi])
                for pn in (owner,) if owner else ():
                    pp = parts.copy()
                    pp[mi] = pn
                    joined = ".".join(pp)
                    if joined in model_weight_names:
                        return True
                    if mapper is not None:
                        mp = mapper.apply_list([joined])
                        mp = mp[0] if mp else joined
                        if mp != candidate and mp in model_weight_names:
                            return True
        return False

    # Strip ``.base_layer.``: the check is *per-name*, not model-wide. A mixed
    # model (e.g. Qwen3.5-VL with LoRA) has ``.base_layer.`` params on the
    # LoRA-wrapped language layers but NOT on the vision merger. The suffix
    # must be stripped when this name's ``base_layer`` isn't a real child, and
    # kept on released vLLM when it is (the loader recurses into ``base_layer``);
    # ``_exists`` consults the mapper's prefix rewrites so a Bridge-exported
    # prefix (``model.language_model.``) is reconciled against the live vLLM
    # namespace (``language_model.model.``) before checking.
    if ".base_layer." in name:
        parent, _, _ = name.partition(".base_layer.")
        parent_has_base_layer = _exists(parent + ".base_layer.weight") or any(
            n.startswith(parent + ".base_layer.") for n in model_weight_names
        )
        if not parent_has_base_layer or _HAS_LORA_LOAD_WEIGHTS:
            return name.replace(".base_layer.", ".", 1)

    if _exists(name):
        return name

    # Packed routed-expert alias: route under the LoRA base_layer so
    # AutoWeightsLoader reaches MoERunner.load_weights (FusedMoE3DWithLoRA has no
    # load_weights itself). Only for non-leaf, non-routed names.
    marker = ".mlp.experts."
    idx = name.find(marker)
    if idx != -1:
        tail = name[idx + len(marker) :]
        if (
            tail
            and ".base_layer." not in tail
            and not is_leaf
            and any("mlp.experts.base_layer." in n for n, _ in model.named_parameters(remove_duplicate=False))
        ):
            return name.replace(marker, marker + "base_layer.", 1)

    if ".mlp.experts.base_layer." in name and not is_leaf:
        stripped = name.replace(".base_layer.", ".", 1)
        if _exists(stripped):
            return stripped

    # Leaf weight/bias: on vLLM versions without BaseLayerWithLoRA.load_weights,
    # add ``.base_layer.`` so AutoWeightsLoader recurses into the base_layer
    # child; on newer vLLM, the strip above already handled it.
    if is_leaf:
        if not _HAS_LORA_LOAD_WEIGHTS and ".base_layer." not in name:
            prefix, lf = name.rsplit(".", 1)
            alt = f"{prefix}.base_layer.{lf}"
            if alt != name and _exists(alt):
                return alt

    return name
