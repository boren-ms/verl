# Copyright 2026 Bo Ren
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
"""Qwen ASR rollout using main's agent/LLM-client and TransferQueue interfaces."""

import asyncio
import copy
import json
import os
import time
from collections import OrderedDict
from uuid import uuid4

import ray
import torch

from recipe.phimm.agentic.context_prompt import (
    DEFAULT_CONTEXT_MODE,
    DEFAULT_MAX_BIAS_TERMS,
    ContextPrompt,
    context_options,
    context_source,
)
from recipe.phimm.agentic.details import expand_segments, validation_detail
from recipe.phimm.agentic.distill import format_header_split, mask_format_tokens, opd_teacher_path, teacher_prefix_ids
from recipe.phimm.agentic.sampling import sampling_params_for_row
from recipe.phimm.agentic.scoring import score_response
from recipe.phimm.agentic.segment_cf import cf_alpha, cf_applies, cf_beta, counterfactual_scores
from recipe.phimm.reward.asr_response import get_hyp_text
from recipe.phimm.utils.audio import load_audio
from verl.audio_source import AUDIO_AUGMENT_FIELDS, audio_spec_source, parse_audio_spec
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, DictConfigWrap, register
from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopManagerTQ, AgentLoopWorkerTQBase
from verl.utils.profiler import simple_timer

_PREPROCESS_CACHE_SIZE = 1024
_preprocess_cache: "OrderedDict[tuple, asyncio.Task]" = OrderedDict()


def _audio_source_key(row):
    """Hashable identity of a row's audio when loading it is deterministic, else None.

    Inline audio is not keyed, and neither is any source carrying augmentation settings: those
    resample random settings / noise seeds on every load, so each request must keep its own draw.
    """
    if row.get("audio") is not None or row.get("sr") is not None:
        return None
    source = row.get("audio_path") or row.get("audio_file") or row.get("audio_chunk")
    if not isinstance(source, str | dict) or not source:
        return None
    nested_source = source
    try:
        # Match _load_audio_source: every JSON envelope can enclose another one.
        while (spec := parse_audio_spec(nested_source)) is not None:
            if spec.keys() & AUDIO_AUGMENT_FIELDS:
                return None
            nested_source = audio_spec_source(spec)
    except ValueError:
        return None
    return json.dumps(source, sort_keys=True, default=str)


async def _shared(key, compute):
    """Run ``compute`` once per key in this worker; concurrent and later callers share its result.

    The n sampled requests and the greedy request of one prompt carry the same audio and text, and
    loading plus feature extraction are deterministic, so sharing the result does not change inputs.
    """
    if key is None or os.environ.get("ASR_PREPROCESS_CACHE", "0") != "1":
        return await compute()
    key = (id(asyncio.get_running_loop()), *key)
    task = _preprocess_cache.get(key)
    if task is None:
        task = asyncio.ensure_future(compute())
        _preprocess_cache[key] = task
        while len(_preprocess_cache) > _PREPROCESS_CACHE_SIZE:
            _preprocess_cache.popitem(last=False)
    else:
        _preprocess_cache.move_to_end(key)
    try:
        return await asyncio.shield(task)
    except BaseException:
        if task.done() and _preprocess_cache.get(key) is task:
            del _preprocess_cache[key]
        raise


def _copy_features(inputs):
    """Per-request copy so no two outputs share (and could mutate) the same tensors."""
    out = copy.copy(inputs)
    for name, value in inputs.items():
        out[name] = value.clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value)
    return out


@register("asr")
class ASRAgentLoop(AgentLoopBase):
    async def generate_row(self, row, sampling_params, *, validate, previous_context=""):
        """Preserve the source recipe's chat template and audio processor."""
        cache_enabled = os.environ.get("ASR_PREPROCESS_CACHE", "0") == "1"
        source_key = _audio_source_key(row) if cache_enabled else None
        max_dur = self.config.data.max_audio_dur
        audio = await _shared(
            None if source_key is None else ("audio", source_key, max_dur),
            lambda: asyncio.to_thread(load_audio, row, max_dur),
        )
        chat = self.processor if getattr(self.processor, "chat_template", None) else self.tokenizer
        messages = row[self.config.data.prompt_key]
        if previous_context:
            messages = copy.deepcopy(messages)
            for message in reversed(messages):
                if message["role"] == "user":
                    message["content"] += f"\n{previous_context}"
                    break
            else:
                raise ValueError("ASR previous context requires a user prompt")
        text = chat.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            **dict(self.config.data.get("apply_chat_template_kwargs", {})),
        )
        inputs = await _shared(
            None if source_key is None else ("features", source_key, max_dur, text),
            lambda: asyncio.to_thread(self.processor, text=[text], audios=[audio], return_tensors="pt"),
        )
        if cache_enabled:
            inputs = _copy_features(inputs)
        prompt_ids = inputs["input_ids"][0].tolist()
        if len(prompt_ids) > self.rollout_config.prompt_length:
            raise ValueError(f"Audio prompt has {len(prompt_ids)} tokens; limit={self.rollout_config.prompt_length}")
        # Retain the acoustic features for actor postprocessing instead of
        # extracting them again after generation. vLLM still receives waveform.
        inputs.pop("input_ids")
        inputs.pop("attention_mask", None)
        # vLLM V1 replaces the text's <audio> marker itself, just as in the
        # source rollout's raw_prompt_ids. Keep HF-expanded IDs for training.
        inference_prompt_ids = self.tokenizer.encode(text, add_special_tokens=False)
        params = sampling_params_for_row(self.rollout_config, sampling_params, validate=validate)
        metrics = {}
        with simple_timer("generate_sequences", metrics):
            output = await self.server_manager.generate(
                request_id=uuid4().hex,
                prompt_ids=inference_prompt_ids,
                sampling_params=params,
                audio_data=[audio],
            )
        if not output.token_ids:
            raise ValueError("ASR generation returned an empty response")
        if sampling_params.get("logprobs") and (
            output.log_probs is None or len(output.log_probs) != len(output.token_ids)
        ):
            raise ValueError("ASR generation must return one rollout logprob per sampled token")
        response_mask = [1] * len(output.token_ids)
        extra_fields = {"asr_previous_context": previous_context}
        if not validate and mask_format_tokens(self.config):
            # Train (OPD or RL) on body tokens only; the header is the student's own format.
            format_len, leftover = format_header_split(self.tokenizer, output.token_ids)
            response_mask[:format_len] = [0] * format_len
            extra_fields["asr_format_len"] = format_len
            if opd_teacher_path(self.config):
                extra_fields["opd_teacher_prefix"] = teacher_prefix_ids(self.tokenizer, leftover)
        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=output.token_ids,
            response_mask=response_mask,
            response_logprobs=output.log_probs,
            multi_modal_data={"multi_modal_inputs": dict(inputs)},
            metrics=metrics,
            num_turns=2,
            extra_fields={**output.extra_fields, **extra_fields},
        )

    async def generate_segments(self, rows, sampling_params, *, validate, training_context=None, global_steps=None):
        """Decode with no context, fixed reference context, or generated history."""
        if not rows:
            raise ValueError("ASR requires at least one segment")
        # Greedy baselines use validation decoding limits but remain training trajectories.
        training = not validate if training_context is None else training_context
        config = context_options(getattr(self.config, "asr", {}))
        source = context_source(config, training=training, global_steps=global_steps)

        if source == "generated":
            chain_size = config.get("chain_size", -1)
            if not isinstance(chain_size, int) or isinstance(chain_size, bool) or (chain_size != -1 and chain_size < 1):
                raise ValueError("asr.context_aware.chain_size must be -1 or a positive integer")

            async def decode_chain(chain):
                outputs, texts = [], []
                context = self._context_prompt(config)
                for row in chain:
                    output = await self.generate_row(
                        row, sampling_params, validate=validate, previous_context=context.prompt
                    )
                    text = self.tokenizer.decode(output.response_ids, skip_special_tokens=True)
                    outputs.append(output)
                    texts.append(text)
                    context.observe(text)
                return outputs, texts

            if chain_size == -1 or chain_size >= len(rows):
                return await decode_chain(rows)
            # Each chain owns its history. Gather preserves source order even
            # when later chains finish first, keeping scoring and actor rows aligned.
            tasks = [
                asyncio.create_task(decode_chain(rows[i : i + chain_size])) for i in range(0, len(rows), chain_size)
            ]
            try:
                chains = await asyncio.gather(*tasks)
            except BaseException:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            return [output for outputs, _ in chains for output in outputs], [
                text for _, texts in chains for text in texts
            ]

        if source == "reference":
            prompts = self._reference_prompts(config, rows)
        else:
            prompts = [""] * len(rows)
        outputs = await asyncio.gather(
            *[
                self.generate_row(row, sampling_params, validate=validate, previous_context=prompt)
                for row, prompt in zip(rows, prompts, strict=True)
            ]
        )
        texts = [self.tokenizer.decode(output.response_ids, skip_special_tokens=True) for output in outputs]
        return outputs, texts

    @staticmethod
    def _context_prompt(config):
        return ContextPrompt(
            config.get("mode", DEFAULT_CONTEXT_MODE),
            prefix=config.get("prefix"),
            max_history=config.get("max_history", 1),
            max_terms=config.get("max_terms", DEFAULT_MAX_BIAS_TERMS),
            filter_common=config.get("filter_common", True),
            filter_numbers=config.get("filter_numbers", True),
            filter_fillers=config.get("filter_fillers", True),
            extra_common_words=config.get("common_words", ()),
        )

    def _reference_prompts(self, config, rows):
        # A single original clip has no preceding segment to supply context.
        if len(rows) == 1:
            return [""]
        if any(not isinstance(row.get("asr_reference_text"), str) for row in rows):
            raise ValueError(
                "Reference context requires one string segment_reference_texts entry per segment; "
                "prepare the dataset with recipe.phimm.tools.offline_reference_context"
            )
        context = self._context_prompt(config)
        prompts = []
        for row in rows:
            # Observe only after constructing this segment's prompt: no current/future label leakage.
            prompts.append(context.prompt)
            context.observe(row["asr_reference_text"])
        return prompts

    async def greedy_baseline(self, row):
        params = dict(temperature=0.0, top_p=1.0, top_k=-1, logprobs=False)
        rows = expand_segments(row)
        # validate=True selects greedy decoding limits. This is still a
        # training trajectory: it shares fixed reference inputs with sampled
        # training, or builds its own generated history under the default policy.
        _, texts = await self.generate_segments(
            rows, params, validate=True, training_context=True, global_steps=row.get("global_steps")
        )
        text = "\n".join(texts)
        info = copy.deepcopy(row.get("extra_info") or {})
        info.pop("greedy_reward", None)
        info["greedy_hyp"] = text
        result = await asyncio.to_thread(score_response, self.config, row, texts, extra_info=info)
        if cf_applies(self.config, len(rows)):
            result["segcf_greedy_texts"] = texts
            if len(rows) == 1:
                # asr_vote's first score may be a zero sentinel. Evaluate the
                # fixed greedy against its measurements to obtain the real R_g.
                started = time.perf_counter()
                context = f"segcf uid={row.get('uid')!r} K=1 candidate=greedy"
                try:
                    fixed = await asyncio.to_thread(
                        score_response, self.config, row, texts, extra_info={**info, "greedy_reward": result}
                    )
                except Exception as error:
                    raise RuntimeError(f"{context}: scorer failed: {error}") from error
                elapsed = time.perf_counter() - started
                timeout = float(self.config.asr.segment_cf.get("timeout_seconds", 60.0))
                if elapsed >= timeout:
                    raise TimeoutError(f"{context}: scoring deadline exceeded ({timeout}s)")
                result["segcf_single_R_greedy"] = float(fixed["score"])
                result["segcf_single_extra_seconds"] = elapsed
        return text, result

    async def run(self, sampling_params, **kwargs):
        beta = cf_beta(self.config)
        resolve_greedy = kwargs.pop("asr_resolve_greedy", None)
        validate = kwargs["asr_validate"]
        rows = expand_segments(kwargs, kwargs["asr_segments"])
        outputs, texts = await self.generate_segments(
            rows, sampling_params, validate=validate, global_steps=kwargs.get("global_steps")
        )
        if resolve_greedy is not None:
            # Concurrent ReMax: the greedy baseline decoded alongside these samples;
            # wait for it only now, before scoring reads its extra_info.
            kwargs.update(await resolve_greedy())
        output = outputs[0]
        if validate:
            info = copy.deepcopy(rows[0].get("extra_info") or {})
            info["n_segments"] = len(rows)
        else:
            info = kwargs["extra_info"]
        score_row = dict(rows[0])
        if "reward_model" in kwargs:
            score_row["reward_model"] = kwargs["reward_model"]
        # Train and validation both score raw newly generated responses against
        # the parent reference, preserving boundaries for language/format checks.
        result = await asyncio.to_thread(score_response, self.config, score_row, texts, extra_info=info)
        reward_info = {
            **result,
            "asr_data_source": rows[0]["data_source"],
            "asr_detail": json.dumps(
                validation_detail(
                    kwargs,
                    texts,
                    [o.extra_fields.get("asr_previous_context", "") for o in outputs],
                ),
                ensure_ascii=False,
            ),
        }
        if not validate:
            # Rollout diagnostics per reward route; W&B logs them as reward-core/rollout/<route>/<name>/mean.
            route = self.config.get("reward_map", {}).get(rows[0]["data_source"], rows[0]["data_source"])
            reward_info |= {
                f"rollout/{route}/empty": float(not get_hyp_text(texts, version=self.config.data.version)),
                f"rollout/{route}/nonspeech": float(any("<nonspeech>" in text.lower() for text in texts)),
                f"rollout/{route}/tokens": float(sum(len(o.response_ids) for o in outputs)),
            }
        if validate:
            # Aggregate text is only for validation display, after raw scoring.
            response = get_hyp_text(texts, version=self.config.data.version)
            output.response_ids = self.tokenizer.encode(response, add_special_tokens=False)
            if not output.response_ids:
                # TransferQueue attaches the precomputed reward to the last token.
                # Keep empty hypotheses in validation; EOS decodes to the same
                # empty display text without changing their raw scoring inputs.
                output.response_ids = [self.tokenizer.eos_token_id]
            output.response_mask = [1] * len(output.response_ids)
            output.response_logprobs = None
            output.reward_score = float(result["score"])
            output.extra_fields["reward_extra_info"] = reward_info
            output.metrics.generate_sequences = sum(o.metrics.generate_sequences for o in outputs)
            return output
        # Main's multi-output contract keeps independent prompts/features under
        # uid_session_segment, and applies the same outcome reward to every segment.
        counterfactual = None
        if cf_applies(self.config, len(outputs)):
            alpha = cf_alpha(self.config)
            greedy = info.get("greedy_reward") or {}
            if "segcf_greedy_texts" not in greedy:
                raise ValueError("Counterfactual credit requires the greedy baseline's raw segment responses")

            def score(texts):
                return score_response(self.config, score_row, texts, extra_info=info)["score"]

            if len(outputs) == 1:
                # The only replacement is the sampled chain itself; reuse R_s
                # and the measured R_g, without another scorer call.
                sampled_reward = float(result["score"])
                greedy_reward = float(greedy["segcf_single_R_greedy"])
                gap = sampled_reward - greedy_reward
                # All sampled sessions share this one parent-level rescore.
                # TQ numbers sessions from zero; charge it only to session 0.
                record_shared_cost = kwargs.get("session_id", 0) == 0
                counterfactual = {
                    "R": sampled_reward,
                    "R_greedy": greedy_reward,
                    "gap": gap,
                    "d": [gap],
                    "sum_d": gap,
                    "interaction": 0.0,
                    "score_calls": int(record_shared_cost),
                    "seconds": greedy["segcf_single_extra_seconds"] if record_shared_cost else 0.0,
                }
            else:
                counterfactual = await asyncio.to_thread(
                    counterfactual_scores,
                    score,
                    texts,
                    greedy["segcf_greedy_texts"],
                    reward=result["score"],
                    timeout_seconds=float(self.config.asr.segment_cf.get("timeout_seconds", 60.0)),
                    uid=kwargs.get("uid"),
                )
        for index, output in enumerate(outputs):
            output.reward_score = float(result["score"])
            output.extra_fields["reward_extra_info"] = reward_info
            if counterfactual is not None:
                delta = counterfactual["d"][index]
                output.reward_score *= alpha
                output.reward_score += beta * delta
                extra = {
                    **reward_info,
                    "segcf_d": delta,
                    "segcf_reward": output.reward_score,
                    "segcf_alpha": alpha,
                    "segcf_adv_global": alpha
                    * (
                        float(result["score"])
                        - float(greedy["segcf_single_R_greedy"] if len(outputs) == 1 else greedy["score"])
                    ),
                    "segcf_adv_segment": beta * delta,
                }
                if index == 0:
                    extra.update(
                        segcf_K=len(outputs),
                        segcf_R_greedy=counterfactual["R_greedy"],
                        segcf_gap=counterfactual["gap"],
                        segcf_sum_d=counterfactual["sum_d"],
                        segcf_interaction=counterfactual["interaction"],
                        segcf_abs_interaction=abs(counterfactual["interaction"]),
                        segcf_extra_score_calls=counterfactual["score_calls"],
                        segcf_extra_seconds=counterfactual["seconds"],
                    )
                output.extra_fields["reward_extra_info"] = extra
            output.extra_fields["asr_segment_index"] = index
            output.extra_fields["asr_num_segments"] = len(outputs)
        return outputs if len(outputs) > 1 else outputs[0]


@ray.remote
class ASRWorker(AgentLoopWorkerTQBase):
    def _compute_multi_modal_inputs(self, output, input_ids):
        return (output.multi_modal_data or {}).get("multi_modal_inputs")

    def make_agent(self):
        return ASRAgentLoop(
            trainer_config=DictConfigWrap(self.config),
            server_manager=self.llm_client,
            tokenizer=self.tokenizer,
            processor=self.processor,
            dataset_cls=self.dataset_cls,
            data_config=DictConfigWrap(self.config.data),
            hf_model_type=self.hf_model_type,
        )

    async def _greedy_fields(self, prompt):
        """Decode the ReMax greedy baseline and return the fields it adds to the prompt."""
        text, result = await self.make_agent().greedy_baseline(prompt)
        extra_info = copy.deepcopy(prompt.get("extra_info") or {})
        extra_info.update(greedy_hyp=text, greedy_reward=result)
        baseline = float(result["score"])
        count = len(expand_segments(prompt))
        if cf_applies(self.config, count):
            if count == 1:
                baseline = float(result["segcf_single_R_greedy"])
            baseline *= cf_alpha(self.config)
        return {"extra_info": extra_info, "reward_baselines": torch.tensor(baseline, dtype=torch.float32)}

    async def _run_prompt(self, prompt, sampling_params, trajectory, trace=False):
        if trajectory["validate"] or self.config.algorithm.adv_estimator != "remax":
            return await super()._run_prompt(prompt, sampling_params, trajectory, trace)
        if not hasattr(self, "_greedy_tasks"):
            self._greedy_tasks = {}
        uid = prompt["uid"]
        task = asyncio.create_task(self._greedy_fields(prompt))
        self._greedy_tasks[uid] = task

        async def resolve_greedy():
            # A cancelled sample must not cancel the baseline its siblings share.
            return await asyncio.shield(task)

        if prompt["agent_name"] == "asr":
            prompt = {**prompt, "asr_resolve_greedy": resolve_greedy}
        # Preserve the registry and trace context in the framework agent loop.
        samples = asyncio.create_task(super()._run_prompt(prompt, sampling_params, trajectory, trace))
        failed = False
        try:
            done, _ = await asyncio.wait((task, samples), return_when=asyncio.FIRST_COMPLETED)
            if task in done:
                task.result()  # A failed baseline must not leave decoders running indefinitely.
            result = await samples
            if task.done():
                task.result()  # Propagate baseline errors even if the base worker settled its samples.
            return result
        except BaseException:
            failed = True
            raise
        finally:
            for pending in (samples, task):
                if not pending.done():
                    pending.cancel()
            # No sample may publish after the terminal failure clears its prompt group.
            await asyncio.gather(samples, task, return_exceptions=True)
            self._greedy_tasks.pop(uid, None)
            if failed:
                import transfer_queue as tq

                await tq.async_kv_put(key=uid, partition_id="train", tag={"status": "failure"})

    async def _agent_loop_postprocess(self, output, validate, **kwargs):
        kwargs.pop("asr_resolve_greedy", None)
        task = None if validate else getattr(self, "_greedy_tasks", {}).get(kwargs.get("uid"))
        if task is not None:
            # Generic registered agents score here; ASR also resolves before its internal scoring.
            kwargs.update(await asyncio.shield(task))
        return await super()._agent_loop_postprocess(output, validate, **kwargs)


class ASRManager(AgentLoopManagerTQ):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.agent_loop_workers_class = ASRWorker
