# MoE / PhyAGI checkpoint → verl `qwen_hf`

`convert_to_qwen_hf.py` turns a MoE (PhyAGI, DeepSpeed) Qwen3.5-audio checkpoint
into the `qwen_hf` directory that verl recipes use as `actor_rollout_ref.model.path`
(for example `.../40_merged/qwen_hf/` in
`plugins/phimm/src/recipe/phimm/config/v2611_dev/earnings/prompt_ctx/`).

It reproduces the existing
`az://orngwus2cresco/data/speech/projects/xiaojul/amlt-results/fast-llm-2611-qwen3-5-9b-s2-vi-vn-it-it-flashenc-s2init-sft-only-contlora-mtpunfrozen-adapterfrozen-40steps-bv-notxt-lid/40_merged/qwen_hf/model.safetensors`
byte for byte (829 tensors, 48 of them `mtp.*`), both from `40_merged/` and from
the raw `40/mp_rank_00_model_states.pt`.

## Inputs

`--src` takes a local directory or file. Download `az://` inputs first
(`bbb cp`, ~20 GB each); the script itself only reads local files.

| `--src` | What it is | Handling |
| --- | --- | --- |
| `<step>_merged/` or its `mp_rank_00_model_states.pt` | LoRA already merged, `{"module": {...}}`, no `.base_layer.` | keys copied as is |
| `<step>/lora_merged_model_states.pt` | MoE `scripts/audio_eval/eval.py --merge_lora_only` output, bare dict, keys still contain `.base_layer.` | `.base_layer.` removed |
| `<step>/mp_rank_00_model_states.pt` | raw training checkpoint, still has `lora_A`/`lora_B` | LoRA folded in (below), `.base_layer.` removed |
| `<step>/vllm_export/` | MoE vLLM export: `model-*-of-*.safetensors` + `audio/audio_encoder.safetensors` | audio keys get `model.embed_tokens_extend.` back; **no MTP** |

When `--src` is a directory, `lora_merged_model_states.pt` is preferred over
`mp_rank_00_model_states.pt`. Pass the file path to pick one explicitly.

The `config.json` next to the `.pt` (or `phyagi_config.json` in `vllm_export/`) is
read for the LoRA scale and to build the output `config.json`.

`--template` is an existing `qwen_hf` of the same architecture. Use the producer
baseline of the run, e.g.
`az://orngwus2cresco/data/speech/projects/phi-fastllm-2611/amlt-results/fast-llm-2611-qwen9b-flashenc-mtp-s2-data-v3-8-2-1-shadow/38000/qwen_hf/`.
Its tokenizer, processor, `preprocessor_config.json`, remote-code `*.py` and
`verify_hf_model.py` are copied. Its `model.safetensors` is only read for the key
set, shapes and dtypes: `convert` refuses to write if the non-MTP keys, a shape or
a dtype differ. A template with or without `mtp.*` both work.

## Output

```
<out>/model.safetensors        single file, bf16, all tensors
<out>/config.json              checkpoint config.json, model_type=qwen3_5_audio, + architectures/auto_map from template
<out>/export_provenance.json   source, template, LoRA merge info, asset sha256, tensor count, MTP keys, weights sha256
<out>/SHA256SUMS
<out>/<template assets>        tokenizer*.json, vocab.json, merges.txt, preprocessor_config.json, *.py
```

`--config template` copies the template's `config.json` instead. The default
(`checkpoint`) is what the existing `40_merged/qwen_hf/config.json` matches; the
template's config can differ in training-only fields
(`mtp_init_layers_from_last_llm_layer`, `transformers_version`, ...).

The safetensors header has no metadata by default, like the existing exports.
`--metadata-format` writes `{"format": "pt"}`.

## Usage

Run on a remote CPU node, not on WSL: the 9B checkpoint is ~20 GB and the source
is memory-mapped while the output is built in RAM, so plan for at least 64 GB.
No GPU is needed. One `convert` of step 40 takes a few minutes on 16 threads.

```bash
X=az://orngwus2cresco/data/speech/projects/xiaojul/amlt-results/<run>
T=az://orngwus2cresco/data/speech/projects/phi-fastllm-2611/amlt-results/fast-llm-2611-qwen9b-flashenc-mtp-s2-data-v3-8-2-1-shadow/38000/qwen_hf
mkdir -p work/ckpt work/template && cd work
bbb cp $X/40/mp_rank_00_model_states.pt $X/40/config.json ckpt/
bbb cptree $T/ template/

S=<verl>/plugins/qwen35_audio/scripts/convert_to_qwen_hf.py
python $S convert --src ckpt/mp_rank_00_model_states.pt --template template --out qwen_hf \
    --tag 2611s3a --step 40 --source-uri $X/40/mp_rank_00_model_states.pt --template-uri $T/ \
    --check-load [--upload az://orngwus2cresco/data/<you>/.../qwen_hf/]
```

Subcommands:

- `convert`: as above. `--check-load` loads the result with
  `AutoModelForCausalLM.from_pretrained` (classes registered from
  `plugins/qwen35_audio/src/hf_qwen35_audio`, `trust_remote_code=False`) and
  fails on missing / unexpected / mismatched keys or if any loaded parameter
  differs from the file. `--upload` copies the directory to `az://` and refuses
  to overwrite existing files. Never point it at someone else's run directory.
- `verify --src <same src> --out <qwen_hf>`: rebuilds the tensors from the source
  and checks every one bitwise against the output.
- `compare --a <qwen_hf> --b <qwen_hf> [--file-sha] [--json rows.json]`: key sets,
  shape/dtype, bitwise-equal count, max abs and relative L2 difference, per group
  (`lm` / `audio` / `mtp`). Use it to compare a new export with an existing one.
- `check-load --out <qwen_hf>`: only the load check.

Other `convert`/`verify` options: `--lora-scale` (override), `--merge-dtype
float64|float32` (default `float64`), `--drop-mtp`.

## LoRA merge

The raw `mp_rank_00_model_states.pt` has, for each of the 176 adapted linears,
`<m>.base_layer.weight`, `<m>.lora_A.default.weight` and
`<m>.lora_B.default.weight` (all bf16). The script computes

```
W = bf16( float64(W) + scale * float64(B) @ float64(A) ),   scale = lora.lora_alpha / lora.r
```

with `lora` from the checkpoint `config.json` (2611s3a: 640 / 320 = 2.0). One
rounding, in FP64. This gives exactly `40_merged/mp_rank_00_model_states.pt`
(`merge_manifest.json`: `scale 2.0`, 829 tensors, 176 merged modules).

MoE's `lora_merged_model_states.pt` (`eval.py --merge_lora_only`, PEFT
`LoraLayer.merge()` and `torch.save(model.state_dict())`) is the same model with
the same 829 keys after removing `.base_layer.`, but it is an FP32-level merge: on
step 40, 301,746 of the 6.51e9 merged elements (0.0046%, in all 176 merged
tensors) differ from `40_merged` by bf16 rounding (max abs 4.9e-4, per-tensor
relative L2 at most 1.34e-5). All 653 other tensors are bit-identical. Either is a
valid input; use the raw `mp_rank_00` or a `*_merged` checkpoint when you need to
match the existing `40_merged/qwen_hf` bit for bit.

Merges that round the delta to bf16 before adding it (`W + bf16(scale * B @ A)`,
PEFT's bf16 path) are much further off: 18-21% of elements differ on the modules
checked. Neither existing file was made that way.

## Key mapping and MTP

PhyAGI keys are already HF keys apart from PEFT's `.base_layer.`:

| PhyAGI | qwen_hf |
| --- | --- |
| `model.layers.N.*.base_layer.weight` | `model.layers.N.*.weight` |
| `model.layers.*`, `model.norm.*`, `model.embed_tokens.*`, `lm_head.*` | unchanged |
| `model.embed_tokens_extend.*` (flash audio encoder + projection, 354 tensors) | unchanged |
| `mtp.*` (fc, 4 layers, norms; 48 tensors) | unchanged, kept by default |

Any other prefix, a leftover `lora_*` tensor, or a key collision stops the
conversion.

MTP needs no transformation; it is copied like any other tensor. It is not used
by verl: `Qwen3_5AudioForCausalLM` ignores `mtp.*` on load
(`_keys_to_ignore_on_load_unexpected`) and the verl vLLM plugin skips the `mtp.`
prefix. It is kept so the export is a complete copy of the checkpoint
(`preserved_mtp_keys` in `export_provenance.json`). `--drop-mtp` drops it and the
result still loads.

## `vllm_export` input

This is the path of `plugins/phimm/scripts/nonspeech_fsd_dtest/convert_vllm_export.py`
on `boren/main_2611_dev`. MoE's `docker/vllm-eval/export_text_checkpoint.py`
writes `vllm_export` from `lora_merged_model_states.pt` (it prefers that file
over `mp_rank_00`), drops `mtp.*` and strips the audio prefix. The result has 781
tensors and no MTP, and its values are the bits of `lora_merged_model_states.pt`,
so on step 40 its 176 LoRA-merged tensors carry the same rounding differences
from `40_merged`. Prefer the `.pt` input when it exists.

## Checks to run after export

1. `convert` already stops on key/shape/dtype mismatches vs the template.
2. `--check-load` (or `check-load`): no missing/unexpected keys.
3. `verify`: output vs source, bitwise.
4. When replacing an existing export, `compare --file-sha` against it.
5. Optional end-to-end decode on a GPU: `MODEL_DIR=<out> AUDIO=<wav> python <out>/verify_hf_model.py`.
