# Known runtime pitfalls

| Symptom | Check / action | Completion evidence |
| --- | --- | --- |
| Resume restores editable imports to `/opt/verl-source` | Run preflight on every pod. Use `--fix` to reinstall from `/root/code/verl` with `uv pip install --system --no-deps --no-build-isolation -e . -e plugins/phimm -e plugins/qwen35_audio`. | Every pod reports an import under `/root/code/verl` and the bpush snapshot SHA. |
| Ray 0-GPU driver clears `CUDA_VISIBLE_DEVICES` | Do not derive child GPU selection from that variable. Pass an explicit allocation variable such as `B0_GPUS=0,1,2,3,4,5,6,7` and set child `CUDA_VISIBLE_DEVICES` from it. Check ownership before using those devices. | Child logs show the intended explicit devices. |
| Long-audio eval increases `max_num_batched_tokens` | Inspect composed config and runtime interpolation at the requested audio length; effective token capacity can grow with sequence length. Set an approved explicit cap before submission when needed. | Saved effective config and runtime memory/token budget agree. |
| Job ends but watcher never notices | `ray job status` can write status to stderr. Use `wait_job.py`, which reads both streams and bounds SSH/status failures. | Terminal JSON and process exit code recorded. |
| Chained command cannot find `ray` | The shared helper uses a login shell and falls back to `python -m ray.scripts.scripts`. | Mock tests cover absent `ray` in PATH; live preflight verifies the environment when execution is authorized. |

Scoring changes are separate from model changes. Record scorer/normalization
revisions, especially the `de22ea9a` boundary; rescore comparisons consistently.
Use `asr-analysis` for paired bootstrap CI and keep run IDs/result paths with
all reported numbers.
