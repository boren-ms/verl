"""In-training M2 validation: 600 s window decoding on the rollout servers + CAM++ linking + frozen scorer.

Off by default (``asr.moss.inval.enable``). When enabled, the validation dataset is one row per
recording of each manifest in ``asr.moss.inval.manifests`` (``/root/data/bmc/manifests/<dataset>.jsonl``,
the manifests of the offline M2 runs; the file stem is the dataset name the scorer knows). Each
validation call then reproduces the offline seed 600 s M2 pipeline:

1. decode (``MossTrajectoryAgentLoop``): the recording is loaded with the official MOSS loader
   (``load_audio_item``, 16 kHz), cut by ``format.window_plan(duration, window_seconds,
   min_tail_seconds)`` exactly like ``moss.window_decode`` (M1: no prefix, independent windows) and
   every window is decoded greedily (temperature 0) on the training rollout servers with the
   official prompt; ``session_record`` writes the same row as ``window_decode``'s ``details.raw.jsonl``;
2. link (``moss.speaker_link``, unchanged): CAM++ embeddings per (window, local speaker) and
   average-linkage AHC at 0.4 with the same-window cannot-link;
3. score: the line-1 ``score_m2.py`` wrapper (unchanged) runs ``moss.convert``, ``meeting_eval`` /
   ``davidai_score.py`` and the frozen ``_protocol/rescore-c0-overlap-20261217`` ``rescore.py`` and
   ``text_metrics.py`` (SHA256-checked by the wrapper): collar 0 with overlap, DER = miss + FA + conf,
   cpWER. It reads the raw rows and speaker maps from its fixed paths, so steps 1-2 write there.

The loop guard is not applied (the dev stop-loss is judged without it); windows the guard's n-gram
detector or the token cap would flag are counted in ``val/<set>/loop_windows`` and
``val/<set>/truncated_windows`` and the raw rows are kept for an offline guard pass.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .format import has_loop, window_plan

# W&B key per scorer dataset name (val/<key>/der, ...).
METRIC_KEYS = {"ami-dev": "ami_dev", "davidai-test": "davidai"}


@dataclass
class InvalConfig:
    enable: bool = False
    # One JSONL per dataset ({"id", "audio_path"} rows); the file stem is the scorer's dataset name.
    manifests: list = field(default_factory=list)
    window_seconds: float = 600.0
    min_tail_seconds: float = 300.0
    # Generation cap per window; null = the rollout response length (data.max_response_length).
    max_tokens: int | None = None
    # Run name prefix: raw rows, speaker maps and scores go to <...>/<run_prefix>-s<step>/<dataset>.
    run_prefix: str | None = None
    # Fixed locations read by score_m2.py (raw: <results_root>/<run>/<ds>/w*/details.raw.jsonl,
    # speaker maps: <link_root>/<run>/<ds>/speaker_map.thr<threshold>.json).
    results_root: str = "/root/data/mwin/results"
    link_root: str = "/root/data/lrl/link-m2"
    campplus: str = "/root/data/bmc/models/campplus-zh-en/campplus_cn_en_common.pt"
    threshold: float = 0.4
    # CAM++ device for speaker_link (offline M2 used one GPU); falls back to CPU if the GPU run fails.
    link_device: str = "cuda"
    link_gpu: str = "0"
    # Line-1 scorer (score_m2.py with the frozen protocol scripts next to it) and its venv.
    scorer_script: str = "/root/data/wvote/score/score_m2.py"
    scorer_python: str = "/root/data/wvote/score/venv/bin/python"
    scorer_out: str = "/root/data/wvote/score/out-inval"
    scorer_workers: int = 2
    # verl checkout for the subprocesses (PYTHONPATH, score_m2's commit record); null = this checkout.
    code_dir: str | None = None
    # Optional Blob directory: per-step metrics/per-session JSONL are uploaded there.
    remote_dir: str | None = None

    @property
    def datasets(self) -> list[str]:
        return [dataset_name(path) for path in self.manifests]


def inval_config(config) -> InvalConfig:
    """``asr.moss.inval`` as an ``InvalConfig`` (disabled when the block is absent)."""
    from omegaconf import OmegaConf

    node = config.get("asr", {}).get("moss", {}).get("inval")
    if node is None:
        return InvalConfig()
    values = OmegaConf.to_container(node, resolve=True) if OmegaConf.is_config(node) else dict(node)
    cfg = InvalConfig(**values)
    if cfg.enable:
        if not cfg.manifests:
            raise ValueError("asr.moss.inval.enable needs asr.moss.inval.manifests")
        unknown = set(cfg.datasets) - set(METRIC_KEYS)
        if unknown:
            raise ValueError(f"in-training validation supports {sorted(METRIC_KEYS)}, got {sorted(unknown)}")
    return cfg


def dataset_name(manifest: str) -> str:
    return Path(manifest).name.removesuffix(".jsonl")


def manifest_rows(manifests) -> list[dict]:
    """One validation row per recording: ``{"dataset", "id", "audio_path"}`` in manifest order."""
    rows, seen = [], set()
    for path in manifests:
        name = dataset_name(path)
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (name, row["id"])
            if key in seen:
                raise ValueError(f"duplicate recording {key} in {path}")
            seen.add(key)
            rows.append({"dataset": name, "id": row["id"], "audio_path": row["audio_path"]})
    return rows


def window_slices(n_samples: int, sr: int, window_seconds: float, min_tail_seconds: float):
    """``[(offset_s, start, stop)]``: ``window_plan`` of the loaded duration, sliced like ``SessionMemory``."""
    duration = n_samples / sr
    return [
        (offset, int(round(offset * sr)), int(round((offset + length) * sr)))
        for offset, length in window_plan(duration, window_seconds, min_tail_seconds)
    ]


def session_record(row: dict, n_samples: int, sr: int, cfg: InvalConfig, windows: list[dict], elapsed_s: float):
    """The ``moss.window_decode`` M1 ``details.raw.jsonl`` row (fields ``convert``/``speaker_link`` read).

    ``windows``: per window ``{"index", "offset", "length", "raw", "prompt_len", "generated_tokens",
    "truncated", "finish_reason", "input_s", "elapsed_s"}`` in window order.
    """
    return {
        "id": row["id"],
        "audio_path": row["audio_path"],
        "duration": round(n_samples / sr, 3),
        "window_seconds": cfg.window_seconds,
        "min_tail_seconds": cfg.min_tail_seconds,
        "mode": "m1",
        "memory_config": None,
        "seed": 0,
        "windows": windows,
        "elapsed_s": round(elapsed_s, 2),
        "generate_s": round(sum(w["elapsed_s"] for w in windows), 2),
        "dataset": row["dataset"],
    }


def window_entry(
    index, offset, n_window_samples, sr, raw, *, prompt_len, generated_tokens, eos_stop, max_tokens, gen_s
):
    """One window of a ``window_decode`` M1 row (``SessionMemory.consume`` fields, prefix-free)."""
    return {
        "index": index,
        "offset": offset,
        "length": n_window_samples / sr,
        "prefix_len": 0.0,
        "exemplars": [],
        "select_stats": {},
        "raw": raw,
        "prompt_len": prompt_len,
        "generated_tokens": generated_tokens,
        "truncated": generated_tokens >= max_tokens,
        "finish_reason": "stop" if eos_stop else "length",
        "input_s": round(n_window_samples / sr, 3),
        "elapsed_s": round(gen_s, 3),
    }


# ----------------------------------------------------------------------------------------------
# Driver side: link + score one validation call.


def _env(cfg: InvalConfig, code_dir: Path, **extra) -> dict:
    env = {**os.environ, "TZ": "America/Los_Angeles", **extra}
    src = f"{code_dir}/plugins/vibevoice_asr/src"
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH", "")) if p)
    return env


def _run(cmd, log: Path, env) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as stream:
        subprocess.run(cmd, check=True, env=env, stdout=stream, stderr=subprocess.STDOUT)


def write_raw(cfg: InvalConfig, run: str, records: list[dict], expected: dict[str, set]) -> dict[str, Path]:
    """Write ``<results_root>/<run>/<ds>/w0/details.raw.jsonl`` per dataset (sorted by id)."""
    by_ds: dict[str, list[dict]] = {}
    for record in records:
        by_ds.setdefault(record["dataset"], []).append(record)
    paths = {}
    for ds in cfg.datasets:
        got = {r["id"] for r in by_ds.get(ds, [])}
        if len(got) != len(by_ds.get(ds, [])):
            raise ValueError(f"{ds}: duplicate recordings in the validation outputs")
        if got != expected[ds]:
            raise ValueError(f"{ds}: decoded {len(got)} recordings, manifest has {len(expected[ds])}")
        out = Path(cfg.results_root) / run / ds
        if out.exists():
            shutil.rmtree(out)  # a resumed step overwrites its own run
        (out / "w0").mkdir(parents=True)
        rows = sorted(by_ds[ds], key=lambda r: r["id"])
        path = out / "w0" / "details.raw.jsonl"
        path.write_text(
            "".join(json.dumps({k: v for k, v in r.items() if k != "dataset"}, ensure_ascii=False) + "\n" for r in rows)
        )
        paths[ds] = path
    return paths


def link(cfg: InvalConfig, run: str, ds: str, raw: Path, code_dir: Path, log_dir: Path) -> str:
    """``moss.speaker_link`` (CAM++, AHC ``cfg.threshold``); returns the device that succeeded."""
    out = Path(cfg.link_root) / run / ds
    if out.exists():
        shutil.rmtree(out)
    base = [
        sys.executable,
        "-m",
        "vibevoice_asr.moss.speaker_link",
        str(raw),
        str(out),
        "--campplus",
        cfg.campplus,
        "--thresholds",
        f"{cfg.threshold:g}",
    ]
    attempts = [(cfg.link_device, cfg.link_gpu)] + ([("cpu", "")] if cfg.link_device != "cpu" else [])
    for device, gpus in attempts:
        try:
            _run(
                [*base, "--device", device],
                log_dir / f"link-{ds}-{device}.log",
                _env(cfg, code_dir, CUDA_VISIBLE_DEVICES=gpus),
            )
            return device
        except subprocess.CalledProcessError:
            if device == "cpu":
                raise
    raise AssertionError("unreachable")


def score(cfg: InvalConfig, run: str, code_dir: Path, log_dir: Path) -> dict[str, dict]:
    """Line-1 ``score_m2.py`` on all datasets of ``run`` (CPU, nice 19, single-thread BLAS)."""
    env = _env(
        cfg,
        code_dir,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        L1_CODE=str(code_dir),
    )
    cmd = [
        "nice",
        "-n",
        "19",
        cfg.scorer_python,
        cfg.scorer_script,
        run,
        ",".join(cfg.datasets),
        "--workers",
        str(cfg.scorer_workers),
        "--out",
        cfg.scorer_out,
        "--threshold",
        f"{cfg.threshold:g}",
    ]
    _run(cmd, log_dir / "score.log", env)
    return {ds: json.loads((Path(cfg.scorer_out) / run / f"{ds}.json").read_text()) for ds in cfg.datasets}


def metrics_from_summary(ds: str, summary: dict, records: list[dict]) -> dict[str, float]:
    """``val/<set>/{der,miss,fa,conf,cpwer}`` (collar 0, overlap) plus decode diagnostics."""
    key = METRIC_KEYS[ds]
    der = summary["DER"]["collar0_all"]
    windows = [w for r in records if r["dataset"] == ds for w in r["windows"]]
    return {
        f"val/{key}/der": float(der["DER"]),
        f"val/{key}/miss": float(der["miss"]),
        f"val/{key}/fa": float(der["FA"]),
        f"val/{key}/conf": float(der["conf"]),
        f"val/{key}/cpwer": float(summary["cpWER"]),
        f"val/{key}/wer": float(summary["WER"]),
        f"val/{key}/sessions": float(summary["n_sessions"]),
        f"val/{key}/windows": float(len(windows)),
        f"val/{key}/truncated_windows": float(sum(bool(w["truncated"]) for w in windows)),
        f"val/{key}/loop_windows": float(sum(has_loop(w["raw"]) for w in windows)),
        f"val/{key}/gen_tokens_mean": float(sum(w["generated_tokens"] for w in windows) / max(len(windows), 1)),
    }


def session_lines(step: int, run: str, ds: str, summary: dict) -> list[dict]:
    """Per-recording raw counts (DER collar0_all and collar0.25_nooverlap, text) for paired bootstrap."""
    per = summary["per_session"]
    sessions = sorted(per["der"]["collar0_all"])
    return [
        {
            "step": step,
            "run": run,
            "dataset": ds,
            "session": sid,
            "der_c0_all": per["der"]["collar0_all"][sid],
            "der_c025_nooverlap": per["der"].get("collar0.25_nooverlap", {}).get(sid),
            "text": per["text"].get(sid),
        }
        for sid in sessions
    ]


def evaluate(
    cfg: InvalConfig, step: int, records: list[dict], expected: dict[str, set], code_dir: Path, decode_s: float
) -> dict[str, float]:
    """Link and score one validation call; returns the W&B metrics and writes the per-session JSONL."""
    run = f"{cfg.run_prefix}-s{step:03d}"
    out = Path(cfg.scorer_out) / run
    log_dir = out / "logs"
    t0 = time.monotonic()
    raw = write_raw(cfg, run, records, expected)
    devices = {ds: link(cfg, run, ds, path, code_dir, log_dir) for ds, path in raw.items()}
    t1 = time.monotonic()
    summaries = score(cfg, run, code_dir, log_dir)
    t2 = time.monotonic()
    metrics = {}
    lines = []
    for ds, summary in summaries.items():
        metrics.update(metrics_from_summary(ds, summary, records))
        lines += session_lines(step, run, ds, summary)
    metrics.update(
        {
            "val/inval/decode_s": decode_s,
            "val/inval/link_s": t1 - t0,
            "val/inval/score_s": t2 - t1,
            "val/inval/total_s": decode_s + (t2 - t0),
            "val/inval/link_cpu_fallback": float(
                any(d == "cpu" for d in devices.values()) and cfg.link_device != "cpu"
            ),
        }
    )
    (out / "per_session.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))
    (out / "metrics.json").write_text(json.dumps({"step": step, "run": run, "metrics": metrics}, indent=2) + "\n")
    if cfg.remote_dir:
        from verl.utils.azure_io import upload_path

        for name in ("per_session.jsonl", "metrics.json"):
            upload_path(out / name, f"{cfg.remote_dir}/{run}/{name}")
    return metrics
