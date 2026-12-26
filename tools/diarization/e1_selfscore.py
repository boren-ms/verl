"""远端单CPU冻结md-eval自评，分离词归属/空文本损失与两位小数误差。"""

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np
from vibevoice_asr import meeting_eval

TERMS = ("scored_speaker_time", "missed_speaker_time", "falarm_speaker_time", "speaker_error_time")


def rates(counts):
    total = counts[TERMS[0]]
    return {
        name: 100 * value / total
        for name, value in zip(
            ("DER", "miss", "FA", "conf"),
            (sum(counts[key] for key in TERMS[1:]), *(counts[key] for key in TERMS[1:])),
            strict=True,
        )
    }


def main(directory):
    started = time.monotonic()
    samples = json.loads((directory / "samples20.json").read_text())
    sessions = sorted(sample["id"] for sample in samples)
    meeting_eval.DER_SETTINGS = ((0.0, "all"),)
    values = {}
    for name in ("unrounded", "target"):
        values[name] = meeting_eval.score_der(
            directory / "reference.rttm", directory / f"{name}.rttm", directory / "reference.uem", sessions
        )["collar0_all"]
    for name, value in values.items():
        per_session = value["per_session"]
        # 同一原录音的多个窗一起重采，避免把同session窗当独立样本。
        groups = {}
        for sample in samples:
            source, session, _ = sample["id"].split(":")
            key = (source, session)
            groups.setdefault(key, np.zeros(4))
            groups[key] += [per_session[sample["id"]][term] for term in TERMS]
        vectors = np.array(list(groups.values()))
        rng = np.random.default_rng(0)
        counts = vectors[rng.integers(len(vectors), size=(2000, len(vectors)))].sum(axis=1)
        valid = counts[:, 0] > 0
        der = 100 * counts[valid, 1:].sum(axis=1) / counts[valid, 0]
        value["metrics_percent"] = rates(value["aggregate"])
        value["DER_percent_CI95"] = np.quantile(der, [0.025, 0.975]).tolist()
        value["session_clusters"] = len(vectors)
    result = {
        "scorer_path": meeting_eval.__file__,
        "scorer_sha256": hashlib.sha256(Path(meeting_eval.__file__).read_bytes()).hexdigest(),
        "settings": {"collar": 0, "include_overlap": True},
        "results": values,
        "wall_seconds": time.monotonic() - started,
        "rusage": {
            "user_s": resource.getrusage(resource.RUSAGE_SELF).ru_utime,
            "system_s": resource.getrusage(resource.RUSAGE_SELF).ru_stime,
        },
    }
    (directory / "selfscore.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
