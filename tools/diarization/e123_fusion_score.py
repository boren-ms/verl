"""融合RTTM与固定全文分别评分；复用冻结scorer并保留文本几何DER缓存。"""

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

from vibevoice_asr import meeting_eval


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main(args):
    if os.nice(0) != 19 or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Fusion scoring requires nice19 and hidden GPU")
    root = args.root
    here = root / "wvote/score"
    protocol = {
        "rescore.py": "0bd9c93297790083fd41009ac991b68916113cf81d9e9b5d0644b13869548ac1",
        "text_metrics.py": "8ffb1232365af7cdf34c2884eaca734b32fd23c59cab115bf08dd202dd318d6f",
    }
    for name, digest in protocol.items():
        if hashlib.sha256((here / "protocol" / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen scorer changed: {name}")
    rescore = load_module("rescore", here / "protocol/rescore.py")
    text_metrics = load_module("text_metrics", here / "protocol/text_metrics.py")
    rescore.EXPECTED["alimeeting-eval"] = 8
    rescore.ROOT = text_metrics.ROOT = args.output
    reference = (
        here / "bundle/pinniped-bundle/b0root/prepared/ami-dev"
        if args.dataset == "ami-dev"
        else root / "alimeeting-eval-refs"
    )
    reference_sha = {
        "ami-dev": (
            "5fed86f865f222aeffc26c33d9f48c39712c1a532401603791bb541f1afbe1e8",
            "add916df0bba1b407a1f29e8a066ae866876fb6dec83bde3f22ef8978421ec3b",
            "806005179f8ec627cdca5a011dca4904b26be3f9f81fb4d4a14d30dff0fd9105",
        ),
        "alimeeting-eval": (
            "af65d86ecdea32e0c30fb10dd9832c8b39a5c0edf9e63d9a561c964a4885aa5c",
            "d8910068ea4bdd6d9589728803d31c85511780e80c4a9a96a850a1aa4f5b0c67",
            "4b737938227bf8967bb8a67a33599386c0959ab387799553ae218cb15c646ad1",
        ),
    }
    reference_files = [reference / name for name in ("reference.rttm", "reference.uem", "reference.seglst.json")]
    if tuple(hashlib.sha256(path.read_bytes()).hexdigest() for path in reference_files) != reference_sha[args.dataset]:
        raise ValueError(f"Frozen reference differs: {args.dataset}")
    work = args.output / "work" / args.dataset
    work.mkdir(parents=True, exist_ok=True)
    language = "en" if args.dataset == "ami-dev" else "zh"
    command = [
        sys.executable,
        "-m",
        "vibevoice_asr.meeting_eval",
        "--details",
        str(args.details),
        "--reference-seglst",
        str(reference / "reference.seglst.json"),
        "--reference-rttm",
        str(reference / "reference.rttm"),
        "--uem",
        str(reference / "reference.uem"),
        "--language",
        language,
        "--qwen-eval-dir",
        str(here / "bundle/pinniped-bundle/vvrepro/qwen2_audio_eval"),
        "--output-dir",
        str(work / "eval"),
        "--lenient-parse",
        "--no-speaker-limit",
    ]
    subprocess.run(command, check=True)
    cache_path = work / "eval/scores.json"
    cache = json.loads(cache_path.read_text())
    (work / "text-geometry-scores.json").write_bytes(cache_path.read_bytes())
    sessions = sorted(
        {line.split()[0] for line in (reference / "reference.uem").read_text().splitlines() if line.strip()}
    )
    # 文字和DER属于两个已冻结的不同假设；独立算融合RTTM缓存，随后由冻结rescore严格复算。
    cache["der"] = meeting_eval.score_der(
        reference / "reference.rttm", args.rttm, reference / "reference.uem", sessions
    )
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2, default=float) + "\n")
    record = {
        "model": args.run,
        "repeat": "1",
        "dataset": args.dataset,
        "run_id": args.run,
        "score_id": args.run,
        "score_dir": str(work),
        "layout": "meeting",
        "reference_dir": str(reference),
        "reference_rttm": str(reference / "reference.rttm"),
        "hypothesis_rttm": str(args.rttm),
        "uem": str(reference / "reference.uem"),
    }
    result = rescore.score(record)
    text_record = {**record, "dataset": "alimeeting-test"} if language == "zh" else record
    text = text_metrics.six_text(text_record, result["cpwer_counts"], {})
    summary = {
        "run": args.run,
        "dataset": args.dataset,
        "sessions": sessions,
        "DER": {key: value["metrics"] for key, value in result["settings"].items()},
        "counts": {key: value["counts"] for key, value in result["settings"].items()},
        "per_session": {
            "der": {key: value["per_session"] for key, value in result["settings"].items()},
            "text": text["per_session"],
        },
        "cpWER" if language == "en" else "cpCER": text["cp"],
        "text_counts": {
            key: sum(row[key] for row in text["per_session"].values())
            for key in ("length", "cp_errors", "plain_errors")
        },
        "inputs": result["inputs"],
        "scorer_sha256": protocol,
        "cache_provenance": "文本由重标details评分；DER缓存独立由声学或融合RTTM计算，再用冻结rescore严格复算。",
    }
    if args.prefixes:
        prefix_scores = {}
        for boundary in (200, 400):
            uem = work / f"prefix-{boundary}.uem"
            lines = []
            for line in (reference / "reference.uem").read_text().splitlines():
                session, channel, start, end = line.split()
                if float(start) < min(float(end), boundary):
                    lines.append(f"{session} {channel} {start} {min(float(end), boundary)}\n")
            uem.write_text("".join(lines))
            score = meeting_eval.score_der(reference / "reference.rttm", args.rttm, uem, sessions)["collar0_all"]
            prefix_scores[str(boundary)] = {"metrics": rescore.metrics(score["aggregate"]), **score}
        summary["prefixes"] = prefix_scores
    destination = args.output / f"{args.dataset}.json"
    destination.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float) + "\n")
    print("FUSION_SCORE_COMPLETE", destination, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/tmp/diar-e123-20261222"))
    parser.add_argument("--run", required=True)
    parser.add_argument("--dataset", choices=("ami-dev", "alimeeting-eval"), required=True)
    parser.add_argument("--details", type=Path, required=True)
    parser.add_argument("--rttm", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefixes", action="store_true")
    main(parser.parse_args())
