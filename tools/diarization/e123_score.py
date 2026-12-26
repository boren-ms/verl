"""借用GPU pod的隔离CPU目录运行冻结score_m2；只适配路径和本线map位置。"""

import argparse
import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

BASE = "az://orngwus2cresco/data/boren/data/verl/vibevoice_asr"
LINE = BASE + "/diar-grpo-mwin/600s-next-20261219/line5-other-methods"


def main(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.nice(0) != 19:
        raise ValueError("Scoring requires nice19 and hidden GPU")
    root = args.root.resolve()
    here = root / "wvote/score"
    source = here / "score_m2.py"
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != "899d3ce489a999818137fa85617ba9d284b9080bc726c54753460b5743947060"
    ):
        raise ValueError("Frozen score_m2 source differs")
    spec = importlib.util.spec_from_file_location("frozen_score_m2", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name, digest in module.PROTOCOL_SHA.items():
        if hashlib.sha256((here / "protocol" / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen protocol differs: {name}")
    code = Path(__file__).resolve().parents[2]
    module.HERE, module.CODE, module.PY = here, code, str(here / "venv/bin/python")
    module.BUNDLE = here / "bundle/pinniped-bundle"
    module.REF["ami-dev"] = module.BUNDLE / "b0root/prepared/ami-dev"
    module.REF["alimeeting-eval"] = root / "alimeeting-eval-refs"
    module.ENV = {
        **os.environ,
        "TZ": "America/Los_Angeles",
        "PYTHONPATH": f"{code}/plugins/vibevoice_asr/src:{code}/plugins/phimm/src:{code}",
    }
    sys.path[:0] = [str(code / "plugins/vibevoice_asr/src"), str(code / "plugins/phimm/src"), str(code)]
    module.REF["alimeeting-eval"].mkdir(exist_ok=True)
    for name in ("reference.rttm", "reference.uem", "reference.seglst.json"):
        destination = module.REF["alimeeting-eval"] / name
        if not destination.exists():
            module.fetch(BASE + "/paper-repro/data/alimeeting-eval/" + name, destination)

    def speaker_map(run, dataset, cache, threshold):
        name = f"speaker_map.thr{threshold}.json"
        destination = cache / "link-m2" / run / dataset / name
        if not destination.exists():
            module.fetch(LINE + f"/link-m2/{run}/{dataset}/{name}", destination)
        return destination

    module.speaker_map = speaker_map
    output = root / "report/score"
    cache = root / "score-cache"
    for run in args.runs.split(","):
        for dataset in ("ami-dev", "alimeeting-eval"):
            destination = output / run / f"{dataset}.json"
            if not destination.exists():
                module.score_one((run, dataset, output, cache, "0.4", False))
            print("E123_SCORE_COMPLETE", run, dataset, flush=True)
            subprocess.run(
                ["bbb", "sync", "--quiet", "--concurrency", "1", str(output / run) + "/", LINE + f"/score/{run}/"],
                check=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/tmp/diar-e123-20261222"))
    parser.add_argument("--runs", required=True)
    main(parser.parse_args())
