"""在许可pool准备E线GPU运行必需的冻结资产，不申请凭证。"""

import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path("/root/data/e123")
BMC = Path("/root/data/bmc")
BASE = "az://orngwus2cresco/data/boren/data/verl/vibevoice_asr"
LINE = BASE + "/diar-grpo-mwin/600s-next-20261219/line5-other-methods"


def command(*args, **kwargs):
    subprocess.run(list(args), check=True, **kwargs)


def download(uri, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary = destination.with_name(destination.name + ".partial")
        command("bbb", "cp", "--quiet", uri, str(temporary))
        temporary.replace(destination)


def prepare():
    if os.environ.get("RCALL_JOB_NAME") != "diar-d123-n1-critical":
        raise ValueError("Refuse to prepare another pool")
    ROOT.mkdir(parents=True, exist_ok=True)
    BMC.mkdir(parents=True, exist_ok=True)
    download(os.environ["E123_ALLOCATION_URI"], ROOT / "budget-limit.json")
    download(BASE + "/diar-grpo-mwin/600s-next-20261219/line2-r4-reward/runtime/r4-g4-assets.tgz", ROOT / "assets.tgz")
    command("tar", "-xzf", str(ROOT / "assets.tgz"), "-C", "/root/data")
    for model in ("moss-10304d92", "campplus-zh-en"):
        command(
            "bbb",
            "sync",
            "--quiet",
            "--concurrency",
            "4",
            BASE + f"/base-model-compare/models/{model}/",
            str(BMC / "models" / model) + "/",
        )
    command("sha256sum", "-c", "--quiet", "SHA256SUMS", cwd=BMC / "models/moss-10304d92")
    download(BASE + "/base-model-compare/models/moss-repo-79c675f.tgz", ROOT / "moss.tgz")
    command("tar", "-xzf", str(ROOT / "moss.tgz"), "-C", str(BMC))
    command(
        "bbb",
        "sync",
        "--quiet",
        "--concurrency",
        "4",
        BASE + "/b0-error-analysis/data/ami-dev/audio/",
        "/root/data/b0/ami-dev/audio/",
    )
    command(
        "bbb",
        "sync",
        "--quiet",
        "--concurrency",
        "4",
        BASE + "/paper-repro/data/alimeeting-eval/",
        "/root/data/vibevoice-paper-repro/alimeeting-eval/",
    )
    (BMC / "manifests/alimeeting-eval.jsonl").write_bytes(
        Path("/root/data/vibevoice-paper-repro/alimeeting-eval/manifest.jsonl").read_bytes()
    )
    download(
        BASE + "/diar-grpo-mwin/600s-next-20261219/line4-new-directions/d2/v2-launch.json", ROOT / "e1/v2-launch.json"
    )
    download(LINE + "/e1/train.gold.cef87e33.jsonl", ROOT / "e1/train.gold.jsonl")
    download(LINE + "/e1/precheck-ready.json", ROOT / "e1/precheck-ready.json")
    expected = {
        ROOT / "e1/train.gold.jsonl": "cef87e33f6ad14563df3ef5fcc85d150edb24625f8e18c2ae4522ffdcdfd82b6",
        Path(
            "/root/data/r4/data/train.win600.v2.jsonl"
        ): "0982b2eb29e546478f4631e5e1e502706f11771e1b5dca8cebc01a6ccfddb955",
        Path(
            "/root/data/wvote/score/protocol/rescore.py"
        ): "0bd9c93297790083fd41009ac991b68916113cf81d9e9b5d0644b13869548ac1",
        Path(
            "/root/data/wvote/score/protocol/text_metrics.py"
        ): "8ffb1232365af7cdf34c2884eaca734b32fd23c59cab115bf08dd202dd318d6f",
    }
    for path, digest in expected.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen asset mismatch: {path}")
    for dataset, count in (("ami-dev", 18), ("alimeeting-eval", 8)):
        rows = [
            json.loads(line) for line in (BMC / f"manifests/{dataset}.jsonl").read_text().splitlines() if line.strip()
        ]
        if len(rows) != count or not all(Path(row["audio_path"]).is_file() for row in rows):
            raise ValueError(f"Evaluation audio incomplete: {dataset}")
    command(
        "uv",
        "pip",
        "install",
        "--system",
        "--no-deps",
        "--no-build-isolation",
        "-e",
        ".",
        "-e",
        "plugins/phimm",
        "-e",
        "plugins/vibevoice_asr",
        cwd=Path(__file__).resolve().parents[2],
    )
    (ROOT / "runtime-ready.json").write_text(
        json.dumps(
            {
                "asset_sha256": {str(path): digest for path, digest in expected.items()},
                "wandb_auth_present": bool(os.environ.get("WANDB_API_KEY")),
            },
            indent=2,
        )
        + "\n"
    )
    print("E123_RUNTIME_READY", flush=True)


if __name__ == "__main__":
    prepare()
