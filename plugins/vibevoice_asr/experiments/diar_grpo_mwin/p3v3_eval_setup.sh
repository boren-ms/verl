#!/bin/bash
# P3v3 eval-pod setup: test-set audio + manifests for PX / M2-vLLM decoding (run after p3v3_train_setup.sh,
# which installs the model, CAM++, the MOSS repo and the plugin). Same Blob sources as base_model_compare's
# node_setup.sh, without its git checkout; adds AMI dev (official Mix-Headset audio, B0 manifest).
set -euo pipefail
B=az://orngwus2cresco/data/boren/data/verl/vibevoice_asr
P=$B/paper-repro
D=/root/data
mkdir -p $D/bmc/manifests $D/vibevoice-paper-repro $D/davidai/audio $D/b0/ami-dev/audio
bbb sync $B/base-model-compare/manifests/ $D/bmc/manifests/ >/dev/null
bbb cp $B/diar-grpo-mwin/p3v3/manifests/ami-dev.jsonl $D/bmc/manifests/ami-dev.jsonl >/dev/null
bbb sync $B/paper-ami/data/audio/ $D/vibevoice-paper-ami/audio/ >/dev/null
bbb sync $B/b0-error-analysis/data/ami-dev/audio/ $D/b0/ami-dev/audio/ >/dev/null
for d in aishell4-test alimeeting-test; do bbb sync $P/data/$d/ $D/vibevoice-paper-repro/$d/ >/dev/null; done
bbb cp $P/davidai/audio_list.tsv /tmp/davidai_audio_list.tsv >/dev/null
cut -f1,2 /tmp/davidai_audio_list.tsv | xargs -P 16 -n 2 sh -c '[ -f /root/data/davidai/audio/$1.wav ] || bbb cp "$0" /root/data/davidai/audio/$1.wav >/dev/null 2>&1'
python - <<'PY'
import hashlib, json, pathlib
bad, n = [], 0
for line in open("/tmp/davidai_audio_list.tsv"):
    src, i, sha = line.rstrip("\n").split("\t"); n += 1
    p = pathlib.Path(f"/root/data/davidai/audio/{i}.wav")
    if not p.exists() or hashlib.file_digest(open(p, "rb"), "sha256").hexdigest() != sha: bad.append(i)
D = pathlib.Path("/root/data/vibevoice-paper-repro")
for ds in ["aishell4-test", "alimeeting-test"]:
    for s, a in json.loads((D / ds / "receipt.json").read_text())["audio"].items():
        n += 1
        if hashlib.file_digest(open(D / ds / "audio" / a["audio"], "rb"), "sha256").hexdigest() != a["audio_sha256"]: bad.append(a["audio"])
for ds in ["davidai-test", "aishell4-test", "alimeeting-test", "ami-ihm", "ami-sdm", "ami-dev"]:
    for l in pathlib.Path(f"/root/data/bmc/manifests/{ds}.jsonl").read_text().splitlines():
        if l.strip() and not pathlib.Path(json.loads(l)["audio_path"]).exists(): bad.append(json.loads(l)["audio_path"])
print("EVAL_AUDIO_CHECKED", n, "BAD", bad); assert not bad
PY
echo EVAL_SETUP_DONE
