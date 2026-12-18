#!/bin/bash
# Fresh-pod setup for base-model-compare: model (sha256-checked), official MOSS repo, audio, manifests.
set -euo pipefail
B=az://orngwus2cresco/data/boren/data/verl/vibevoice_asr
P=$B/paper-repro
M=$B/base-model-compare
D=/root/data
mkdir -p $D/bmc $D/vibevoice-paper-repro $D/davidai/audio
bbb sync $M/models/moss-10304d92/ $D/bmc/models/moss-10304d92/ >/dev/null
(cd $D/bmc/models/moss-10304d92 && sha256sum -c --quiet SHA256SUMS && echo MODEL_SHA_OK)
bbb cp $M/models/moss-repo-79c675f.tgz /tmp/ >/dev/null && tar -C $D/bmc -xzf /tmp/moss-repo-79c675f.tgz
bbb sync $M/scripts/ $D/bmc/scripts/ >/dev/null
bbb sync $M/manifests/ $D/bmc/manifests/ >/dev/null
bbb sync $B/paper-ami/data/audio/ $D/vibevoice-paper-ami/audio/ >/dev/null
for d in aishell4-test alimeeting-test aishell4-test-mean8 alimeeting-test-mean8; do bbb sync $P/data/$d/ $D/vibevoice-paper-repro/$d/ >/dev/null; done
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
for ds in ["aishell4-test", "alimeeting-test", "aishell4-test-mean8", "alimeeting-test-mean8"]:
    for s, a in json.loads((D / ds / "receipt.json").read_text())["audio"].items():
        n += 1
        if hashlib.file_digest(open(D / ds / "audio" / a["audio"], "rb"), "sha256").hexdigest() != a["audio_sha256"]: bad.append(a["audio"])
for m in pathlib.Path("/root/data/bmc/manifests").glob("*.jsonl"):
    for l in m.read_text().splitlines():
        if not pathlib.Path(json.loads(l)["audio_path"]).exists(): bad.append(json.loads(l)["audio_path"])
print("AUDIO_CHECKED", n, "BAD", bad); assert not bad
PY
cd /root/code/verl && git fetch -q origin exp/base-model-compare && git checkout -q FETCH_HEAD && echo "GIT $(git rev-parse HEAD)"
PYTHONPATH=$D/bmc/MOSS-Transcribe-Diarize:/root/code/verl/plugins/vibevoice_asr/src python -c "import torch,transformers,flash_attn,moss_transcribe_diarize.inference_utils,vibevoice_asr.moss.decode; print('ENV_OK',torch.__version__,transformers.__version__,flash_attn.__version__)"
echo SETUP_DONE
