#!/bin/bash
# P3v3 training-pod setup (run on every pod of a training pool): MOSS model (sha256-checked), CAM++,
# official MOSS repo, plugin install, training audio and trajectory jsonl from Blob.
# usage: p3v3_train_setup.sh [DATASET ...|none]   (default: ami-train alimeeting-train aishell4-train; none: eval pods)
set -euo pipefail
B=az://orngwus2cresco/data/boren/data/verl/vibevoice_asr
M=$B/base-model-compare
P=$B/diar-grpo-mwin/p3v3
D=/root/data
DS=${*:-ami-train alimeeting-train aishell4-train}
mkdir -p $D/bmc/models $D/lrl/data $D/lrl/traj
bbb sync $M/models/moss-10304d92/ $D/bmc/models/moss-10304d92/ >/dev/null
(cd $D/bmc/models/moss-10304d92 && sha256sum -c --quiet SHA256SUMS && echo MODEL_SHA_OK)
bbb sync $M/models/campplus-zh-en/ $D/bmc/models/campplus-zh-en/ >/dev/null
bbb cp $M/models/moss-repo-79c675f.tgz /tmp/ >/dev/null && tar -C $D/bmc -xzf /tmp/moss-repo-79c675f.tgz
cd /root/code/verl && pip install -q --no-deps -e plugins/vibevoice_asr && python -c "import vllm_moss_td; print('PLUGIN_OK')"
for d in $DS; do
  [ "$d" = none ] && continue
  bbb sync $P/data/$d/ $D/lrl/data/$d/ >/dev/null
  python - <<PY
import hashlib, json, pathlib
root = pathlib.Path("$D/lrl/data/$d")
receipt = json.loads((root / "receipt.json").read_text())["audio"]
rows = [json.loads(l) for l in (root / "manifest.jsonl").read_text().splitlines() if l.strip()]
bad = []
for r in rows:
    p = pathlib.Path(r["audio_path"])
    want = receipt.get(r["id"], {}).get("audio_sha256")
    if not p.exists() or not want or hashlib.file_digest(open(p, "rb"), "sha256").hexdigest() != want:
        bad.append(r["id"])
print("DATA", "$d", len(rows), "BAD", bad); assert not bad
PY
done
bbb sync $P/traj/ $D/lrl/traj/ >/dev/null
ls -la $D/lrl/traj/
echo SETUP_DONE
