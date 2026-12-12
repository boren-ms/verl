# Builds spec.json for p3v3_analyze.py: baselines (test sets from P3-E0d, AMI dev from p3v3-base) + checkpoints.
import json, sys
E0D = {"PX": ("e0d-m2onm3b-r{}-thr0.4", "mwin-moss-m3b-vllm-20261210-r{}"), "M2-vLLM": ("e0d-m2vllm-r{}-thr0.4", "mwin-moss-m1-vllm-20261210-r{}")}
BASE = {"PX": "px", "M2-vLLM": "m2vllm"}
systems = {}
for g in E0D:
    systems[g] = {f"r{i}": {"*": [E0D[g][0].format(i), E0D[g][1].format(i)],
                            "ami-dev": [f"p3v3-p3v3-base-{BASE[g]}-r{i}-thr0.4", f"p3v3-base-{BASE[g]}-r{i}"]} for i in (1, 2)}
cands = []
for c in sys.argv[2:]:  # e.g. rmain-s50, or rmain-s343@t=aishell4-test/ami-sdm (those datasets from the SUF=t decodes)
    c, _, extra = c.partition("@")
    tag, step = c.split("-s")
    name = f"{'R-main' if tag == 'rmain' else 'R-win'} s{step}"
    rep = lambda c, i: [f"p3v3-p3v3-{c}-px-r{i}-thr0.4", f"p3v3-{c}-px-r{i}"]
    systems[name] = {f"r{i}": rep(c, i) for i in (1, 2)}
    if extra:
        suf, dsl = extra.split("=")
        for i in (1, 2):
            systems[name][f"r{i}"] = {"*": rep(c, i), **{d: rep(c + suf, i) for d in dsl.split("/")}}
    cands.append(name)
ds = sys.argv[1].split(",")
print(json.dumps({"systems": systems, "datasets": ds, "baseline_groups": ["PX", "M2-vLLM"], "px": "PX", "candidates": cands}, indent=1))
