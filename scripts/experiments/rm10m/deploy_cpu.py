"""提交独立 CPU Job；不分配 GPU，也不修改任何既有 pool。"""

import argparse
import json
import subprocess
from pathlib import Path

NAME = "segcf-rm10m-prep-20261225"
REPO = Path(__file__).resolve().parents[3]
IMAGE = "iridiumsdc.azurecr.io/boren/verl-remax@sha256:d92ae2602a53dbe81fea9ee6e6c51325275b56ad2f71f26659b93155f47ff830"


def main():
    global NAME
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.audit_only:
        NAME += "-length"
    if args.summary_only:
        NAME += "-summary"
    if args.collect_only:
        NAME += "-collect"
    if args.attempt > 1:
        NAME += f"-r{args.attempt}"
    scripts = Path(__file__).parent
    contents = {p.name: p.read_text() for p in scripts.glob("*.py") if p.name != "deploy_cpu.py"}
    contents["dataset.py"] = (REPO / "plugins/phimm/src/recipe/phimm/data/dataset.py").read_text()
    contents["audio_source.py"] = (REPO / "verl/audio_source.py").read_text()
    configmap = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": NAME, "namespace": "boren"},
        "data": contents,
    }
    startup = (
        'import pathlib,shutil,subprocess,sys; p=pathlib.Path("/work/repo"); '
        '(p/"plugins/phimm/src/recipe/phimm/data").mkdir(parents=True); '
        '(p/"verl").mkdir(); '
        'shutil.copy("/bundle/dataset.py",p/"plugins/phimm/src/recipe/phimm/data/dataset.py"); '
        'shutil.copy("/bundle/audio_source.py",p/"verl/audio_source.py"); '
        'sys.exit(subprocess.call(["nice","-n","19",sys.executable,"-u","/bundle/cpu_stage0.py"]))'
    )
    env = [
        {"name": k, "value": v}
        for k, v in {
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }.items()
    ]
    if args.audit_only:
        env.append({"name": "RM10M_AUDIT_ONLY", "value": "1"})
    if args.summary_only:
        env.append({"name": "RM10M_SUMMARY_ONLY", "value": "1"})
    if args.collect_only:
        env.append({"name": "RM10M_COLLECT_ONLY", "value": "1"})
    spec = {
        "restartPolicy": "Never",
        "affinity": {
            "nodeAffinity": {
                "requiredDuringSchedulingIgnoredDuringExecution": {
                    "nodeSelectorTerms": [
                        {
                            "matchExpressions": [
                                {"key": "nvidia.com/gpu.product", "operator": "DoesNotExist"},
                                {"key": "nvidia.com/gpu.present", "operator": "NotIn", "values": ["true"]},
                            ]
                        }
                    ]
                }
            }
        },
        "containers": [
            {
                "name": "main",
                "image": IMAGE,
                "imagePullPolicy": "IfNotPresent",
                "command": ["python", "-u", "-c", startup],
                "env": env,
                "envFrom": [{"secretRef": {"name": "azure-service-principal"}}],
                "resources": {
                    "requests": {"cpu": "1", "memory": "16Gi", "ephemeral-storage": "16Gi"},
                    "limits": {"cpu": "1", "memory": "16Gi", "ephemeral-storage": "32Gi"},
                },
                "volumeMounts": [
                    {"name": "work", "mountPath": "/work"},
                    {"name": "bundle", "mountPath": "/bundle", "readOnly": True},
                ],
            }
        ],
        "volumes": [
            {"name": "work", "emptyDir": {"sizeLimit": "32Gi"}},
            {"name": "bundle", "configMap": {"name": NAME}},
        ],
    }
    job = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": NAME, "namespace": "boren"},
        "spec": {
            "backoffLimit": 0,
            "activeDeadlineSeconds": 7200,
            "template": {"metadata": {"labels": {"app": NAME}}, "spec": spec},
        },
    }
    resources = {"apiVersion": "v1", "kind": "List", "items": [configmap, job]}
    # create 会拒绝重用已有同名资源，避免覆盖或重复执行。
    subprocess.run(["kubectl", "create", "-f", "-"], input=json.dumps(resources), text=True, check=True)


if __name__ == "__main__":
    main()
# SPDX-License-Identifier: Apache-2.0
