"""记录本实验 CPU 资源、现成源码及冻结评分器指纹。"""

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
from pathlib import Path

from bias_sim import PREVIOUS, ROOT, SOURCE


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    paths = [SOURCE, SOURCE.parent.parent / "reward/asr_response.py"]
    paths += [PREVIOUS / name for name in ("collector.py", "simulate_remote.py", "evaluate.py", "rules.py", "eer-prepared.pkl.gz", "openlong-prepared.pkl.gz")]
    paths += list(Path("/tmp/hotword-route-20261215/legacy_normalizer").glob("*.py"))
    scorer = Path("/tmp/eer-history-keyword-oracle-20261215/pack/speechinsight_tools_latest/linux-x64/framework-dependent/GetMetrics")
    paths.append(scorer)
    assert sha256(scorer) == "329cce87466c14b8d97a5bc05d665ebb36080601ac6057617b65aa260d3ad920"
    result = {
        "python": platform.python_version(),
        "依赖版本": {package: importlib.metadata.version(package) for package in ("tokenizers", "transformers", "nltk", "rapidfuzz", "wordfreq")},
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "nice": os.nice(0),
        "CUDA_VISIBLE_DEVICES": os.getenv("CUDA_VISIBLE_DEVICES"),
        "线程限制": {key: os.getenv(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "DOTNET_PROCESSOR_COUNT", "TOKENIZERS_PARALLELISM")},
        "节点": os.getenv("BRIX_POD", platform.node()),
        "现成源码所在HEAD": subprocess.check_output(["git", "-C", "/root/code/verl", "rev-parse", "HEAD"], text=True).strip(),
        "文件SHA256": {str(path): sha256(path) for path in paths if path.is_file()},
        "说明": "只导入现成 context_prompt.py、CPU tokenizer 和评分器；不加载模型权重，不解码，不访问 GPU。"
    }
    (ROOT / "runtime-audit-current.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
