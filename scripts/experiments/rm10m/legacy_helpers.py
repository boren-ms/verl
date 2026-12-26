"""保留原 rmL 准备脚本使用的构造辅助逻辑；split 取本次冻结 checkout。"""

import ast
import gzip
import hashlib
import json
import random
from collections.abc import Sequence as SequenceABC

import blobfile as bf

RS6 = "152a26f3ce25318e1f241e14c51e5bcd9f566ddd"
BLOB = "az://orngwus2cresco/data/boren/data/Training/"
DATASET = "plugins/phimm/src/recipe/phimm/data/dataset.py"
SOURCES = [("earnings", 22481, 43), ("fisher", 25994, 47), ("quartr", 9219, 53), ("ml1k", 11000, 51), ("fl", 1928, 45)]
OTHER_ROWS = 104434


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            checksum.update(chunk)
    return checksum.hexdigest()


def read_rows(path):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def cached(uri, root):
    suffix = ".jsonl.gz" if uri.endswith(".gz") else ".jsonl"
    target = root / (hashlib.sha256(uri.encode()).hexdigest() + suffix)
    if not target.exists():
        temporary = target.with_suffix(target.suffix + ".tmp")
        with bf.BlobFile(uri, "rb") as source, temporary.open("wb") as destination:
            while chunk := source.read(4 * 1024 * 1024):
                destination.write(chunk)
        temporary.replace(target)
    return target


class OneRow:
    def __init__(self, row, index):
        self.row, self.index = row, index

    def map(self, function, **kwargs):
        return {**self.row, **function(self.row, self.index)}


def production_split(repo):
    tree = ast.parse((repo / DATASET).read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "random_split")
    namespace = {"SequenceABC": SequenceABC, "random": random}
    audio_source = (repo / "verl/audio_source.py").read_text()
    exec(compile(audio_source, "verl/audio_source.py", "exec"), namespace)
    exec(compile(ast.Module(body=[function], type_ignores=[]), DATASET, "exec"), namespace)
    return namespace["random_split"]


def duration_map(root):
    path = cached(BLOB + "random_sc4_segcf_repro_twice_min1s_20261215_v1/multilingual_1k_sc4_2x.jsonl.gz", root)
    return {
        row["audio_path"][0].rsplit("#", 1)[0].removesuffix("#0%:100%"): row["audio_length"] for row in read_rows(path)
    }


# SPDX-License-Identifier: Apache-2.0
