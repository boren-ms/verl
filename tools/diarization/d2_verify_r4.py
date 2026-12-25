"""CPU 逐条重算 R4 候选计数，并与冻结 R6 P5a 逐组核验。"""

import argparse
import hashlib
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from d2_sample import load_rows
from d2_select import candidate_info, p5a
from vibevoice_asr.meeting_eval import QwenNormalizer


def main(args):
    specification = importlib.util.spec_from_file_location("r6_rank_reference", args.r6_rank)
    frozen = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(frozen)
    rows = {row["id"]: row for row in load_rows(args.data)}
    for line in (args.archive / "MANIFEST.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        path = args.archive / name.lstrip("*")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"R4 hash mismatch: {path}")
    raw, scored = {}, {}
    for shard in range(8):
        for candidate in map(json.loads, (args.archive / f"raw-{shard}.jsonl").read_text().splitlines()):
            raw[candidate["id"], candidate["temperature"], candidate["candidate"]] = candidate
        for record in json.loads((args.archive / f"scored-{shard}.json").read_text()):
            scored[record["id"], record["temperature"], record["candidate"]] = record
    if set(raw) != set(scored) or len(raw) != 4950:
        raise ValueError("R4 coverage mismatch")
    normalize = {
        source: QwenNormalizer(str(args.qwen_eval), "en" if source == "ami_train" else "zh", source != "ami_train")
        for source in {r["source"] for r in scored.values()}
    }
    infos, empty, compared = {}, 0, 0
    for index, (key, record) in enumerate(scored.items()):
        row = rows[key[0]]
        current = candidate_info(row, raw[key], normalize[row["source"]])
        assert current["invalid"] == int(not record["valid"]), key
        if record["empty_reference"]:
            assert current["ref_s"] == 0, key
            empty += 1
        else:
            if record["valid"]:
                np.testing.assert_allclose(
                    [current[k] for k in ("ref_s", "miss_s", "fa_s", "conf_s")],
                    [record["acc"][k] for k in ("ref_s", "miss_s", "fa_s", "conf_s")],
                    rtol=0,
                    atol=1e-8,
                    err_msg=str(key),
                )
            assert current["rank_text_len"] == record["text"]["length"], key
            assert current["rank_text_err"] == record["text"]["cp_errors"], key
            compared += 1
        infos[key] = current
        if (index + 1) % 100 == 0:
            print("R4_COUNTS_EXACT", index + 1, flush=True)
    groups = defaultdict(list)
    for identifier, temperature, candidate in infos:
        if temperature:
            groups[identifier, temperature].append(candidate)
    comparisons = 0
    for (identifier, temperature), candidates in groups.items():
        greedy = infos[identifier, 0.0, 0]
        for n in (8, 16):
            group = [infos[identifier, temperature, i].copy() for i in sorted(candidates)[:n]]
            for info in group:
                info.update(
                    rank_greedy_text_err=greedy["rank_text_err"],
                    rank_greedy_text_len=greedy["rank_text_len"],
                    greedy_invalid=greedy["invalid"],
                )
            np.testing.assert_array_equal(p5a(group), frozen.group_rank_rewards([identifier] * n, group, "P5a"))
            comparisons += 1
    result = {
        "candidates": len(raw),
        "nonempty_counts_exact": compared,
        "empty_reference_candidates": empty,
        "rank_groups_exact": comparisons,
        "r6_rank_sha256": hashlib.sha256(args.r6_rank.read_bytes()).hexdigest(),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--r6-rank", type=Path, required=True)
    parser.add_argument("--qwen-eval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
