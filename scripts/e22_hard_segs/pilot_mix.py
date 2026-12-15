import json
from collections import Counter
from pathlib import Path

import blobfile as bf
import datasets
import numpy as np
import yaml

from recipe.phimm.agentic.dataset import mix_datasets
from scripts.e22_hard_segs.filter_selected import DESTINATION

SEED = 20261215
EXPOSURES = 300 * 128
WORK = Path("/root/e22-pilot-filtered/mix")


def proportional_counts(weights, total):
    raw = np.asarray(weights, dtype=float) / sum(weights) * total
    counts = np.floor(raw).astype(int)
    order = sorted(range(len(weights)), key=lambda index: (-(raw[index] - counts[index]), index))
    for index in order[:total - int(counts.sum())]:
        counts[index] += 1
    assert counts.sum() == total
    return counts.tolist()


def main():
    WORK.mkdir(exist_ok=True, parents=True)
    with bf.BlobFile(DESTINATION + "filter-summary.json", "r") as stream:
        summary = json.load(stream)
    recipe = Path("plugins/phimm/src/recipe/phimm/config/v2611_dev/v2_release/remax_v2s3a_v4.yaml")
    original = yaml.safe_load(recipe.read_text())["data"]["mix"]
    assert len(original) == 1 and original[0]["shuffle"]
    original_sources = original[0]["datasource"]
    total = sum(source["sample"] for source in original_sources)
    assert total == 293048
    names = ("apptek", "voxpopuli", "quartr")
    hard_sizes = [summary["sources"][name]["after_segments"] for name in names]
    hard_limit = min(round(EXPOSURES * .2), 3 * sum(hard_sizes))
    prefix_indices = np.random.default_rng(SEED).permutation(total)[:EXPOSURES]
    hard_quota = min(int(total * hard_limit / EXPOSURES), total - 1)
    while np.count_nonzero(prefix_indices >= total - hard_quota) > hard_limit:
        hard_quota -= 1
    original_counts = proportional_counts([source["sample"] for source in original_sources], total - hard_quota)
    hard_counts = proportional_counts(hard_sizes, hard_quota)
    entries = [{**source, "sample": count} for source, count in zip(original_sources, original_counts, strict=True)]
    entries.extend({"name": "e22_hard_" + name, "sample": count, "shuffle": True}
                   for name, count in zip(names, hard_counts, strict=True))
    mixture = [{"shuffle": True, "datasource": entries}]
    synthetic = [datasets.Dataset.from_dict({"data_source": [source["name"]] * source["sample"],
                                           "segment_index": list(range(source["sample"]))})
                 for source in original_sources]
    synthetic.extend(datasets.Dataset.from_dict({"data_source": ["e22_hard_" + name] * size,
                                                 "segment_index": list(range(size))})
                     for name, size in zip(names, hard_sizes, strict=True))
    actual = mix_datasets(synthetic, mixture, train_batch_size=128, seed=SEED).select(range(EXPOSURES))
    sources = actual["data_source"]
    observed = Counter(sources)
    hard_exposures = sum(count for name, count in observed.items() if name.startswith("e22_hard_"))
    assert hard_exposures == int(np.count_nonzero(prefix_indices >= total - hard_quota))
    assert hard_exposures <= hard_limit
    segments = Counter((source, index) for source, index in zip(sources, actual["segment_index"], strict=True)
                       if source.startswith("e22_hard_"))
    histogram = Counter(segments.values())
    histogram[0] = sum(hard_sizes) - len(segments)
    report = {"seed": SEED, "steps": 300, "batch": 128, "epoch_rows": total,
              "hard_segments": sum(hard_sizes), "hard_epoch_rows": hard_quota,
              "hard_epoch_fraction": hard_quota / total, "first_38400_source_counts": dict(observed),
              "hard_actual_exposures": hard_exposures, "hard_actual_fraction": hard_exposures / EXPOSURES,
              "mean_exposures_per_selected_hard_segment": hard_exposures / sum(hard_sizes),
              "unique_hard_segments_seen": len(segments),
              "mean_exposures_per_seen_hard_segment": hard_exposures / len(segments),
              "hard_segment_exposure_histogram": dict(histogram),
              "hard_per_source": {name: {"selected": size, "exposures": observed["e22_hard_" + name],
                                         "mean_exposures_per_selected": observed["e22_hard_" + name] / size}
                                  for name, size in zip(names, hard_sizes, strict=True)},
              "datasets_version": datasets.__version__, "numpy_version": np.__version__,
              "note_zh": "以当前 mix_datasets 和顺序采样器模拟实际前300步；重复限制为全部入选段的平均值，不是每段最多3次。正式加载后须再次核验。"}
    (WORK / "mix-audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    (WORK / "treatment-mix.yaml").write_text(yaml.safe_dump(mixture, sort_keys=False))
    for path in WORK.iterdir():
        bf.copy(str(path), DESTINATION + "pilot_mix/" + path.name, overwrite=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
