import csv
import difflib
import hashlib
import io
import json
import math
import multiprocessing
import re
import statistics
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import blobfile as bf
import numpy as np

from recipe.phimm.reward.asr_eval import measure_openasr_en_wer
from recipe.phimm.reward.asr_response import get_hyp_text
from recipe.phimm.utils.open_asr_normalizer.upstream.normalizer import EnglishTextNormalizer
from scripts.e22_hard_segs.analyze import distribution, rows
from scripts.e22_hard_segs.bridge_run import PUBLISH, WORK, publish

BASELINE = "az://orngwus2cresco/data/boren/outputs/v2611_eval/remax_v2s3a_v4a_final2289_open33_h0/val_data_gen/"
CURRENT = Path("/root/checkpoints/v2611_eval/e22-bridge-step0-20261215/val_data_gen")
HARD = Path("/root/checkpoints/v2611_eval/e22-bridge-hard-20261215-r1/val_data_gen")
ENGLISH = ("ami_clean", "earnings22-cleaned-aa-chunked", "gigaspeech_clean", "ls_clean", "ls_other",
           "monsoon_en_in", "spgispeech_clean", "voxpopuli-cleaned-aa", "urgent2024")
LONG = ("earnings21", "earnings22", "coraal")
NORMALIZE = EnglishTextNormalizer()
PRESERVE = EnglishTextNormalizer()
PRESERVE.ignore_patterns = r"(?!)"


def detail(row):
    value = row["asr_detail"]
    return json.loads(value) if isinstance(value, str) else value


def reference_key(info):
    reference = {key: info.get(key) for key in ("data_source", "audio_path", "prompt", "reward_model", "extra_info")}
    reference["asr_segments"] = [{key: value for key, value in segment.items() if key != "audio"}
                                 for segment in info["asr_segments"]]
    return hashlib.sha256(json.dumps(reference, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def word_categories(words):
    categories = {}
    for position, word in enumerate(words):
        if re.fullmatch(NORMALIZE.ignore_patterns, word):
            categories[position] = "hesitation"
    phrases = {"repair_marker": ("i mean", "sorry", "rather", "let me correct", "i should say"),
               "discourse_candidate": ("you know", "kind of", "sort of")}
    for category, values in phrases.items():
        for value in values:
            phrase = value.split()
            for position in range(len(words) - len(phrase) + 1):
                if words[position:position + len(phrase)] == phrase:
                    for offset in range(len(phrase)):
                        categories.setdefault(position + offset, category)
    for width in (3, 2, 1):
        for position in range(width, len(words) - width + 1):
            if words[position - width:position] == words[position:position + width]:
                for offset in range(width):
                    categories.setdefault(position + offset, "adjacent_repeat")
    return categories


def insertion_audit(reference, hypothesis):
    reference_words = PRESERVE(reference).split()
    hypothesis_words = PRESERVE(hypothesis).split()
    categories = word_categories(hypothesis_words)
    counts = Counter()
    examples = []
    for operation, _, _, start, end in difflib.SequenceMatcher(
            None, reference_words, hypothesis_words, autojunk=False).get_opcodes():
        if operation != "insert":
            continue
        inserted = hypothesis_words[start:end]
        repeated = (hypothesis_words[max(0, start - len(inserted)):start] == inserted or
                    hypothesis_words[end:end + len(inserted)] == inserted)
        for position in range(start, end):
            category = categories.get(position, "other_unverified")
            if category == "other_unverified" and repeated:
                category = "adjacent_repeat"
            counts[category] += 1
        examples.append({"inserted": " ".join(hypothesis_words[start:end]),
                         "left": " ".join(hypothesis_words[max(0, start - 4):start]),
                         "right": " ".join(hypothesis_words[end:end + 4])})
    return counts, examples


def hard_audit():
    candidates = {row["id"]: row for row in rows(WORK / "sample.jsonl")}
    report = {"limitation_zh": "模型与净稿的插入差异是参考冲突候选，不是人工听音真值，不能将模型幻觉算作参考漏词。",
              "sources": {}, "manual_text_pairs": []}
    populations = {}
    for style in ("display", "verb"):
        groups = defaultdict(list)
        for row in rows(HARD / ("e22_hard_" + style) / "0.jsonl"):
            groups[row["segment_id"]].append(row)
        assert set(groups) == set(candidates)
        populations[style] = groups
    for source in ("apptek", "voxpopuli", "quartr"):
        subset = {key: value for key, value in candidates.items() if value["source"] == source}
        source_report = {"segments": len(subset), "hours": sum(row["audio_length"] for row in subset.values()) / 3600,
                         "reference_words_preserving_hesitations": 0, "reference_category_words": {}, "styles": {}}
        reference_categories = Counter()
        for candidate in subset.values():
            words = PRESERVE(candidate["text"]).split()
            source_report["reference_words_preserving_hesitations"] += len(words)
            reference_categories.update(word_categories(words).values())
        source_report["reference_category_words"] = dict(reference_categories)
        for style in ("display", "verb"):
            insertions = Counter()
            hypothesis_word_count = 0
            means = []
            variances = []
            groups_with_style_candidates = 0
            for segment, candidate in subset.items():
                outputs = populations[style][segment]
                assert len(outputs) == len({row["uid"] for row in outputs}) == 16
                errors = [row["wer"] for row in outputs]
                means.append(statistics.mean(errors))
                variances.append(statistics.variance(errors))
                style_hits = 0
                for output in outputs:
                    hypothesis = get_hyp_text(detail(output)["segment_outputs"], version=2609)
                    hypothesis_word_count += len(PRESERVE(hypothesis).split())
                    result = measure_openasr_en_wer(hypothesis, candidate["text"])
                    assert result["n_err"] == output["n_err"] and result["n_ref"] == output["n_ref"]
                    counts, _ = insertion_audit(candidate["text"], hypothesis)
                    insertions.update(counts)
                    style_hits += sum(value for category, value in counts.items() if category != "other_unverified") > 0
                groups_with_style_candidates += style_hits >= 12
                if style == "verb":
                    representative = sorted(outputs, key=lambda row: (row["wer"], row["uid"]))[7]
                    hypothesis = get_hyp_text(detail(representative)["segment_outputs"], version=2609)
                    counts, examples = insertion_audit(candidate["text"], hypothesis)
                    report["manual_text_pairs"].append({"id": segment, "source": source, "reference": candidate["text"],
                                                        "audio_path": candidate["audio_path"], "audio_length": candidate["audio_length"],
                                                        "verb_hypothesis": hypothesis,
                                                        "inserted_category_words": dict(counts), "insertions": examples})
            denominator = source_report["reference_words_preserving_hesitations"] * 16
            source_report["styles"][style] = {
                "rollouts": 16 * len(subset), "mean_wer_distribution": distribution(means),
                "hypothesis_words_preserving_hesitations_all_rollouts": hypothesis_word_count,
                "net_hyp_minus_reference_words_per_single_pass": (hypothesis_word_count - denominator) / 16,
                "net_hyp_minus_reference_words_per_100_reference_words": (hypothesis_word_count / denominator - 1) * 100,
                "variance_distribution": distribution(variances), "inserted_candidate_words_all_rollouts": dict(insertions),
                "inserted_candidate_words_per_100_reference_words": {
                    category: value / denominator * 100 for category, value in insertions.items()},
                "groups_with_style_candidates_in_at_least_12_of_16": groups_with_style_candidates,
                "eligible_by_original_thresholds": sum(.05 <= mean <= .40 and variance >= .0004
                                                       for mean, variance in zip(means, variances, strict=True))}
        report["sources"][source] = source_report
    pairs = report.pop("manual_text_pairs")
    (WORK / "text-audit-pairs.json").write_text(json.dumps(pairs, ensure_ascii=False, indent=2))
    (WORK / "hard-audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    publish(WORK / "text-audit-pairs.json")
    publish(WORK / "hard-audit.json")
    print("难段小样本审计完成", json.dumps(report, ensure_ascii=False), flush=True)


def loaded(path):
    result = {}
    for row in rows(path):
        info = detail(row)
        key = reference_key(info)
        assert key not in result, "重复参考身份，不能任意配对"
        result[key] = row
    return result


def rescore_counts(row, scorer="current"):
    info = detail(row)
    if scorer == "e7":
        from scripts.e22_hard_segs.frozen_scorer import measure_frozen_wer

        measure = measure_frozen_wer
    elif scorer == "current":
        measure = measure_openasr_en_wer
    else:
        raise ValueError(f"未知 scorer: {scorer}")
    result = measure(get_hyp_text(info["segment_outputs"], version=2609), info["reward_model"]["ground_truth"])
    return {key: result[key] for key in ("n_err", "n_ref", "n_sub", "n_del", "n_ins")}


def corpus_counts(population, workers=4, scorer="current", keep_parent_counts=False):
    official = Counter()
    stored_dsi = Counter()
    stored_dsi_rows = 0
    rescored = Counter()
    mismatches = 0
    rescored_parent_errors = []
    rescored_parent_references = []
    parent_counts = []
    reference_count_mismatches = 0
    context = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) if workers > 1 else nullcontext()
    with context as executor:
        score = partial(rescore_counts, scorer=scorer)
        results = executor.map(score, population.values(), chunksize=4) if executor else map(score, population.values())
        for row, result in zip(population.values(), results, strict=True):
            official.update({"n_err": row["n_err"], "n_ref": row["n_ref"]})
            if all(isinstance(row.get(key), (int, float)) for key in ("n_sub", "n_del", "n_ins")):
                stored_dsi.update({key: row[key] for key in ("n_sub", "n_del", "n_ins")})
                stored_dsi_rows += 1
            rescored.update(result)
            if keep_parent_counts:
                parent_counts.append(result)
            rescored_parent_errors.append(result["n_err"])
            rescored_parent_references.append(result["n_ref"])
            reference_count_mismatches += result["n_ref"] != row["n_ref"]
            mismatches += result["n_err"] != row["n_err"] or result["n_ref"] != row["n_ref"]
    report = {"official": dict(official), "rescored_dsi": dict(rescored), "rescoring_mismatch_rows": mismatches,
            "rescored_parent_errors": rescored_parent_errors,
            "rescored_parent_references": rescored_parent_references,
            "rescoring_reference_count_mismatch_rows": reference_count_mismatches,
            "stored_dsi_rows": stored_dsi_rows,
            "stored_dsi": dict(stored_dsi) if stored_dsi_rows == len(population) else None,
            "stored_dsi_consistent_with_n_err": sum(stored_dsi.values()) == official["n_err"] if stored_dsi_rows == len(population) else None,
            "official_wer": official["n_err"] / official["n_ref"],
            "rescored_wer": rescored["n_err"] / rescored["n_ref"]}
    if keep_parent_counts:
        report["rescored_parent_counts"] = parent_counts
    return report


def bridge_audit(candidate_root=None, output_dir=None, publisher=publish, include_metadata=True):
    candidate_root = Path(candidate_root) if candidate_root else CURRENT
    output_dir = Path(output_dir) if output_dir else WORK
    report = {"baseline": BASELINE, "candidate": str(candidate_root), "n_boot": 2000, "seed": 0,
              "datasets": {}, "note_zh": "桥接不是训练收益；DSI用当前同款English scorer重算，若与保存计数不符另报，不能混作同一口径。"}
    bootstrap = {}
    rescored_bootstrap = {}
    earnings = None
    rng = np.random.default_rng(0)
    for source in LONG + ENGLISH:
        baseline = loaded(BASELINE + source + "/0.jsonl")
        candidate = loaded(candidate_root / source / "0.jsonl")
        assert set(baseline) == set(candidate), (source, len(baseline), len(candidate))
        keys = sorted(baseline)
        errors_baseline = np.asarray([baseline[key]["n_err"] for key in keys])
        errors_candidate = np.asarray([candidate[key]["n_err"] for key in keys])
        references_baseline = np.asarray([baseline[key]["n_ref"] for key in keys])
        references_candidate = np.asarray([candidate[key]["n_ref"] for key in keys])
        reference_counts = corpus_counts({key: baseline[key] for key in keys})
        candidate_counts = corpus_counts({key: candidate[key] for key in keys})
        rescored_baseline = np.asarray(reference_counts.pop("rescored_parent_errors"))
        rescored_candidate = np.asarray(candidate_counts.pop("rescored_parent_errors"))
        rescored_references = np.asarray(reference_counts.pop("rescored_parent_references"))
        assert np.array_equal(rescored_references, candidate_counts.pop("rescored_parent_references"))
        samples_baseline = []
        samples_candidate = []
        rescored_gains = []
        rescored_samples_baseline = []
        rescored_samples_candidate = []
        for _ in range(2000):
            positions = rng.integers(0, len(keys), len(keys))
            samples_baseline.append(errors_baseline[positions].sum() / references_baseline[positions].sum())
            samples_candidate.append(errors_candidate[positions].sum() / references_candidate[positions].sum())
            rescored_gains.append(1 - rescored_candidate[positions].sum() / rescored_baseline[positions].sum())
            rescored_samples_baseline.append(rescored_baseline[positions].sum() / rescored_references[positions].sum())
            rescored_samples_candidate.append(rescored_candidate[positions].sum() / rescored_references[positions].sum())
        samples_baseline = np.asarray(samples_baseline)
        samples_candidate = np.asarray(samples_candidate)
        gains = 1 - samples_candidate / samples_baseline
        bootstrap[source] = (samples_baseline, samples_candidate)
        rescored_bootstrap[source] = (np.asarray(rescored_samples_baseline), np.asarray(rescored_samples_candidate))
        audit = {"parents": len(keys), "baseline": reference_counts, "candidate": candidate_counts,
                 "stored_reference_count_changed_parents": int(np.count_nonzero(references_baseline != references_candidate)),
                 "relative_gain": 1 - candidate_counts["official_wer"] / reference_counts["official_wer"],
                 "same_current_scorer_relative_gain": 1 - candidate_counts["rescored_wer"] / reference_counts["rescored_wer"],
                 "same_current_scorer_relative_gain_ci95": np.quantile(rescored_gains, [.025, .975]).tolist(),
                 "relative_gain_ci95": np.quantile(gains, [.025, .975]).tolist(),
                 "changed_parent_outputs": sum(detail(baseline[key])["segment_outputs"] !=
                                               detail(candidate[key])["segment_outputs"] for key in keys)}
        report["datasets"][source] = audit
        partial = output_dir / "bridge-audit.partial.json"
        partial.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        publisher(partial)
        if source == "earnings22":
            earnings = baseline
        print("桥接完成", source, json.dumps(audit, ensure_ascii=False), flush=True)
    for label, sources in (("OpenLong三集等权", LONG), ("OpenEN九集等权", ENGLISH)):
        reference = statistics.mean(report["datasets"][source]["baseline"]["official_wer"] for source in sources)
        current = statistics.mean(report["datasets"][source]["candidate"]["official_wer"] for source in sources)
        reference_samples = sum(bootstrap[source][0] for source in sources) / len(sources)
        current_samples = sum(bootstrap[source][1] for source in sources) / len(sources)
        report[label] = {"baseline_wer": reference, "candidate_wer": current, "relative_gain": 1 - current / reference,
                         "relative_gain_ci95": np.quantile(1 - current_samples / reference_samples, [.025, .975]).tolist()}
        rescored_reference = statistics.mean(report["datasets"][source]["baseline"]["rescored_wer"] for source in sources)
        rescored_current = statistics.mean(report["datasets"][source]["candidate"]["rescored_wer"] for source in sources)
        rescored_reference_samples = sum(rescored_bootstrap[source][0] for source in sources) / len(sources)
        rescored_current_samples = sum(rescored_bootstrap[source][1] for source in sources) / len(sources)
        report[label].update({"same_current_scorer_baseline_wer": rescored_reference,
                              "same_current_scorer_candidate_wer": rescored_current,
                              "same_current_scorer_relative_gain": 1 - rescored_current / rescored_reference,
                              "same_current_scorer_relative_gain_ci95": np.quantile(
                                  1 - rescored_current_samples / rescored_reference_samples, [.025, .975]).tolist()})
    (output_dir / "bridge-audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    publisher(output_dir / "bridge-audit.json")
    if include_metadata:
        metadata_and_bound(earnings, report["datasets"]["earnings22"]["baseline"])
    return report


def metadata_and_bound(earnings, baseline_counts):
    with bf.BlobFile(PUBLISH + "earnings22-official-metadata.csv", "rb") as stream:
        raw = stream.read()
    assert hashlib.sha256(raw).hexdigest() == "52dbda11f4abbabf1b59dedae315d5873d6ccfe75104d1bce3d8ab24341f28e1"
    metadata = {row["File ID"]: row for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))}
    mapping_path = WORK / "company-mapping.json"
    identity_mapping = json.loads(mapping_path.read_text())["mapping"] if mapping_path.exists() else {}
    regions = defaultdict(Counter)
    mappings = []
    lexical_categories = Counter()
    scoring_categories = Counter()
    scoring_denominator = 0
    lexical_denominator = 0
    for row in earnings.values():
        info = detail(row)
        text = info["reward_model"]["ground_truth"]
        mapped = identity_mapping.get(reference_key(info))
        identifier = mapped["file_id"] if mapped else "unknown"
        official = metadata.get(identifier, {})
        country = official.get("Country by Ticker", "unknown")
        region = official.get("UN Defined", "unknown")
        regions[region].update({"parents": 1, "n_ref": row["n_ref"], "n_err": row["n_err"]})
        mappings.append({"file_id": identifier, "country_by_ticker": country, "un_defined_region": region,
                         "n_ref": row["n_ref"], "n_err": row["n_err"]})
        lexical_words = PRESERVE(text).split()
        scoring_words = NORMALIZE(text).split()
        lexical_categories.update(word_categories(lexical_words).values())
        lexical_denominator += len(lexical_words)
        scoring_categories.update(word_categories(scoring_words).values())
        scoring_denominator += len(scoring_words)
    marked = sum(scoring_categories.values())
    risk_baseline_wer = baseline_counts["rescored_wer"]
    regression_deletions = math.ceil(.011 * risk_baseline_wer * scoring_denominator)
    report = {"metadata_url": "https://raw.githubusercontent.com/revdotcom/speech-datasets/main/earnings22/metadata.csv",
              "metadata_sha256": hashlib.sha256(raw).hexdigest(), "metadata_rows": len(metadata),
              "mapped_parents": sum(row["file_id"] != "unknown" for row in mappings),
              "regions": dict(regions), "mappings": mappings,
              "semantics_zh": "原发布Country by Ticker及UN Defined公司/股票代码地区代理，不是说话人口音或母语，也不独立核实公司总部。",
              "lexical_category_words_preserving_hesitations": dict(lexical_categories),
              "lexical_reference_words_preserving_hesitations": lexical_denominator,
              "scored_reference_category_words": dict(scoring_categories), "scored_reference_words": scoring_denominator,
              "deletion_risk_baseline_wer": risk_baseline_wer,
              "deletion_risk_baseline_zh": "V4A旧final输出，使用本轮同一English scorer重新计分，非旧存储计数。",
              "conditional_all_marked_words_deleted_upper_bound": {
                  "extra_deletions": marked, "extra_deletion_rate": marked / scoring_denominator,
                  "relative_gain_lower_proxy": -(marked / scoring_denominator) / risk_baseline_wer,
                  "extra_deletions_for_relative_regression_1p1_percent": regression_deletions,
                  "fraction_of_marked_words_at_1p1_percent": regression_deletions / marked if marked else None,
                  "limitation_zh": "仅对已标记词类的全删情景上限，不是预测、不是所有内容删除的严格上限；包含可能已经删除的词、合法语义词和标记误判，因此保守；不乘20%配额假装成因果估计。uh/um等被评测normalizer忽略，原始少词不直接等于WER删除。"}}
    (WORK / "company-regions-and-deletion-bound.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    publish(WORK / "company-regions-and-deletion-bound.json")


def wait_for_submission(submission):
    while True:
        try:
            state = json.loads((WORK / "status.json").read_text())["jobs"].get(submission)
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(1)
            continue
        if state == "succeeded":
            return
        if state in ("failed", "stopped"):
            raise RuntimeError((submission, state))
        time.sleep(10)


def main():
    wait_for_submission("e22-bridge-step0-20261215")
    bridge_audit()
    wait_for_submission("e22-bridge-hard-20261215-r1")
    hard_audit()


if __name__ == "__main__":
    main()
