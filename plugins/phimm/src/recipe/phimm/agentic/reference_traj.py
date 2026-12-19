"""LUFFY-style reference trajectories for ReMax ASR groups.

One prompt can replace one on-policy sample with the dataset reference. The
reference response keeps the greedy response's original leading header lines
and appends the raw reference text, matching the gt-traj precheck. Its
advantage is ``R_train(reference | greedy) - baseline``, capped above and
optionally floored at zero. The actor trains that row with the same policy loss
(``actor.policy_loss.loss_mode``, e.g. GSPO) as the sampled rows. Its rollout
log-probabilities are replaced by the actor's recomputed old log-probabilities,
so the rollout importance weight is 1 and, with one update per step, the
sequence ratio is 1: the row's gradient is A / |y| * sum_t grad log pi(y_t).
"""

import hashlib
import json
import os
import re
import warnings

import blobfile as bf

LEXICAL_MEASURES = ("char", "word", "word_del", "word_ins", "word_kw")
EXCLUSION_REASONS = ("header", "lexical", "no_lexical", "wer_hyp_ratio")
# Per-row tensor field marking reference trajectories in TransferQueue.
REFERENCE_FIELD = "luffy_reference"
# Per-prompt non-tensor field carrying the prepared reference trajectory.
PLAN_FIELD = "asr_reference_traj"


def reference_options(config):
    """Return the enabled reference-trajectory options, or None when disabled."""
    options = (config.get("asr", {}) or {}).get("reference_trajectory", None) or {}
    if not options.get("enable", False):
        return None
    return options


def reference_response(raw, reference, language):
    """Keep the greedy response's original leading language and style lines."""
    line_pattern = re.compile(
        r"[ \t]*(?:<(?:src|tgt)=[^>\r\n]+>[ \t]*(?:\r?\n)?"
        rf"|<(?:src|tgt)=(?:{re.escape(language)}[ \t]*(?:\r?\n|$)|[ \t]*\r?\n)?"
        r"|<(?:VERBAT[^>\r\n]*|LEXICAL|READABLE|TXT)>+[ \t]*(?:\r?\n)?)",
        re.IGNORECASE,
    )
    end = 0
    while match := line_pattern.match(raw, end):
        end = match.end()
    header = raw[:end]
    language_headers = re.findall(r"<src=([^>\r\n]+)><tgt=([^>\r\n]+)>", header, re.IGNORECASE)
    issues = []
    if not language_headers:
        issues.append("missing_language_header")
    elif any(src != language or tgt != language for src, tgt in language_headers):
        issues.append("unexpected_language_header")
    if len(language_headers) > 1:
        issues.append("repeated_language_header")
    if any(header.lower().count(f"<{tag}=") != len(language_headers) for tag in ("src", "tgt")):
        issues.append("malformed_language_header")
    style = re.sub(r"[ \t]*<src=[^>\r\n]+><tgt=[^>\r\n]+>[ \t]*\r?\n", "", header, flags=re.IGNORECASE)
    if style != "<VERBATIM>\n":
        issues.append("nonstandard_verbatim_header")
    return header + reference, header, issues


def exclusion_reasons(reference, greedy_scores, greedy_cleaned, header_issues, reference_scores):
    """Apply the precheck's do-not-inject rules to one prompt.

    Mirrors the precheck selection exactly: nonstandard header, imperfect
    reference lexical self-score, reference without word characters, or
    greedy WER >= 1 with cleaned hypothesis words >= 2x reference words.
    """
    if "word" not in greedy_scores or any(key not in reference_scores for key in LEXICAL_MEASURES):
        return ["missing_lexical_measure"]
    n_ref = len(reference.split())
    # Recover the integer error count as the precheck did, so 0.1-style float
    # boundaries land in the same bucket.
    errors = round((1 - greedy_scores["word"]) * max(n_ref, 1))
    wer = errors / max(n_ref, 1)
    reasons = []
    if header_issues:
        reasons.append("header")
    if any(reference_scores[key] != 1 for key in LEXICAL_MEASURES):
        reasons.append("lexical")
    if not re.search(r"\w", reference):
        reasons.append("no_lexical")
    if wer >= 1 and len(greedy_cleaned.split()) >= 2 * max(n_ref, 1):
        reasons.append("wer_hyp_ratio")
    return reasons


def clip_advantage(raw, cap, clamp_negative):
    """Return (advantage, capped, zeroed) for ``min(raw, cap)`` with an optional zero floor."""
    advantage, capped, zeroed = raw, False, False
    if cap is not None and advantage > cap:
        advantage, capped = float(cap), True
    if clamp_negative and advantage < 0:
        advantage, zeroed = 0.0, True
    return float(advantage), capped, zeroed


def load_exclusion_list(path, sha256=None, expected_rows=None):
    """Load ``{(data_source, id)}`` from the precheck's offline do-not-inject list.

    ``sha256`` (of the file bytes) and ``expected_rows`` pin the exact list an experiment used.
    """
    if not path:
        return frozenset()
    with bf.BlobFile(str(path), "rb") as stream:
        data = stream.read()
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"Reference exclusion list {path} does not match sha256 {sha256}")
    payload = json.loads(data)
    rows = payload["rows"]
    keys = frozenset((row["data_source"], str(row["id"])) for row in rows)
    if len(keys) != len(rows) or ("n" in payload and payload["n"] != len(rows)):
        raise ValueError(f"Reference exclusion list {path} has duplicate or missing rows")
    if expected_rows is not None and len(rows) != expected_rows:
        raise ValueError(f"Reference exclusion list {path} has {len(rows)} rows, expected {expected_rows}")
    return keys


def reference_row_mask(flags, response_mask):
    """Rows that are real reference trajectories (padding copies a template row's flag)."""
    return flags.bool().reshape(-1) & (response_mask.sum(dim=-1) > 0)


def reference_token_metrics(old_log_probs, entropy, response_mask, is_reference):
    """Per-step reference/on-policy token statistics from padded [batch, length] tensors."""

    mask = response_mask.bool()
    reference = mask & is_reference.unsqueeze(-1)
    on_policy = mask & ~is_reference.unsqueeze(-1) & (response_mask.sum(dim=-1, keepdim=True) > 0)
    metrics = {"luffy/ref_rows": float(is_reference.sum())}
    if reference.any():
        log_probs = old_log_probs[reference].float()
        probs = log_probs.exp()
        metrics.update(
            {
                "luffy/ref_token_logprob_mean": float(log_probs.mean()),
                "luffy/ref_token_prob_mean": float(probs.mean()),
                "luffy/ref_seq_logprob_mean": float((old_log_probs.float() * reference).sum(-1)[is_reference].mean()),
                "luffy/ref_entropy": float(entropy[reference].float().mean()),
            }
        )
    if on_policy.any():
        # Same seq-mean-token-mean form as actor/entropy, restricted to on-policy rows.
        rows = on_policy.any(dim=-1)
        per_row = (entropy.float() * on_policy).sum(-1)[rows] / on_policy.sum(-1)[rows]
        metrics["luffy/onpolicy_entropy"] = float(per_row.mean())
        metrics["luffy/onpolicy_token_logprob_mean"] = float(old_log_probs[on_policy].float().mean())
    return metrics


def split_reward_infos(records):
    """Split per-row reward_extra_info into (on-policy ASR infos, luffy prompt infos, reference infos)."""
    from collections import defaultdict

    asr, prompt, reference = defaultdict(list), defaultdict(list), defaultdict(list)
    for record in records:
        if record.get("luffy_reference"):
            for key, value in record.items():
                reference[key].append(value)
            continue
        for key, value in record.items():
            (prompt if key.startswith("luffy_") else asr)[key].append(value)
    return asr, prompt, reference


def luffy_reward_metrics(prompt, reference, n_on_policy):
    """Aggregate per-prompt injection decisions and reference advantages for W&B."""
    import numpy as np

    metrics = {}
    for key, values in prompt.items():
        values = np.asarray(values, dtype=np.float64)
        name = key.removeprefix("luffy_")
        if name == "onpolicy_adv":
            metrics["luffy/onpolicy_adv_mean"] = float(values.mean())
            metrics["luffy/onpolicy_adv_pos_frac"] = float((values > 0).mean())
            continue
        # Every prompt contributes exactly n_on_policy on-policy rows.
        metrics[f"luffy/{name}_frac"] = float(values.mean())
        metrics[f"luffy/{name}_count"] = float(values.sum() / n_on_policy)
    n = len(reference.get("luffy_ref_adv", []))
    metrics["luffy/ref_count"] = float(n)
    if n:
        for key in ("luffy_ref_adv_raw", "luffy_ref_adv", "luffy_ref_response_length", "score"):
            values = np.asarray(reference[key], dtype=np.float64)
            metrics[f"luffy/{key.removeprefix('luffy_')}_mean"] = float(values.mean())
        for key in ("luffy_ref_capped", "luffy_ref_zeroed"):
            values = np.asarray(reference[key], dtype=np.float64)
            metrics[f"luffy/{key.removeprefix('luffy_')}_frac"] = float(values.mean())
            metrics[f"luffy/{key.removeprefix('luffy_')}_count"] = float(values.sum())
        raw = np.asarray(reference["luffy_ref_adv_raw"], dtype=np.float64)
        metrics["luffy/ref_adv_raw_neg_frac"] = float((raw < 0).mean())
    return metrics


def validate_reference_config(config):
    """Fail before launch when reference trajectories cannot run as specified."""
    options = reference_options(config)
    if not options:
        return
    if config.algorithm.adv_estimator != "remax":
        raise ValueError("Reference trajectories require algorithm.adv_estimator=remax")
    if config.actor_rollout_ref.rollout.n < 2:
        raise ValueError("Reference trajectories require actor_rollout_ref.rollout.n >= 2")
    correction = config.algorithm.get("rollout_correction") or {}
    if correction.get("bypass_mode", False):
        raise ValueError("Reference trajectories need recomputed old log-probs (rollout_correction.bypass_mode=false)")
    if correction.get("rollout_rs"):
        raise ValueError("Reference trajectories do not support rollout rejection sampling")
    # The batch mean would include reference rows and rescale on-policy importance weights.
    if correction.get("rollout_is") and correction.get("rollout_is_batch_normalize", False):
        raise ValueError("Reference trajectories do not support rollout_correction.rollout_is_batch_normalize=true")
    # Reward KL is folded into token rewards before ReMax, so the reference advantage would no longer be
    # the capped, non-negative value. The actor KL loss (use_kl_loss) is unaffected and stays allowed.
    # The fused old/ref log-prob call (VERL_FUSE_OLD_LOG_PROB_REF=1) skips the trainer's
    # _compute_old_log_prob override that gives reference rows their rollout log-probabilities.
    env = (((config.get("ray_kwargs") or {}).get("ray_init") or {}).get("runtime_env") or {}).get("env_vars") or {}
    if str(env.get("VERL_FUSE_OLD_LOG_PROB_REF", os.environ.get("VERL_FUSE_OLD_LOG_PROB_REF", "0"))) == "1":
        raise ValueError("Reference trajectories do not support VERL_FUSE_OLD_LOG_PROB_REF=1")
    if config.algorithm.get("use_kl_in_reward", False):
        raise ValueError("Reference trajectories do not support algorithm.use_kl_in_reward=true")
    # Reference rows overwrite rollout_log_probs with recomputed old log-probs, so sampled rows must have them.
    if not config.actor_rollout_ref.rollout.get("calculate_log_probs", False):
        raise ValueError("Reference trajectories require actor_rollout_ref.rollout.calculate_log_probs=true")
    cap = options.get("adv_cap")
    if cap is not None and cap < 0:
        raise ValueError("asr.reference_trajectory.adv_cap must be non-negative")
    if options.get("exclude_list") and (
        options.get("exclude_list_sha256") is None or options.get("exclude_list_rows") is None
    ):
        raise ValueError(
            "asr.reference_trajectory.exclude_list requires exclude_list_sha256 and exclude_list_rows to pin the list"
        )
    stop_ids = list(config.actor_rollout_ref.rollout.get("custom", {}).get("stop_token_ids", []) or [])
    if not stop_ids:
        raise ValueError("Reference trajectories require actor_rollout_ref.rollout.custom.stop_token_ids")
    actor = config.actor_rollout_ref.actor
    updates = actor.get("ppo_epochs", 1) * -(-config.data.train_batch_size // actor.ppo_mini_batch_size)
    if updates > 1:
        # Only the first update sees old log-probs equal to the current policy; later ones move the
        # reference rows' sequence ratio away from 1, and GSPO clipping then applies to them too.
        warnings.warn(
            f"Reference trajectories train with the policy loss and {updates} actor updates per step "
            "(ppo_epochs x mini-batches); reference-row ratios equal 1 only in the first update",
            stacklevel=2,
        )
