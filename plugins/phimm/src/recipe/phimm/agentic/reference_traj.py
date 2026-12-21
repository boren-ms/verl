"""LUFFY-style reference trajectories for ReMax ASR groups.

One prompt can replace one on-policy sample with the dataset reference. The
reference response formats raw dataset labels according to the task
and language, independently of the greedy response. Its
advantage is ``R_train(reference | greedy) - baseline``, capped at 0.5 and
floored at zero. The actor trains that row with the same policy loss
(``actor.policy_loss.loss_mode``, e.g. GSPO) as the sampled rows. Its rollout
log-probabilities are replaced by the actor's recomputed old log-probabilities,
so the rollout importance weight is 1 and, with one update per step, the
sequence ratio is 1: the row's gradient is A / |y| * sum_t grad log pi(y_t).
"""

import os
import warnings

from recipe.phimm.data.prompts import STYLES, resolve_language

REFERENCE_FIELD = "luffy_reference"
PLAN_FIELD = "asr_reference_traj"


def reference_options(config):
    """Return the enabled reference-trajectory options, or None when disabled."""
    options = (config.get("asr", {}) or {}).get("reference_trajectory", None) or {}
    if not options.get("enable", False):
        return None
    return options


def format_reference(raw_text, row, config):
    """Format raw labels using the row language and the task requested in its prompt."""
    info = row.get("extra_info") or {}
    language = resolve_language(info.get("language") or row.get("language") or "English")
    target = "Mandarin" if language == "Chinese" else language
    prompt = "\n".join(message["content"] for message in row[config.data.prompt_key])
    style = next((tag for instruction, tag in STYLES.values() if instruction and instruction in prompt), None)
    header = f"<src={language}><tgt={target}>\n"
    return header + (f"<{style}>\n" if style else "") + raw_text


def reference_row_mask(flags, response_mask):
    """Rows that are real reference trajectories (padding copies a template row's flag)."""
    return flags.bool().reshape(-1) & (response_mask.sum(dim=-1) > 0)


def split_reward_infos(records):
    """Keep reference trajectories out of the sampled reward metrics."""
    from collections import defaultdict

    sampled, reference = defaultdict(list), defaultdict(list)
    for record in records:
        target = reference if record.get("luffy_reference") else sampled
        for key, value in record.items():
            target[key].append(value)
    return sampled, reference


def luffy_reward_metrics(reference):
    """Count injected trajectories once, even when they contain multiple segments."""
    advantages = reference.get("luffy_ref_adv", [])
    count = len(advantages)
    return {
        "luffy/ref_count": float(count),
        "luffy/ref_adv_mean": sum(advantages) / count if count else 0.0,
        "luffy/ref_truncated_frac": sum(reference.get("luffy_ref_truncated", [])) / count if count else 0.0,
    }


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
