"""Evaluation-only English scoring pinned to open_asr_leaderboard@50e55c29b5."""

from functools import cache

from .upstream.normalizer import EnglishTextNormalizer


@cache
def _normalizer():
    return EnglishTextNormalizer()


def normalize_openlong_for_wer(hyp, ref):
    """Normalize both sides without the legacy pairwise compound rewrite."""
    normalizer = _normalizer()
    return normalizer(hyp), normalizer(ref)


def measure_openlong_wer(hyp, ref):
    """Return upstream English compound-aware counts without changing reward WER."""
    from kaldialign import edit_distance

    hyp_norm, ref_norm = normalize_openlong_for_wer(hyp, ref)
    result = edit_distance(ref_norm.split(), hyp_norm.split(), merge_compounds=True)
    n_ref = len(ref_norm.split())
    return {"wer": result["total"] / n_ref if n_ref else 0.0, "n_err": result["total"], "n_ref": n_ref}
