from recipe.phimm.reward.asr_eval import measure_openasr_en_wer
from recipe.phimm.reward.asr_response import get_hyp_text


def score(solution_str, ground_truth, **kwargs):
    extra = kwargs.get("extra_info") or {}
    hypothesis = get_hyp_text(solution_str, version=2609)
    result = measure_openasr_en_wer(hypothesis, ground_truth)
    return {
        "score": 1 - result["wer"],
        "wer": result["wer"],
        "n_err": result["n_err"],
        "n_ref": result["n_ref"],
        "segment_id": extra["id"],
        "session_id": extra["session_id"],
        "source": extra["source"],
        "hypothesis": hypothesis,
    }
