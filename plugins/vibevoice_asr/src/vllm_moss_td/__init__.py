"""Opt-in vLLM registration of MOSS-Transcribe-Diarize (not in vLLM 0.24.0)."""

ARCH = "MossTranscribeDiarizeForConditionalGeneration"


def register():
    from vllm.model_executor.models import ModelRegistry

    if ARCH not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(ARCH, "vllm_moss_td.model:MossTranscribeDiarizeForConditionalGeneration")
