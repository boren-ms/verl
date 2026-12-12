"""Offline ASR / diarization analysis toolkit (CPU only, no decoding).

Every module has a CLI: ``python -m recipe.phimm.analysis.<name> --help``.

* ``bootstrap``  paired, corpus-stratified bootstrap of WER differences (CI).
* ``dsi``        official D/S/I counts and per-error alignment events.
* ``cutbin``     errors binned by reference-word distance to segment cuts (E5).
* ``longform``   long-form rescoring: concat / seam dedup / overlap merge.
* ``diar.meeting_eval``     MeetEval DER / cpWER / tcpWER / WER for meetings.
* ``diar.der``              MeetEval md-eval DER from decoder details.
* ``diar.davidai_score``    DavidAI test set: RL scorer + MeetEval + official inputs.
* ``diar.error_breakdown``  10 ms frame miss / FA / confusion, windows, FA intervals.

See ``.github/skills/asr-analysis/SKILL.md`` for which module answers which question.
"""
