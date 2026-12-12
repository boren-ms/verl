"""Score full-recording VibeVoice transcriptions with MeetEval: DER, cpWER, tcpWER and WER.

Inputs are the decoder's ``details.jsonl``, a SegLST reference (one segment per
reference utterance with its speaker, times and raw words), and an RTTM/UEM pair
for DER. Every reference session is scored. Saved raw responses are re-parsed;
truncated outputs keep every emitted interval, unparsable outputs become empty
hypotheses (counted as full deletions/misses), and speech emitted without a
speaker label is kept as text under one explicit ``<unassigned>`` stream for the
WER metrics and is an abstention for DER. Nothing is invented or dropped.

Text normalization follows the Qwen2-Audio ASR evaluation (``eval_audio`` at a
pinned commit, loaded from ``--qwen-eval-dir``): Whisper English normalizer for
English, SpeechIO ``cn_tn`` TextNorm for Chinese, Whisper basic normalizer for
all other text, then sacreBLEU ``none`` tokenization with lowercasing and
punctuation removal. Character-level languages split into characters after
normalization, as Qwen2-Audio does for Chinese.

Source: ``exp/base-model-compare`` ``plugins/vibevoice_asr/src/vibevoice_asr/meeting_eval.py``
(19.2 KB version, blob ``7ff5e644c``, commit ``90ce35271``; the 17.3 KB
``boren/vibevoice-paper-repro`` version lacks ``--no-speaker-limit``). Changes:
imports the vendored ``analysis.diar.transcription``; missing MeetEval or Qwen
eval modules raise ``MissingDependencyError`` with an install hint; a MeetEval
version other than the protocol's 0.4.3 is reported on stderr and in scores.json.

Example::

    python -m recipe.phimm.analysis.diar.meeting_eval --details details.jsonl \
        --reference-seglst prepared/ami-ihm/reference.seglst.json --reference-rttm prepared/ami-ihm/reference.rttm \
        --uem prepared/ami-ihm/reference.uem --language en --lenient-parse \
        --qwen-eval-dir qwen2_audio_eval --output-dir scores/ami-ihm
"""

import argparse
import dataclasses
import hashlib
import importlib
import json
import math
import re
import string
import sys
from importlib.metadata import version
from pathlib import Path

from recipe.phimm.analysis._io import MissingDependencyError, require
from recipe.phimm.analysis.diar.transcription import NON_SPEECH_TAGS, close_truncated_json, parse_transcription

UNASSIGNED_SPEAKER = "<unassigned>"
DER_SPEECH_EXCLUDED = NON_SPEECH_TAGS - {"[unintelligible speech]"}
DEFAULT_CHAR_LEVEL = ("zh", "ja", "th")
TCP_COLLARS = (5.0, 2.0)
DER_SETTINGS = ((0.0, "all"), (0.25, "all"), (0.0, "nooverlap"), (0.25, "nooverlap"))
PROTOCOL_MEETEVAL = "0.4.3"


class QwenNormalizer:
    """Qwen2-Audio ``compute_wer`` text path, applied per segment."""

    def __init__(self, qwen_eval_dir, language, char_level, zh_normalizer="cn_tn"):
        qwen_eval_dir = str(Path(qwen_eval_dir).resolve())
        if qwen_eval_dir not in sys.path:
            sys.path.insert(0, qwen_eval_dir)
        try:
            english = importlib.import_module("whisper_normalizer.english")
            basic = importlib.import_module("whisper_normalizer.basic")
            cn_tn = importlib.import_module("cn_tn")
            tokenizer = importlib.import_module("evaluate_tokenizer")
        except ImportError as error:
            raise MissingDependencyError(
                f"--qwen-eval-dir {qwen_eval_dir} must hold Qwen2-Audio eval_audio's whisper_normalizer/, cn_tn.py "
                "and evaluate_tokenizer.py (pinned copy used by the protocol scores), and their dependencies "
                f"must be installed (sacrebleu==1.5.1): {error}"
            ) from error
        self.language = language
        self.char_level = char_level
        self.english = english.EnglishTextNormalizer() if language == "en" else None
        self.basic = basic.BasicTextNormalizer()
        self.chinese = (
            cn_tn.TextNorm(
                to_banjiao=False,
                to_upper=False,
                to_lower=False,
                remove_fillers=False,
                remove_erhua=False,
                check_chars=False,
                remove_space=False,
                cc_mode="",
            )
            if language == "zh" and zh_normalizer == "cn_tn"
            else None
        )
        self.tokenizer = tokenizer.EvaluationTokenizer(
            tokenizer_type="none", lowercase=True, punctuation_removal=True, character_tokenization=False
        )

    def __call__(self, text):
        # Same branch structure as Qwen2-Audio: English text also passes the
        # basic normalizer because its Chinese check is an if/else.
        if self.english is not None:
            text = self.english(text)
        text = self.chinese(text) if self.chinese is not None else self.basic(text)
        items = self.tokenizer.tokenize(text).split()
        if self.char_level:
            items = list("".join(items))
        return items


SEGMENT_RE = re.compile(
    r'\{"Start":\s*(-?[\d.]+)\s*,\s*"End":\s*(-?[\d.]+)\s*,'
    r'(?:\s*"Speaker":\s*("?)(\w+)\3\s*,)?\s*"Content":\s*"((?:[^"\\]|\\.)*)"\s*\}'
)


def lenient_segments(raw):
    """Recover every well-formed segment object from malformed JSON output.

    Used only after strict parsing (including truncation recovery) failed.
    Each object must be individually complete; corrupted objects are skipped
    and their count is reported, nothing is synthesized.
    """
    segments, skipped = [], 0
    for match in SEGMENT_RE.finditer(raw):
        start, end, _, speaker, content = match.groups()
        try:
            start, end, text = float(start), float(end), json.loads(f'"{content}"')
        except ValueError:
            skipped += 1
            continue
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
            skipped += 1
            continue
        segments.append({"start_s": start, "end_s": end, "speaker": speaker, "text": text})
    return segments, skipped


LENIENT = False


def parse_row(row, *, allow_truncated=True):
    """Return ``(segments, failure)``; never raise for a single bad generation."""
    segments, failure = _strict_parse_row(row, allow_truncated=allow_truncated)
    if failure and failure != "dropped incomplete trailing object" and LENIENT and row.get("raw_response"):
        recovered, skipped = lenient_segments(row["raw_response"])
        if recovered:
            return recovered, f"lenient: {len(recovered)} segments recovered, {skipped} skipped after {failure[:80]}"
    return segments, failure


def _strict_parse_row(row, *, allow_truncated=True):
    raw = row.get("raw_response")
    if raw is None:
        return [], "missing raw_response"

    def parse(text):
        return parse_transcription(text, allow_invalid_event_times=True, allow_unassigned_speech=True)

    try:
        if row.get("truncated") and allow_truncated:
            try:
                return parse(close_truncated_json(raw)), None
            except (ValueError, json.JSONDecodeError):
                # The cut can fall inside the final object (e.g. in its End
                # value, before any Content). Drop only that incomplete
                # trailing object; every earlier emitted segment is kept.
                body = raw.rstrip()
                cut = body.rfind("},")
                if cut < 0:
                    raise
                return parse(close_truncated_json(body[: cut + 1])), "dropped incomplete trailing object"
        return parse(raw), None
    except (ValueError, json.JSONDecodeError) as error:
        return [], f"{type(error).__name__}: {error}"


def is_spoken(segment):
    return segment["text"].strip().lower() not in NON_SPEECH_TAGS


def hypothesis_seglst(details, normalize):
    """SegLST hypothesis segments with normalized words, plus per-session audit."""
    segments, audit = [], {}
    for row in details:
        parsed, failure = parse_row(row)
        unassigned = 0
        for segment in parsed:
            if not is_spoken(segment):
                continue
            words = normalize(segment["text"])
            if not words:
                continue
            speaker = segment["speaker"]
            if speaker is None or not str(speaker).strip():
                speaker = UNASSIGNED_SPEAKER
                unassigned += 1
            segments.append(
                {
                    "session_id": row["id"],
                    "speaker": str(speaker),
                    "start_time": float(segment["start_s"]),
                    "end_time": float(segment["end_s"]),
                    "words": " ".join(words),
                }
            )
        recovered = failure is not None and (
            failure == "dropped incomplete trailing object" or failure.startswith("lenient:")
        )
        audit[row["id"]] = {
            "truncated": bool(row.get("truncated")),
            "parse_failure": None if recovered else failure,
            "parse_recovery": failure if recovered else None,
            "unassigned_speech_segments": unassigned,
        }
    return segments, audit


def hypothesis_rttm_lines(details):
    """DER hypothesis: spoken and unintelligible intervals with model-emitted speakers only."""
    lines = []
    for row in details:
        parsed, _ = parse_row(row)
        for segment in parsed:
            if segment["text"].strip().lower() in DER_SPEECH_EXCLUDED or segment["speaker"] is None:
                continue
            speaker = str(segment["speaker"]).strip()
            start, end = segment["start_s"], segment["end_s"]
            if not speaker or any(c.isspace() for c in speaker):
                raise ValueError(f"Invalid speaker label {speaker!r} in {row['id']}")
            if math.isfinite(start) and math.isfinite(end) and 0 <= start < end:
                lines.append(f"SPEAKER {row['id']} 1 {start:.6f} {end - start:.6f} <NA> <NA> {speaker} <NA> <NA>\n")
    return lines


def normalize_reference(reference, normalize):
    out = []
    for segment in reference:
        words = normalize(segment["words"])
        if words:
            out.append({**segment, "speaker": str(segment["speaker"]), "words": " ".join(words)})
    return out


def _error_rate_dict(error_rate):
    data = {}
    for key, value in dataclasses.asdict(error_rate).items():
        if isinstance(value, int | float) or value is None:
            data[key] = value
    data["error_rate"] = error_rate.error_rate
    return data


def _aggregate(per_session):
    from meeteval.wer import combine_error_rates

    return combine_error_rates(*per_session.values())


def concatenated_wer(reference, hypothesis, sessions):
    """Speaker- and time-agnostic WER: start-time ordered words, one stream per session."""
    from meeteval.io import SegLST
    from meeteval.wer import siso_word_error_rate

    def stream(segments, session):
        rows = sorted(
            (s for s in segments if s["session_id"] == session), key=lambda s: (s["start_time"], s["end_time"])
        )
        words = " ".join(s["words"] for s in rows)
        return SegLST([{"session_id": session, "speaker": "all", "words": words}])

    return {
        session: siso_word_error_rate(stream(reference, session), stream(hypothesis, session)) for session in sessions
    }


def score_wer(reference, hypothesis, sessions):
    from meeteval.io import SegLST
    from meeteval.wer import cpwer, greedy_orcwer, tcpwer

    ref, hyp = SegLST(reference), SegLST(hypothesis)
    # MeetEval drops sessions missing from one side; give empty hypotheses an
    # explicit placeholder-free path by scoring per session.
    # "wer": one start-time ordered stream per side. "orcwer_greedy": speaker
    # labels ignored but reference utterances may go to any hypothesis stream
    # (MeetEval greedy ORC; exact ORC is infeasible for full meetings).
    results = {"wer": concatenated_wer(reference, hypothesis, sessions), "orcwer_greedy": {}, "cpwer": {}}
    for collar in TCP_COLLARS:
        results[f"tcpwer_collar{collar:g}"] = {}
    for session in sessions:
        r = ref.filter(lambda s, session=session: s["session_id"] == session)
        h = hyp.filter(lambda s, session=session: s["session_id"] == session)
        if len(h) == 0:
            h = SegLST(
                [
                    {
                        "session_id": session,
                        "speaker": UNASSIGNED_SPEAKER,
                        "start_time": 0.0,
                        "end_time": 0.0,
                        "words": "",
                    }
                ]
            )
        results["cpwer"][session] = cpwer(r, h)[session]
        results["orcwer_greedy"][session] = greedy_orcwer(r, h)[session]
        for collar in TCP_COLLARS:
            results[f"tcpwer_collar{collar:g}"][session] = tcpwer(r, h, collar=collar)[session]
    return results


def score_der(reference_rttm, hypothesis_rttm, uem, sessions):
    import meeteval.der
    from meeteval.der.md_eval import DiaErrorRate

    out = {}
    for collar, regions in DER_SETTINGS:
        scores = meeteval.der.md_eval_22(reference_rttm, hypothesis_rttm, collar=collar, regions=regions, uem=uem)
        missing = set(sessions) - set(scores)
        if missing:
            # MeetEval intersects RTTM IDs, so a session without any
            # hypothesis speech would vanish. Score it as all-miss: the
            # scored speaker time comes from reference-vs-reference md-eval
            # under the same collar/regions/UEM.
            oracle = meeteval.der.md_eval_22(reference_rttm, reference_rttm, collar=collar, regions=regions, uem=uem)
            for session in missing:
                t = oracle[session].scored_speaker_time
                scores[session] = DiaErrorRate(
                    error_rate=None,
                    scored_speaker_time=t,
                    missed_speaker_time=t,
                    falarm_speaker_time=0,
                    speaker_error_time=0,
                )
        if set(scores) != set(sessions):
            raise ValueError(f"MeetEval DER covered {sorted(scores)} instead of {sorted(sessions)}")
        total = sum(scores.values())
        out[f"collar{collar:g}_{regions}"] = {
            "collar_s": collar,
            "regions": regions,
            "aggregate": {k: float(v) for k, v in dataclasses.asdict(total).items()},
            "per_session": {
                k: {kk: float(vv) for kk, vv in dataclasses.asdict(v).items()} for k, v in sorted(scores.items())
            },
        }
    return out


def lift_meeteval_speaker_guards():
    """Remove MeetEval's speaker-count safety guards (cp/tcp > 20, ORC > 10 streams).

    The guards only stop the run; they do not change any computation. They are
    hit by windowed systems whose per-window speakers are not linked (e.g. 100+
    labels per session). cpWER/tcpWER use a Hungarian assignment and greedy
    ORC is linear in the number of streams, so both stay tractable. The
    guarded functions are re-defined from their own source with the guard
    thresholds raised; nothing else in the source is changed.
    """
    import inspect
    import re as _re

    from meeteval.wer.wer import cp, orc

    for module, name in ((cp, "_minimum_permutation_word_error_rate"), (orc, "_orc_error_rate")):
        if getattr(module, "_speaker_guards_lifted", False):
            continue
        source = inspect.getsource(getattr(module, name))
        patched, n = _re.subn(r"\) > (10|20):", ") > 10**9:", source)
        if n != 1:
            raise RuntimeError(f"unexpected MeetEval source for {name}: {n} guards")
        exec(compile(patched, inspect.getsourcefile(module), "exec"), module.__dict__)
        module._speaker_guards_lifted = True
    # Unmatched speakers are renamed with fallback keys (52 letters by default);
    # only the names change, so provide enough unique names for 100+ labels.
    style, keys, missing = cp.apply_cp_assignment.__defaults__
    if keys == string.ascii_letters:
        cp.apply_cp_assignment.__defaults__ = (style, keys + "".join(chr(0x4E00 + i) for i in range(20000)), missing)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--details", type=Path, required=True)
    parser.add_argument("--reference-seglst", type=Path, required=True)
    parser.add_argument("--reference-rttm", type=Path, required=True)
    parser.add_argument("--uem", type=Path, required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--char-level", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--qwen-eval-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--skip-der", action="store_true")
    parser.add_argument(
        "--zh-normalizer",
        choices=("cn_tn", "basic"),
        default="cn_tn",
        help="Chinese text path: Qwen2-Audio cn_tn TextNorm (default) or Whisper basic normalizer only",
    )
    parser.add_argument(
        "--lenient-parse",
        action="store_true",
        help="After strict parsing fails, recover individually well-formed segment objects",
    )
    parser.add_argument(
        "--no-speaker-limit",
        action="store_true",
        help="Lift MeetEval's speaker-count safety guards (needed for unlinked windowed outputs)",
    )
    args = parser.parse_args(argv)
    require("meeteval", f"uv pip install meeteval=={PROTOCOL_MEETEVAL}")
    if version("meeteval") != PROTOCOL_MEETEVAL:
        print(f"WARNING: meeteval {version('meeteval')} != protocol {PROTOCOL_MEETEVAL}", file=sys.stderr)
    if args.no_speaker_limit:
        lift_meeteval_speaker_guards()
    global LENIENT
    LENIENT = args.lenient_parse
    char_level = args.language in DEFAULT_CHAR_LEVEL if args.char_level is None else args.char_level
    normalize = QwenNormalizer(args.qwen_eval_dir, args.language, char_level, args.zh_normalizer)

    details = [json.loads(line) for line in args.details.read_text().splitlines() if line.strip()]
    reference = json.loads(args.reference_seglst.read_text())
    sessions = sorted({s["session_id"] for s in reference})
    ids = [row["id"] for row in details]
    if len(ids) != len(set(ids)) or set(ids) != set(sessions):
        raise ValueError(
            f"Predictions must cover every reference session exactly once: {sorted(set(sessions) ^ set(ids))}"
        )

    ref_norm = normalize_reference(reference, normalize)
    hyp_norm, audit = hypothesis_seglst(details, normalize)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "reference.normalized.seglst.json").write_text(json.dumps(ref_norm, ensure_ascii=False))
    (args.output_dir / "hypothesis.normalized.seglst.json").write_text(json.dumps(hyp_norm, ensure_ascii=False))
    wer = score_wer(ref_norm, hyp_norm, sessions)
    result = {
        "sessions": sessions,
        "lenient_parse": args.lenient_parse,
        "no_speaker_limit": args.no_speaker_limit,
        "zh_normalizer": args.zh_normalizer,
        "language": args.language,
        "char_level": char_level,
        "meeteval_version": version("meeteval"),
        "normalizer": "Qwen2-Audio eval_audio compute_wer text path + punctuation removal",
        "wer_definition": "siso WER over start-time ordered words per session (speaker/time ignored)",
        "tcpwer_pseudo_word_timing": {"hypothesis": "character_based_points", "reference": "character_based"},
        "audit": audit,
        "inputs": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in {
                "details": args.details,
                "reference_seglst": args.reference_seglst,
                "reference_rttm": args.reference_rttm,
                "uem": args.uem,
            }.items()
        },
        "qwen_eval_sha256": {
            str(p.relative_to(args.qwen_eval_dir)): sha256(p)
            for p in sorted(args.qwen_eval_dir.rglob("*"))
            if p.is_file() and p.suffix in (".py", ".json")
        },
        "metrics": {},
    }
    for name, per_session in wer.items():
        result["metrics"][name] = {
            "aggregate": _error_rate_dict(_aggregate(per_session)),
            "per_session": {k: _error_rate_dict(v) for k, v in sorted(per_session.items())},
        }
    if not args.skip_der:
        hyp_rttm = args.output_dir / "hypothesis.rttm"
        hyp_rttm.write_text("".join(hypothesis_rttm_lines(details)))
        result["der"] = score_der(args.reference_rttm, hyp_rttm, args.uem, sessions)
    (args.output_dir / "scores.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    summary = {k: round(100 * v["aggregate"]["error_rate"], 2) for k, v in result["metrics"].items()}
    if "der" in result:
        summary.update({f"der_{k}": round(100 * v["aggregate"]["error_rate"], 2) for k, v in result["der"].items()})
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
