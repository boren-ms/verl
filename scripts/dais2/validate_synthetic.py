# Copyright 2026 Individual Contributor: Bo Ren
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compare official and meeting_eval md-eval policies using tiny synthetic audio timelines."""

import argparse
import json
from pathlib import Path

from scripts.dais2.score_rttm import score_files


def validate(destination):
    """Persist self-scores and four overlap/collar comparisons without a model."""
    import meeteval

    destination.mkdir(parents=True, exist_ok=True)
    text = {"alice": "hello world", "bob": "good morning"}
    reference = destination / "reference.jsonl"
    hypothesis = destination / "hypothesis.jsonl"
    reference.write_text(json.dumps({"id": "clip", "language": "en", "duration_s": 4, "text_by_speaker": text}) + "\n")
    hypothesis.write_text(json.dumps({"id": "clip", "status": "ok", "text_by_speaker": text}) + "\n")
    reference_rttm = destination / "reference.rttm"
    hypothesis_rttm = destination / "hypothesis.rttm"
    reference_rttm.write_text(
        "SPEAKER clip 1 0 2 <NA> <NA> alice <NA> <NA>\nSPEAKER clip 1 1 2 <NA> <NA> bob <NA> <NA>\n"
    )
    hypothesis_rttm.write_text(
        "SPEAKER clip 1 0 1.8 <NA> <NA> alice <NA> <NA>\nSPEAKER clip 1 1.2 1.8 <NA> <NA> bob <NA> <NA>\n"
    )
    uem = destination / "reference.uem"
    uem.write_text("clip 1 0 4\n")
    self_result = score_files(reference, reference_rttm, hypothesis, reference_rttm)
    perturbed = score_files(reference, reference_rttm, hypothesis, hypothesis_rttm)
    comparison = []
    for collar, metric in ((0, "der_forced"), (0.25, "der_forced_c25")):
        for regions in ("all", "nooverlap"):
            result = meeteval.der.md_eval_22(
                reference=str(reference_rttm),
                hypothesis=str(hypothesis_rttm),
                collar=collar,
                regions=regions,
                uem=str(uem),
            )["clip"]
            record = {
                "collar_s": collar,
                "regions": regions,
                "md_eval": {key: float(value) for key, value in result.__dict__.items()},
                "official": perturbed["overall"][metric],
            }
            if regions == "all":
                assert abs(float(result.error_rate) - perturbed["overall"][metric]["value"]) < 1e-8
            comparison.append(record)
    assert self_result["overall"]["der_forced"]["value"] == 0
    assert self_result["overall"]["cpwer"]["value"] == 0
    assert self_result["overall"]["sca"]["value"] == 1
    for name, result in (("self-score", self_result), ("perturbed-score", perturbed), ("comparison", comparison)):
        (destination / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    """Run the CPU-only synthetic scorer checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    validate(parser.parse_args().output)


if __name__ == "__main__":
    main()
