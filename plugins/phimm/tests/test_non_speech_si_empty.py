# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
import pytest

from recipe.phimm.reward.asr_eval import non_speech_eval


def response(text, language="English"):
    return f"<src={language}><tgt={language}>\n{text}"


# (output, n_err without si_empty, n_err with si_empty); expectations from MoE SpeechInsights results.
CASES = [
    ("<nonspeech>", 0, 0),
    (response("."), 0, 0),
    (response("。"), 0, 0),
    (response(". . . . . ."), 1, 0),
    (response("～"), 1, 0),
    (response("।"), 1, 0),
    (response("Yeah."), 1, 0),
    (response("Mm-hmm."), 1, 0),
    (response("Uh."), 1, 0),
    (response("Huh?"), 1, 0),
    (response("Ah! Ah! Ah! Ah."), 1, 0),
    (response("Yeah, yeah, yeah, yeah."), 1, 0),
    (response("Ha!"), 1, 0),
    (response("Ha ha ha."), 1, 1),
    (response("* * * * * *"), 1, 1),
    (response(". * * *"), 1, 1),
    (response("Oh."), 1, 1),
    (response("Hah!"), 1, 1),
    (response("嗯。"), 1, 1),
    (response("Music."), 1, 1),
    (response("Yeah, music."), 1, 1),
]


@pytest.mark.parametrize(("output", "default_err", "si_err"), CASES)
def test_non_speech_si_empty(output, default_err, si_err):
    assert non_speech_eval(output, "", version=2609)["n_err"] == default_err
    assert non_speech_eval(output, "", version=2609, si_empty=False)["n_err"] == default_err
    result = non_speech_eval(output, "", version=2609, si_empty=True)
    assert result["n_err"] == si_err
    assert result["score"] == 1.0 - si_err
    assert result["n_ref"] == 1


def test_non_speech_si_empty_checks_all_segments():
    assert non_speech_eval(["<nonspeech>", response("Yeah.")], "", si_empty=True)["n_err"] == 0
    assert non_speech_eval(["<nonspeech>", response("Yeah.")], "")["n_err"] == 1
    assert non_speech_eval([response("Yeah."), response("Oh.")], "", si_empty=True)["n_err"] == 1
