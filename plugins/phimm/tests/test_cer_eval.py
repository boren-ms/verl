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
"""cer_eval (cer_ja): basic normalization, whitespace dropped, character edit distance."""

from recipe.phimm.reward.asr_eval import cer_eval

HEADER = "<src=Japanese><tgt=Japanese>\n<READABLE>"


def test_correct_reply_ignores_punctuation():
    result = cer_eval(HEADER + "いいえ", "いいえ。")
    assert (result["cer"], result["n_err"], result["n_ref"], result["hyp_empty"]) == (0.0, 0, 3, False)


def test_empty_output_is_full_error():
    result = cer_eval(HEADER, "いいえ。")
    assert (result["cer"], result["score"], result["n_del"], result["hyp_empty"]) == (1.0, 0.0, 3, True)


def test_ie_for_iie_is_one_deletion():
    result = cer_eval(HEADER + "いえ。", "いいえ。")
    assert (result["n_err"], result["n_del"], result["n_ins"], result["n_sub"]) == (1, 1, 0, 0)
    assert abs(result["cer"] - 1 / 3) < 1e-9


def test_normalization_boundaries():
    # Whitespace and full-width/half-width punctuation are dropped; dakuten and the long-vowel mark are kept.
    assert cer_eval(HEADER + "い い え ！", "いいえ。")["n_err"] == 0
    assert cer_eval(HEADER + "そうてすね", "そうですね。")["n_sub"] == 1
    result = cer_eval(HEADER + "はい", "はーい。")
    assert (result["n_ref"], result["n_del"]) == (3, 1)
