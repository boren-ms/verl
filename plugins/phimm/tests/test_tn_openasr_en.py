# Copyright 2026 Bo Ren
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
"""The training ``openasr_en`` normalizer must match the pinned English evaluation normalizer."""

import pytest

from recipe.phimm.reward import asr_eval
from recipe.phimm.reward.asr_metrics import normalize_text
from recipe.phimm.utils.tn import default_tn_name, text_norm

SAMPLES = [
    # fillers
    "Um, I think uhh we should, hmm, go.",
    "Ahem, erm, so the ugh thing is mmkay.",
    "Mhm, yeah, uh-huh.",
    "Tsk tsk, ah-ha.",
    # single-letter acronyms and compounds
    "The B B C reported it on C N N.",
    "We rolled out 5 G and wi-fi.",
    "I'm gonna e-mail the t-shirt guy.",
    # numbers
    "Revenue grew 12% to $3.5 billion in Q3.",
    "The meeting starts at 2:00 PM.",
    # "oh"
    "Call me at four oh one five five five.",
    "It was nineteen oh five.",
    "Oh, I see. Oh oh.",
    # speaker tags
    "<spk:1> Hello there. <spk:0> Hi.",
    "spk:1 hello there",
    # possessive vs. contraction
    "John's car is here, and it's red.",
    "  Café naïve résumé.  ",
]

# (input, legacy openasr_en, aligned openasr_en)
LEGACY_DIFFS = [
    ("Um, I think uhh we should, hmm, go.", "i think uhh we should go", "i think we should go"),
    ("The B B C reported it on C N N.", "the b b c reported it on c n n", "the bbc reported it on cnn"),
    ("Oh, I see. Oh oh.", "0 i see 00", "oh i see oh oh"),
    ("<spk:1> Hello there. <spk:0> Hi.", "spk one hello there spk 0 hi", "hello there hi"),
    ("The meeting starts at 2:00 PM.", "the meeting starts at 2 0 pm", "the meeting starts at 2 pm"),
]


@pytest.mark.parametrize("text", SAMPLES)
def test_openasr_en_matches_english_eval_normalizer(text):
    assert text_norm(text, "openasr_en") == asr_eval._english_eval_normalizer(text.strip())


def test_english_reward_default_uses_aligned_normalizer():
    assert default_tn_name("english") == "openasr_en"
    for text in SAMPLES:
        assert normalize_text(text, lang="english") == asr_eval._english_eval_normalizer(text.strip())


@pytest.mark.parametrize("text,legacy,aligned", LEGACY_DIFFS)
def test_openasr_en_legacy_keeps_previous_behavior(text, legacy, aligned):
    assert text_norm(text, "openasr_en_legacy") == legacy
    assert text_norm(text, "openasr_en") == aligned
