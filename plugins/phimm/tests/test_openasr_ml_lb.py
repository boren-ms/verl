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
"""Leaderboard-metric OpenASR-ML scoring next to the legacy metric."""

import os
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from recipe.phimm.agentic.scoring import aggregate_error_rates
from recipe.phimm.reward.asr_eval import openasr_eval
from recipe.phimm.reward.openasr_ml_lb import lb_language_code, measure_openasr_ml_lb, openasr_ml_lb_eval
from recipe.phimm.utils.open_asr_normalizer.upstream import multilingual

UPSTREAM = Path(multilingual.__file__).parent
CONFIG = Path(__file__).resolve().parents[1] / "src/recipe/phimm/config"
LB_COMMIT_HEADER = "# Vendored from huggingface/open_asr_leaderboard@7696cace21 (evaluation only).\n"

# (language, reference, hypothesis) samples covering each normalizer branch.
SAMPLES = [
    (
        "de",
        "Löwenrudel agieren ähnlich wie Wolfs- oder Hunderudel.",
        "Löwen rudel agieren ähnlich wie Wolfs oder Hunde Rudel",
    ),
    ("de", "Er kaufte 23 Äpfel für 10 000 Euro.", "er kaufte dreiundzwanzig äpfel für zehntausend euro"),
    ("fr", "L'homme a dit « bonjour » à 3 enfants…", "l homme a dit bonjour a trois enfants"),
    ("it", "Dolce color d'oriental zaffiro, che s'accoglieva.", "dolce colore d oriental zaffiro che s accoglieva"),
    ("es", "¿Habita en aguas poco profundas y rocosas? [risas]", "habita en aguas poco profundas y rocosas"),
    ("pt", "Ora vamos a enterrar o hontem, disse o director.", "ora vamos enterrar o ontem disse o diretor"),
    (
        "nl",
        "De Aboriginals zijn de oorspronkelijke bewoners van Australië.",
        "de aboriginals zijn de oorspronkelijke bewoners van australie",
    ),
    (
        "vi",
        "Văn hóa và bộ lạc cổ xưa, khoẻ 3,5% và 10.000 con.",
        "văn hoá và bộ lạc cổ xưa khỏe ba phẩy năm phần trăm và mười nghìn con",
    ),
    ("zh", "特朗普与土耳其总统[音乐]通话后发表了2007年的声明。", "特朗普与土耳其总统通话后发表了二零零七年的声明"),
    ("zh", "甚至  出现  交易  几乎  停滞  的  情况", "甚至出现交易几乎停止的情况"),
    (
        "hy",
        "Այն մեզ տվել է գնացքը, ավտոմեքենան և շատ այլ փոխադրման սարքեր։",
        "այն մեզ տվել է գնացքը ավտոմեքենան եվ շատ այլ փոխադրման սարքեր",
    ),
    (
        "ur",
        "ان کے دور میں خفیف تلوُّث ایزا مسئلہ نہیں تھا۔ 12.5 فیصد",
        "ان کے دور میں خفیف تلوث ایسا مسئلہ نہیں تھا ساڑھے بارہ فیصد",
    ),
]


def test_language_codes():
    assert lb_language_code("Armenian") == "hy"
    assert lb_language_code("Urdu") == "ur"
    assert lb_language_code("German") == "de"
    assert lb_language_code("Chinese") == "zh"


def test_leaderboard_metric_differs_from_legacy_where_documented():
    # Portuguese: no orthographic modernization on the leaderboard ("hontem" stays an error).
    ref, hyp = "o director chegou hontem", "o diretor chegou ontem"
    assert openasr_eval(hyp, ref, extra_info={"language": "Portuguese"})["n_err"] == 0
    assert measure_openasr_ml_lb(hyp, ref, "pt")["lb_n_err"] == 2
    # Compounds: kaldialign merge_compounds also forgives a split the pair rewrite misses.
    assert measure_openasr_ml_lb("hunde rudel", "hunderudel", "de")["lb_n_err"] == 0
    # Normalized-empty references contribute no reference words (legacy uses a minimum of one).
    assert measure_openasr_ml_lb("hallo", "[musik]", "de")["lb_n_ref"] == 0
    assert openasr_eval("hallo", "[musik]", extra_info={"language": "German"})["n_ref"] == 1
    # Raw-empty references are dropped like run_eval_ml.py.
    assert measure_openasr_ml_lb("hallo", " ", "de")["lb_n_err"] == 0


def test_eval_returns_legacy_and_leaderboard_fields():
    result = openasr_ml_lb_eval("Er kaufte drei Äpfel", "Er kaufte 3 Äpfel.", extra_info={"language": "German"})
    legacy = openasr_eval("Er kaufte drei Äpfel", "Er kaufte 3 Äpfel.", extra_info={"language": "German"})
    assert {k: result[k] for k in legacy} == legacy
    assert result["lb_n_err"] == 0 and result["lb_n_ref"] == 4
    zh = openasr_ml_lb_eval(
        "特朗普通话",
        "特朗普[音乐]通话",
        extra_info={"language": "Chinese", "source_revision": "2a6022fd57eea78ca23a54ec4325644fe248edd6"},
    )
    assert "cer" in zh  # legacy expansion scorer
    assert zh["lb_n_err"] == 0 and zh["lb_n_ref"] == 5
    hy = openasr_ml_lb_eval("այն մեզ", "Այն մեզ։", extra_info={"language": "Armenian"})
    assert hy["n_err"] == hy["lb_n_err"] == 0 and hy["n_ref"] == hy["lb_n_ref"] == 2


def test_lb_counts_pool_per_corpus():
    metrics = aggregate_error_rates(
        ["de_fleurs", "de_fleurs", "en"],
        {"n_err": [1, 0, 1], "n_ref": [4, 4, 2], "lb_n_err": [2, 0, None], "lb_n_ref": [4, 4, None]},
    )
    assert metrics["val-core/de_fleurs/p_err/mean@1"] == 1 / 8
    assert metrics["val-core/de_fleurs/lb_p_err/mean@1"] == 2 / 8
    assert "val-core/en/lb_p_err/mean@1" not in metrics


def test_reward_map_routes_ml_sources_to_leaderboard_scorer():
    base = OmegaConf.load(CONFIG / "v2611_dev/base.yaml")
    rewards = OmegaConf.load(CONFIG / "reward/asr.yaml").rewards
    assert rewards.val_openasr_ml_lb.name == "openasr_ml_lb_eval"
    for source in [f"{lang}_{ds}" for lang in "de fr it es nl".split() for ds in ("fleurs", "mcv")] + [
        "fr_mls",
        "it_mls",
        "es_mls",
        "pt_mls",
        "nl_mls",
        "pt_fleurs",
        "zh_fleurs",
        "zh_aishell1",
        "vi_fleurs",
        "vi_mcv",
        "hy_fleurs",
        "hy_mcv",
        "ur_fleurs",
    ]:
        assert base.reward_map[source] == "val_openasr_ml_lb", source
    data = OmegaConf.load(CONFIG / "data/val_data/openasr/openasr_ml_verb_langhint_zip.yaml")
    sources = {entry.post_process.add_field.fields.data_source: entry for entry in data}
    assert sources["hy_fleurs"].add_task_info.language == "Armenian"
    assert sources["ur_fleurs"].add_task_info.language == "Urdu"
    assert sources["vi_fleurs"].jsonl_paths.endswith("data_zip_fe1a3725.jsonl")


@pytest.fixture(scope="module")
def leaderboard():
    root = os.environ.get("OPEN_ASR_LEADERBOARD_DIR")
    if not root:
        pytest.skip("Set OPEN_ASR_LEADERBOARD_DIR to a huggingface/open_asr_leaderboard@7696cace21 checkout.")
    sys.path.insert(0, root)
    try:
        from normalizer import data_utils, eval_utils
    except ImportError as exc:  # its data_utils needs `datasets`
        pytest.skip(f"Leaderboard normalizer is not importable: {exc}")
    return Path(root), data_utils, eval_utils


@pytest.mark.parametrize(
    "name", ["normalizer.py", "chinese_normalizer.py", "armenian_normalizer.py", "urdu_normalizer.py"]
)
def test_vendored_files_are_verbatim(leaderboard, name):
    root, _, _ = leaderboard
    ours = (UPSTREAM / name).read_text()
    header = LB_COMMIT_HEADER if name != "normalizer.py" else ours.splitlines(keepends=True)[0]
    assert ours.startswith(header)
    assert ours[len(header) :] == (root / "normalizer" / name).read_text()


@pytest.mark.parametrize("lang,ref,hyp", SAMPLES)
def test_sentence_parity_with_leaderboard(leaderboard, lang, ref, hyp):
    _, data_utils, eval_utils = leaderboard
    for text in (ref, hyp):
        assert multilingual.ml_normalizer(text, lang=lang) == data_utils.ml_normalizer(text, lang=lang)
    assert multilingual.align_pair(ref, hyp, lang) == eval_utils._align_pair((ref, hyp, lang, True))
