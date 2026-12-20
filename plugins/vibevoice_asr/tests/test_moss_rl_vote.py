"""Single-window field-vote reward (rl_vote), single-window export and the window_vote recipe.

PYTHONPATH=plugins/phimm/src:plugins/vibevoice_asr/src \
  python -m pytest -q plugins/vibevoice_asr/tests/test_moss_rl_vote.py
"""

import math
import random
from pathlib import Path

import pytest
from vibevoice_asr.moss.format import Segment
from vibevoice_asr.moss.rl_data import session_rows, validate_row
from vibevoice_asr.moss.rl_score import RewardConfig, der_counts, reference_items, score_span
from vibevoice_asr.moss.rl_vote import (
    DEFAULT_FIELDS,
    field_configs,
    reward_config,
    vote_reward,
    window_accuracies,
)

MIXED = ["hello", "world", "meeting", "好的", "我们", "开会", "OK", "yes", "那个", "data"]


def random_case(rng, speakers=3, n=12, span=90.0):
    """Reference rows (0.01 s grid) with overlaps, plus a noisy hypothesis with other labels."""
    segments, hyp = [], []
    for _ in range(n):
        a = round(rng.uniform(-3.0, span + 1.0), 2)
        b = round(a + rng.uniform(0.3, 8.0), 2)
        spk = f"S{rng.randrange(speakers) + 1:02d}"
        text = " ".join(rng.choice(MIXED) for _ in range(rng.randint(1, 4)))
        segments.append({"start": a, "end": b, "speaker": spk, "text": text})
        if rng.random() < 0.8:
            ha, hb = round(a + rng.uniform(-0.5, 0.5), 2), round(b + rng.uniform(-0.5, 0.5), 2)
            if hb > ha:
                label = f"S{(int(spk[1:]) + rng.randrange(2)) % 4 + 1:02d}"
                hyp.append(Segment(ha, hb, label, text if rng.random() < 0.6 else rng.choice(MIXED)))
    if rng.random() < 0.5:
        hyp.append(Segment(10.0, 12.0, "S09", "spurious words"))
    row = {"segments": segments, "source": rng.choice(["ami_train", "alimeeting_train", "aishell4_train"])}
    return row, hyp


@pytest.mark.parametrize("seed", range(20))
def test_fields_match_rl_score_der_and_cp(seed):
    """word == score_span cpWER (English), char == cpCER (Chinese), DER parts == der_counts."""
    rng = random.Random(seed)
    row, hyp = random_case(rng)
    config = reward_config(None)
    assert (config.der_collar, config.der_include_overlap) == (0.0, True)
    accs = window_accuracies(row, 0.0, 90.0, hyp, valid=True, config=config)
    turns, words = reference_items(row["segments"], source=row["source"], config=config)
    english = score_span(turns, words, hyp, 0.0, 90.0, config=config, language="English")
    chinese = score_span(turns, words, hyp, 0.0, 90.0, config=config, language="Chinese")
    assert accs["word"] == pytest.approx(min(max(1 - english["cpwer"], 0), 1), abs=1e-12)
    assert accs["char"] == pytest.approx(min(max(1 - chinese["cpwer"], 0), 1), abs=1e-12)
    assert (accs["word_err"], accs["word_len"]) == (english["cp_err"], english["cp_len"])
    assert (accs["char_err"], accs["char_len"]) == (chinese["cp_err"], chinese["cp_len"])
    assert accs["ref_s"] == english["ref_s"] > 0
    for name in ("miss", "fa", "conf"):
        assert accs[f"{name}_s"] == english[f"{name}_s"]
        assert accs[name] == pytest.approx(min(max(1 - english[f"{name}_s"] / english["ref_s"], 0), 1), abs=1e-12)
    total = accs["miss_s"] + accs["fa_s"] + accs["conf_s"]
    assert total / accs["ref_s"] == pytest.approx(english["der"], abs=1e-12)


def test_collar_zero_counts_overlap_and_boundaries():
    """Reference A[0,10], B[4,6]; output A only: overlap miss 2 s / 12 s; a 0.25 s collar would hide less."""
    row = {
        "segments": [
            {"start": 0.0, "end": 10.0, "speaker": "S01", "text": "a"},
            {"start": 4.0, "end": 6.0, "speaker": "S02", "text": "b"},
        ],
        "source": "alimeeting_train",
    }
    hyp = [Segment(0.0, 10.0, "S05", "a")]
    accs = window_accuracies(row, 0.0, 20.0, hyp, valid=True, config=reward_config(None))
    assert accs["ref_s"] == pytest.approx(12.0)
    assert accs["miss"] == pytest.approx(1 - 2.0 / 12.0)
    assert accs["fa"] == accs["conf"] == 1.0
    old = der_counts([(0.0, 10.0, "S01"), (4.0, 6.0, "S02")], [(0.0, 10.0, "X")], 0.0, 20.0)
    assert old["miss"] == 0.0  # legacy c0.25/nooverlap does not see the overlap at all
    # Boundary error of 0.2 s is counted with collar 0.
    shifted = window_accuracies(
        row, 0.0, 20.0, [Segment(0.2, 10.0, "S05", "a")], valid=True, config=reward_config(None)
    )
    assert shifted["miss"] == pytest.approx(1 - 2.2 / 12.0)


def test_v2_merge_gap_by_source():
    """AMI merges same-speaker gaps <= 1 s; Chinese sources do not (0 gap)."""
    segments = [
        {"start": 0.0, "end": 1.0, "speaker": "S01", "text": "one"},
        {"start": 1.5, "end": 2.5, "speaker": "S01", "text": "two"},
    ]
    hyp = [Segment(0.0, 1.0, "S01", "one"), Segment(1.5, 2.5, "S01", "two")]
    ami = window_accuracies(
        {"segments": segments, "source": "ami_train"}, 0, 10, hyp, valid=True, config=reward_config(None)
    )
    zh = window_accuracies(
        {"segments": segments, "source": "aishell4_train"}, 0, 10, hyp, valid=True, config=reward_config(None)
    )
    assert ami["ref_s"] == pytest.approx(2.5) and ami["miss"] == pytest.approx(1 - 0.5 / 2.5)
    assert zh["ref_s"] == pytest.approx(2.0) and zh["miss"] == 1.0


def test_matches_md_eval_collar0_overlap():
    meeteval = pytest.importorskip("meeteval")
    from meeteval.io.rttm import RTTM
    from meeteval.io.uem import UEM

    rng = random.Random(7)
    row, hyp = random_case(rng, n=15)
    config = reward_config(None)
    turns, _ = reference_items(row["segments"], source=row["source"], config=config)
    accs = window_accuracies(row, 0.0, 90.0, hyp, valid=True, config=config)

    def rttm(items):
        lines = [f"SPEAKER w 1 {a:.2f} {b - a:.2f} <NA> <NA> {s} <NA> <NA>" for a, b, s in items if b > a]
        return RTTM.parse("\n".join(lines))

    try:
        result = meeteval.der.md_eval_22(
            rttm(turns),
            rttm([(s.start, s.end, s.speaker) for s in hyp]),
            collar=0,
            regions="all",
            uem=UEM.parse("w 1 0.00 90.00"),
        )["w"]
    except Exception as error:  # md-eval-22.pl is downloaded on first use
        pytest.skip(f"md-eval unavailable: {error}")
    assert accs["ref_s"] == pytest.approx(float(result.scored_speaker_time), abs=0.02)
    assert accs["miss_s"] == pytest.approx(float(result.missed_speaker_time), abs=0.02)
    assert accs["fa_s"] == pytest.approx(float(result.falarm_speaker_time), abs=0.02)
    assert accs["conf_s"] == pytest.approx(float(result.speaker_error_time), abs=0.02)


def test_accuracies_clip_and_invalid_window():
    row = {"segments": [{"start": 0.0, "end": 1.0, "speaker": "S01", "text": "hi"}], "source": "ami_train"}
    noisy = [Segment(0.0, 50.0, "S01", "a b c d e f"), Segment(0.0, 50.0, "S02", "g h i")]
    accs = window_accuracies(row, 0, 90, noisy, valid=True, config=reward_config(None))
    assert accs["fa"] == 0.0 and accs["word"] == 0.0 and accs["char"] == 0.0  # error rates > 1 clip to 0
    bad = window_accuracies(row, 0, 90, [Segment(0.0, 1.0, "S01", "hi")], valid=False, config=reward_config(None))
    assert all(bad[name] == 0.0 for name in DEFAULT_FIELDS)


def test_empty_reference_window_excludes_der_fields():
    row = {"segments": [{"start": 95.0, "end": 96.0, "speaker": "S01", "text": "later"}], "source": "ami_train"}
    silent = window_accuracies(row, 0, 90, [], valid=True, config=reward_config(None))
    chatty = window_accuracies(row, 0, 90, [Segment(1, 2, "S01", "ghost")], valid=True, config=reward_config(None))
    assert all(math.isnan(silent[name]) and math.isnan(chatty[name]) for name in ("miss", "fa", "conf"))
    assert silent["word"] == 1.0 and chatty["word"] == 0.0
    fields = field_configs(None)
    out = vote_reward(chatty, silent, fields=fields)
    assert out["n_fields"] == 3 and math.isnan(out["d_miss"]) and math.isnan(out["v_fa"])
    assert out["score"] == pytest.approx((-1.0 - 1.0 + 0.05) / 3)


def test_vote_matches_asr_vote_semantics():
    fields = field_configs(None)
    sample = {"word": 0.8, "char": 0.9, "miss": 0.7, "fa": 1.0, "conf": 0.5, "fmt": 1.0}
    greedy = {"word": 0.7, "char": 0.95, "miss": 0.7, "fa": 0.9, "conf": 0.6, "fmt": 1.0}
    out = vote_reward(sample, greedy, fields=fields)
    expected = (0.1 - 0.05 + 0.0 + 0.1 - 0.1 + 0.05 * 1.0) / 6
    assert out["score"] == pytest.approx(expected)
    assert out["d_word"] == pytest.approx(0.1) and out["v_fmt"] == 1.0 and out["d_fmt"] == 0.0
    assert out["g_conf"] == 0.6 and out["acc_conf"] == 0.5
    # Greedy itself: no baseline -> zero score, accuracies only (no double ReMax subtraction).
    assert vote_reward(greedy, None, fields=fields) == {"score": 0.0, **{f"acc_{k}": v for k, v in greedy.items()}}
    # Configurable fields, beta, clip and reduce.
    custom = field_configs({"word": {"vote": "delta", "beta": 2.0, "clip": [-0.05, 0.05]}, "fmt": None})
    out = vote_reward(sample, greedy, fields=custom, reduce="sum")
    assert set(custom) == {"word"} and out["score"] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        field_configs({"wer": {}})


@pytest.mark.parametrize(
    ("duration", "expected"),
    [
        (1500.0, [(0.0, 600.0), (600.0, 600.0), (1200.0, 300.0)]),  # tail exactly 300 s stays
        (1450.0, [(0.0, 600.0), (600.0, 850.0)]),  # 250 s tail joins the previous window
        (1799.0, [(0.0, 600.0), (600.0, 600.0), (1200.0, 599.0)]),
        (250.0, [(0.0, 250.0)]),  # short session: one window
        (899.0, [(0.0, 899.0)]),
    ],
)
def test_window_plan_merges_short_tail(duration, expected):
    from vibevoice_asr.moss.format import window_plan

    assert window_plan(duration, 600.0, 300.0) == expected
    assert window_plan(duration, 90.0) == window_plan(duration, 90.0, 0.0)  # default unchanged


def test_silence_cuts_nearest_silence_fallback_and_tail():
    from vibevoice_asr.moss.rl_data import silence_cuts

    words = [
        (580.0, 587.6, "A", "x"),
        (587.8, 605.0, "B", "y"),  # frames 587.61-587.78 are silent (floor/ceil marking)
        (605.0, 631.0, "A", "v"),
        (1165.0, 1235.0, "A", "z"),  # the whole +-30 s around 1200 is spoken ...
        (1195.0, 1210.0, "B", "w"),  # ... and partly by two speakers
    ]
    cuts, fallbacks = silence_cuts(words, 1500.0)
    assert cuts[:2] == [0.0, 587.78] and cuts[-1] == 1500.0 and fallbacks == 1
    assert cuts[2] == 1194.99  # fewest active speakers, nearest to 1200 (B is marked from 1195.00)
    # Annotation float noise: an end at 599.999999999 still marks the 600.00 frame as speech.
    assert silence_cuts([(590.0, 599.999999999, "A")], 1300.0)[0][1] == 600.01
    assert silence_cuts([], 1450.0)[0] == [0.0, 600.0, 1450.0]  # 250 s tail joins the previous window
    assert silence_cuts([], 250.0)[0] == [0.0, 250.0]
    # The tail rule looks at the nominal target: the actual cut may still move by up to search_s.
    assert silence_cuts([(570.0, 620.0, "A", "x")], 905.0)[0] == [0.0, 620.01, 905.0]  # 284.99 s tail
    assert silence_cuts([(570.01, 631.0, "A", "x")], 1499.0)[0] == [0.0, 570.0, 1499.0]  # 929 s window


def test_session_rows_inside_sorted_and_cut_items():
    session = {
        "audio_path": "az://test/audio/R0003.wav",
        "duration": 1450.0,
        "language": "Chinese",
        "words": [
            [100.0, 101.0, "<B>", "后"],
            [50.0, 51.0, "<A>", "先"],
            [570.0, 640.0, "<C>", "长句跨过切点"],  # covers +-30 s around 600: must be cut
            [700.0, 701.0, "<A>", "再"],
        ],
    }
    rows, stats = session_rows("alimeeting_train", "R0003", session)
    assert stats == {"cut_items": 1, "items": 4, "fallbacks": 1}
    first, second = rows
    cut = first["audio_length"]
    assert 570.0 <= cut <= 630.0 and second["offset"] == cut and second["audio_length"] == pytest.approx(1450.0 - cut)
    assert first["audio_path"].startswith("az://test/audio/R0003.wav#0%:")
    for row in rows:
        validate_row(row)
        spans = [(s["start"], s["end"]) for s in row["segments"]]
        assert spans == sorted(spans) and all(0 <= a < b <= row["audio_length"] for a, b in spans)
    assert [s["speaker"] for s in first["segments"]] == ["S01", "S02", "S03"]
    assert first["speaker_map"] == {"S01": "A", "S02": "B", "S03": "C"}
    long_first, long_second = first["segments"][-1], second["segments"][0]
    assert long_first["end"] == pytest.approx(cut) and long_second["start"] == 0.0
    # Text stays on the side holding the item's midpoint (605 s).
    assert (long_first["text"], long_second["text"]) == (("长句跨过切点", "") if cut > 605 else ("", "长句跨过切点"))
    assert "[" + f"{long_second['start']:.2f}" in second["text"] or long_second["text"] == ""


def test_single_window_string_path_through_shared_dataset(tmp_path):
    import numpy as np
    import soundfile as sf

    from recipe.phimm.agentic.dataset import ASRDataset
    from recipe.phimm.utils.audio import load_audio

    rate = 16000
    waveform = np.linspace(-0.5, 0.5, 4 * rate, dtype=np.float32)
    path = tmp_path / "audio.wav"
    sf.write(path, waveform, rate, subtype="FLOAT")
    dataset = ASRDataset.__new__(ASRDataset)
    dataset.ds = [{"audio_path": f"{path}#25%:50%", "prompt": [], "extra_info": {}}]
    dataset.groups, dataset.prompt_key = None, "prompt"
    (segment,) = dataset[0]["asr_segments"]
    audio, got = load_audio(segment)
    assert got == rate
    np.testing.assert_array_equal(audio, waveform[rate : 2 * rate])


def test_window_vote_recipe(monkeypatch):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    monkeypatch.setenv("MOSS_RL_MODEL", "/seed")
    monkeypatch.setenv("MOSS_RL_DATA", "/data.jsonl")
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    directory = Path(__file__).resolve().parents[2] / "phimm/src/recipe/phimm/config/v2611_dev/moss"
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        config = compose(config_name="window_vote")
        reference = compose(config_name="linked_rl_win")
    moss = config.asr.moss
    assert moss.reward_mode == "vote" and moss.enable_prefix is False
    config_dict = OmegaConf.to_container(moss.vote, resolve=True)
    assert field_configs(config_dict["fields"]) == DEFAULT_FIELDS and config_dict["reduce"] == "average"
    reward = reward_config(OmegaConf.to_container(moss.reward, resolve=True))
    assert (reward.der_collar, reward.der_include_overlap) == (0.0, True)
    assert reward.effective("ami_train")["ref_merge_gap_s"] == 1.0
    assert reward.effective("aishell4_train")["ref_merge_gap_s"] == 0.0
    assert config.data.train_batch_size == 8 and config.trainer.nnodes == 1 and config.trainer.save_freq == 50
    assert config.data.max_prompt_length >= 11856 and config.data.max_response_length >= 1.3 * 15611
    assert config.actor_rollout_ref.rollout.max_model_len >= 11856 + 20480
    assert config.algorithm.adv_estimator == "remax" and config.actor_rollout_ref.rollout.n == 8

    # Everything but data, prefix, reward, batch (one update per step) and the 1x8 layout equals R-win.
    def leaves(node, prefix=""):
        if isinstance(node, dict):
            return {k: v for key, value in node.items() for k, v in leaves(value, f"{prefix}.{key}").items()}
        return {prefix: node}

    a = leaves(OmegaConf.to_container(config, resolve=True))
    b = leaves(OmegaConf.to_container(reference, resolve=True))
    changed = {key for key in a.keys() | b.keys() if a.get(key) != b.get(key)}
    assert {key for key in changed if not key.startswith(".asr.moss.vote.")} == {
        ".data.train_batch_size",
        ".data.gen_batch_size",
        ".actor_rollout_ref.actor.ppo_mini_batch_size",
        ".critic.ppo_mini_batch_size",
        ".trainer.nnodes",
        ".trainer.save_freq",
        ".asr.expected_training_rows",
        ".asr.expected_training_steps",
        ".asr.moss.reward_mode",
        ".asr.moss.enable_prefix",
        ".asr.moss.reward.der_collar",
        ".asr.moss.reward.der_include_overlap",
        ".actor_rollout_ref.actor.ppo_max_token_len_per_gpu",
        ".actor_rollout_ref.ref.log_prob_max_token_len_per_gpu",
        ".actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu",
        ".actor_rollout_ref.rollout.max_model_len",
        # Unused distillation teacher defaults interpolate the data lengths.
        ".distillation.teacher_models.teacher_model.inference.prompt_length",
        ".distillation.teacher_models.teacher_model.inference.response_length",
        ".actor_rollout_ref.rollout.prompt_length",
        ".actor_rollout_ref.rollout.response_length",
        ".data.max_prompt_length",
        ".data.max_response_length",
        ".data.max_model_length",
        ".data.shuffle",
        ".data.seed",
        ".ray_kwargs.ray_init.runtime_env.env_vars.MOSS_TD_MAX_AUDIO_S",
        # In-training M2 validation block (off by default; vibevoice_asr.moss.inval).
        ".data.moss_inval",
    } | {key for key in changed if key.startswith(".asr.moss.inval.")}
    assert RewardConfig(**OmegaConf.to_container(reference.asr.moss.reward)).der_collar == 0.25


def test_agent_scores_single_window_against_greedy():
    """Agent path: greedy scores 0 with accuracies; samples vote against them; logs per source."""
    rl_agent = pytest.importorskip("vibevoice_asr.moss.rl_agent")
    from omegaconf import OmegaConf
    from vibevoice_asr.moss.rl_score import WindowOutput

    agent = rl_agent.MossTrajectoryAgentLoop.__new__(rl_agent.MossTrajectoryAgentLoop)
    agent.config = OmegaConf.create(
        {
            "asr": {
                "moss": {
                    "reward_mode": "vote",
                    "reward": {"protocol": "v2", "ref_merge_gap_s_by_source": {"ami_train": 1.0}},
                    "vote": {"reduce": "average", "fields": DEFAULT_FIELDS},
                }
            }
        }
    )
    row = {
        "segments": [{"start": 1.0, "end": 5.0, "speaker": "S01", "text": "hello there"}],
        "source": "ami_train",
        "language": "English",
    }
    greedy_window = WindowOutput(0, 0.0, 90.0, [Segment(1.0, 4.0, "S01", "hello")])
    greedy = agent.score(row, [greedy_window], None)
    assert greedy["score"] == 0.0 and greedy["acc_miss"] == pytest.approx(0.75)
    baseline = {k.removeprefix("acc_"): v for k, v in greedy.items() if k.startswith("acc_")}
    better = agent.score(row, [WindowOutput(0, 0.0, 90.0, [Segment(1.0, 5.0, "S01", "hello there")])], None, baseline)
    assert better["d_miss"] == pytest.approx(0.25) and better["d_word"] == pytest.approx(0.5)
    assert better["d_char"] == pytest.approx(0.5)
    assert better["score"] == pytest.approx((0.5 + 0.5 + 0.25 + 0.0 + 0.0 + 0.05) / 6)
    invalid = agent.score(row, [WindowOutput(0, 0.0, 90.0, [], False)], None, baseline)
    assert invalid["acc_fmt"] == 0.0 and invalid["invalid"] == 1 and invalid["score"] < 0
    with pytest.raises(ValueError):
        agent.score(row, [greedy_window, greedy_window], None, baseline)
    metrics = rl_agent.vote_metrics(
        [{**better, "asr_data_source": "ami_train"}, {**invalid, "asr_data_source": "ami_train"}]
    )
    assert metrics["moss_vote/ami_train/d_miss/nonzero_frac"] == 1.0
    assert metrics["moss_vote/all/acc_fmt/mean"] == 0.5


def test_agent_run_waits_for_greedy_before_scoring():
    """run(): sample rollout first, then await the concurrent greedy, then score against its accuracies."""
    import asyncio
    from types import SimpleNamespace

    rl_agent = pytest.importorskip("vibevoice_asr.moss.rl_agent")
    from omegaconf import OmegaConf
    from vibevoice_asr.moss.rl_score import WindowOutput

    events, released = [], asyncio.Event()
    agent = rl_agent.MossTrajectoryAgentLoop.__new__(rl_agent.MossTrajectoryAgentLoop)
    agent.config = OmegaConf.create({"asr": {"moss": {"reward_mode": "vote", "sample_dump_dir": None}}})
    window = WindowOutput(0, 0.0, 600.0, [Segment(1.0, 500.0, "S01", "hi")])
    record = {"raw": "", "n_exemplars": 0, "prefix_len": 0, "tokens": 10, "gen_s": 1.0, "invalid": None}

    async def rollout(traj, sampling_params, *, greedy, segments):
        events.append("rollout")
        return [SimpleNamespace(reward_score=None, extra_fields={})], [window], [record], None

    def score(traj, windows, wav, baseline=None):
        events.append(("score", baseline))
        return {"score": 0.1, "acc_word": 0.6}

    async def resolve():
        events.append("resolve")
        await released.wait()
        return {"extra_info": {"greedy_reward": {"score": 0.0, "acc_word": 0.5, "acc_fmt": 1.0}}}

    agent.rollout, agent.score = rollout, score
    kwargs = {
        "asr_validate": False,
        "moss_traj_json": '{"id": "x"}',
        "asr_segments": None,
        "data_source": "ami_train",
        "uid": "u",
        "extra_info": {"greedy_reward": {"score": 9.0, "acc_word": 0.0}},  # stale, must not be used
    }

    async def main():
        task = asyncio.create_task(agent.run({}, asr_resolve_greedy=resolve, **kwargs))
        for _ in range(20):
            await asyncio.sleep(0)
        assert events == ["rollout", "resolve"]  # waiting on greedy, not scoring yet
        released.set()
        return await task

    outputs = asyncio.run(main())
    assert events[2] == ("score", {"word": 0.5, "fmt": 1.0})
    info = outputs[0].extra_fields["reward_extra_info"]
    assert outputs[0].reward_score == 0.1 and info["greedy_score"] == 0.0 and info["adv_raw"] == 0.1
    events.clear()
    with pytest.raises(ValueError, match="greedy baseline"):
        asyncio.run(agent.run({}, **{**kwargs, "extra_info": {}}))
