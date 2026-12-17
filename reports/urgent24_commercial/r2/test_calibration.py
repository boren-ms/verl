import analyze
import numpy as np
import pipeline
import pytest
import run


@pytest.fixture(autouse=True)
def known_families(monkeypatch):
    monkeypatch.setattr(run, "family_mapping", lambda: {name: name for name in ["TUT", "DEMAND", "WHAM"]})


def examples():
    rows = [
        {
            "id": "fileid_" + str(index),
            "family": name,
            "noise_uid": name,
            "snr_dB": "5",
            "augmentation": "none",
            "rir_uid": "none",
            "fs": "16000",
        }
        for index, name in enumerate(["TUT", "DEMAND", "WHAM"] * 2)
    ]
    curves = np.array(
        [[10, 10, 10, 10, 10, 10], [8, 8, 8, 8, 8, 8], [6, 6, 6, 6, 6, 6], [4, 4, 4, 4, 4, 4]], dtype=float
    )
    return rows, curves


def test_family_uses_audited_source_not_filename_guess(monkeypatch):
    monkeypatch.setattr(run, "family_mapping", lambda: {"file233_loc25": "WHAM"})
    assert run.family({"noise_uid": "file233_loc25"}) == "WHAM"
    with pytest.raises(KeyError):
        run.family({"noise_uid": "unverified"})


def test_piecewise_root_and_bounds(monkeypatch):
    monkeypatch.setattr(analyze, "family", lambda row: row["family"])
    rows, curves = examples()
    knobs, prediction = analyze.fit_offsets(rows, curves, np.full(6, 7.0), np.arange(6), 1.0)
    assert list(knobs["offsets"].values()) == pytest.approx([-0.75] * 3)
    assert prediction == pytest.approx(np.full(6, 7.0))
    knobs, _ = analyze.fit_offsets(rows, curves, np.full(6, 20.0), np.arange(6), 1.0)
    assert list(knobs["offsets"].values()) == [-3.0] * 3


def test_validation_errors_cannot_change_training_knobs(monkeypatch):
    monkeypatch.setattr(analyze, "family", lambda row: row["family"])
    rows, curves = examples()
    target = np.full(6, 7.0)
    training = np.array([0, 1, 2])
    original, _ = analyze.choose(rows, {1.0: curves}, target, np.full(6, 100), training)
    changed = curves.copy()
    changed[:, 3:] *= 100
    target[3:] *= 300
    repeated, _ = analyze.choose(rows, {1.0: changed}, target, np.full(6, 100), training)
    assert original[0] == repeated[0]


def test_late_tie_prefers_one(monkeypatch):
    monkeypatch.setattr(analyze, "family", lambda row: row["family"])
    rows, curves = examples()
    (knobs, _), _ = analyze.choose(rows, {0.7: curves, 1.0: curves}, np.full(6, 7), np.full(6, 100), np.arange(6))
    assert knobs["late_gain"] == 1.0


def test_corpus_wer_and_every_wer_has_gain(monkeypatch):
    monkeypatch.setattr(analyze, "family", lambda row: row["family"])
    rows, _ = examples()
    baseline = {row["id"]: {"n_err": 3, "n_ref": 10 if index else 100} for index, row in enumerate(rows)}
    summary = analyze.summarize(rows, [baseline] * 3, [np.full(6, 3.0)] * 3, np.arange(6), True)
    overall = next(row for row in summary["groups"] if row["group"] == "overall")
    assert overall["A"] == pytest.approx(18 / 150)
    assert overall["gain_1_minus_B_over_A"] == [0.0] * 3
    assert overall["passed"] == [True] * 3


def test_existing_gpu_clock_cannot_be_reset(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    clock = tmp_path / "gpu_clock.json"
    clock.write_text('{"start_unix": 123}')
    with pytest.raises(RuntimeError, match="禁止重置预算"):
        pipeline.main()
    assert clock.read_text() == '{"start_unix": 123}'
