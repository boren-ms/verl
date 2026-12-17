"""Commercial-material license gates and independent holdout tests."""

import csv
import json

import pytest

from recipe.phimm.tools.urgent24_commercial import (
    audit_fsd,
    license_tier,
    parse_freesound_page,
    select_candidates,
    stratified_holdout,
)


@pytest.mark.parametrize(
    ("url", "tier"),
    [
        ("https://creativecommons.org/publicdomain/zero/1.0/", "A"),
        ("http://creativecommons.org/licenses/by/3.0/", "A"),
        ("https://creativecommons.org/licenses/by/4.0", "A"),
        ("https://creativecommons.org/licenses/by-sa/3.0/", "B"),
        ("https://creativecommons.org/licenses/by-nc/4.0/", "excluded"),
        ("https://creativecommons.org/licenses/by-nc-sa/3.0/", "excluded"),
        ("https://creativecommons.org/licenses/by-nd/4.0/", "unverified"),
        ("https://creativecommons.org/licenses/sampling+/1.0/", "unverified"),
        ("https://creativecommons.org.attacker.org/licenses/by/4.0/", "unverified"),
        ("https://attacker.org/licenses/by/4.0/", "unverified"),
        ("https://creativecommons.org/licenses/by/99.0/", "unverified"),
        ("https://creativecommons.org/licenses/by/4.0/extra", "unverified"),
        ("", "unverified"),
        ("CC BY 4.0", "unverified"),
    ],
)
def test_license_tier_is_fail_closed(url, tier):
    assert license_tier(url) == tier


def test_fsd_per_clip_not_dataset_license(tmp_path):
    metadata = tmp_path / "info.json"
    labels = tmp_path / "labels.csv"
    metadata.write_text(
        json.dumps(
            {
                "1": {"license": "https://creativecommons.org/licenses/by/4.0/", "uploader": "author"},
                "2": {"license": "https://creativecommons.org/licenses/by-nc/4.0/"},
                "3": {"license": "https://creativecommons.org/licenses/by-sa/3.0/"},
            }
        )
    )
    with labels.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["fname", "labels"])
        writer.writeheader()
        for identifier in ("1", "2", "3"):
            writer.writerow({"fname": identifier, "labels": "Chatter,Crowd"})
    result = audit_fsd([metadata], [labels])
    assert result["tier_counts"] == {"A": 1, "excluded": 1, "B": 1}
    assert result["a_tier_label_counts"] == {"Chatter": 1, "Crowd": 1}
    assert not any(record["approved_for_use"] for record in result["clips"])
    assert result["clips"][0]["uploader"] == "author"
    with pytest.raises(ValueError, match="Duplicate FSD50K clip"):
        audit_fsd([metadata, metadata], [labels])
    labels.write_text("fname,labels\n1,Chatter\n")
    with pytest.raises(ValueError, match="identical coverage"):
        audit_fsd([metadata], [labels])


def test_holdout_is_balanced_stratified_and_independent_of_outcomes():
    rows = [
        {
            "id": f"fileid_{index}",
            "fs": (16000, 24000, 48000)[index % 3],
            "rir_uid": "none" if index % 4 else "rir",
            "augmentation": ("none", "clipping(min=0.1,max=0.9)")[index % 2],
        }
        for index in range(1000)
    ]
    result = stratified_holdout(rows)
    dev = set(result["partitions"]["dev"])
    test = set(result["partitions"]["test"])
    assert len(dev) == len(test) == 500
    assert not dev & test
    assert dev | test == {row["id"] for row in rows}
    assert all(abs(row["dev"] - row["test"]) <= 1 for row in result["strata"])
    assert result == stratified_holdout(rows[::-1])
    for row in rows:
        row["wer"] = 999
        row["n_err"] = 1
    assert result == stratified_holdout(rows)
    assert result != stratified_holdout(rows, seed=19)
    with pytest.raises(ValueError, match="Duplicate utterance"):
        stratified_holdout(rows + [rows[0]])


def test_original_freesound_license_author_and_audio_identity():
    html = """
    <meta property="og:audio:artist" content="author">
    <meta property="og:url" content="https://freesound.org/people/author/sounds/12345/">
    <a title="Go to the full license text" href="https://creativecommons.org/licenses/by/3.0/">CC BY</a>
    <div data-sound-id="12345" data-ogg="https://cdn.freesound.org/previews/12/12345_99-lq.ogg"
         data-duration="10.0" data-title="Traffic"></div>
    """
    record = parse_freesound_page(html, "12345", "author")
    assert record["duration"] == 10
    assert record["license"] == "https://creativecommons.org/licenses/by/3.0/"
    for changed in (
        html.replace("by/3.0", "by-nc/3.0"),
        html.replace('content="author"', 'content="other"'),
        html.replace("previews/12/12345_", "previews/12/12346_"),
        html.replace("cdn.freesound.org", "attacker.org"),
        html.replace("10.0", "1.0"),
    ):
        with pytest.raises(ValueError):
            parse_freesound_page(changed, "12345", "author")


def test_candidate_selection_never_uses_nc_or_music():
    audit = {
        "clips": [
            {"id": str(index), "tier": tier, "uploader": "author", "labels": labels}
            for index, (tier, labels) in enumerate(
                [("A", ["Chatter"]), ("excluded", ["Chatter"]), ("A", ["Chatter", "Music"]), ("B", ["Crowd"])]
            )
        ]
    }
    result = select_candidates(audit)
    assert [record["id"] for record in result["clips"]] == ["0"]
    assert result == select_candidates(audit)
