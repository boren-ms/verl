from vibevoice_asr.prepare_meetings import parse_textgrid

GRID = """File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 10
tiers? <exists>
size = 1
item []:
    item [1]:
        class = "IntervalTier"
        name = "spk1"
        xmin = 0
        xmax = 10
        intervals: size = 3
        intervals [1]:
            xmin = 0
            xmax = 2
            text = "一行"
        intervals [2]:
            xmin = 2
            xmax = 5
            text = "跨行的
文本 ""引号""
"
        intervals [3]:
            xmin = 5
            xmax = 10
            text = ""
"""


def test_parse_textgrid_multiline_text(tmp_path):
    path = tmp_path / "a.TextGrid"
    path.write_text(GRID, encoding="utf-8")
    xmax, tiers = parse_textgrid(path)
    assert xmax == 10
    assert tiers["spk1"] == [(0.0, 2.0, "一行"), (2.0, 5.0, '跨行的 文本 "引号" '), (5.0, 10.0, "")]
