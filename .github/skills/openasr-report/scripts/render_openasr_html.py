#!/usr/bin/env python3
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
"""Render an openasr-report workbook as a colored HTML comparison (English table content).

Default content: the headline rows (EN-LB7 avg, ML-LB avg, LF avg, then legacy summaries)
and the three main tables EN-LB7, ML-LB and LF, with one gain column per model pair.
``--appendix`` adds the legacy appendix sections. Values are read back from the workbook
with ``build_openasr_xlsx.read_existing_xlsx``; gains are ``1 - new/old``, and averages use
matched coverage exactly like the builder. Gains against the first column are checked
against the workbook's headline WERR cells.

    render_openasr_html.py report.xlsx --out report.html [--pairs A:B,A:C,B:C] [--appendix]
"""

from __future__ import annotations

import argparse
import html
import math
import sys
from pathlib import Path

from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_openasr_xlsx as b  # noqa: E402


def gain(old, new):
    return None if old is None or new is None or old <= 0 else 1 - new / old


def row_values(kind, payload, metrics):
    if kind == "data":
        return metrics.get(payload)
    if kind in ("group", "total"):
        return b._mean_error(metrics, payload)
    return payload(metrics)  # coverage text


def matched_pair(kind, payload, old, new):
    """(old WER, new WER, gain) over the datasets both models cover, so the shown A → B matches the gain."""
    if kind == "data":
        a, c = old.get(payload), new.get(payload)
    else:
        common = [[ds for ds in group if ds in old and ds in new] for group in payload]
        a, c = b._mean_error(old, common), b._mean_error(new, common)
    g = gain(a, c)
    return (a, c, g) if g is not None else (None, None, None)


def row_gain(kind, payload, old, new):
    return matched_pair(kind, payload, old, new)[2]


def default_pairs(n):
    if n <= 3:
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    return [(0, j) for j in range(1, n)]


def parse_pairs(text, n):
    pairs = []
    for item in text.split(","):
        old, new = (ord(x.strip().upper()) - ord("A") for x in item.split(":"))
        if not (0 <= old < n and 0 <= new < n and old != new):
            raise ValueError(f"invalid pair {item!r} for {n} models")
        pairs.append((old, new))
    return pairs


def check_headline(path, columns):
    """Gains against column A must equal the workbook's numeric headline WERR cells."""
    wb = load_workbook(path, data_only=True)
    try:
        ws = wb["headline"]
        n = len(columns)
        for r, (label, _, groups) in enumerate(b.HEADLINE_ROWS, start=3):
            assert ws.cell(r, 1).value == label, (label, ws.cell(r, 1).value)
            if groups is None:
                continue
            for j in range(1, n):
                want = ws.cell(r, 1 + n + j).value
                got = row_gain("total", groups, columns[0][1], columns[j][1])
                assert (want is None) == (got is None) and (got is None or math.isclose(got, want, abs_tol=1e-12)), (
                    label,
                    j,
                    got,
                    want,
                )
    finally:
        wb.close()


def pct(x, digits=2):
    return "—" if x is None else f"{100 * x:.{digits}f}%"


def gain_cell(old, new, g):
    if g is None:
        return '<td class="g na">—</td>'
    k = max(-1.0, min(1.0, g / 0.10))  # saturate at ±10% relative
    cls = "pos" if g > 0.0005 else "neg" if g < -0.0005 else "flat"
    return (
        f'<td class="g {cls}" style="--a:{0.12 + 0.55 * abs(k):.2f}"><span class="ab">{pct(old)} → {pct(new)}</span>'
        f"<b>{g:+.2%}</b></td>"
    )


def table_rows(specs, columns, pairs):
    out = []
    for kind, label, payload in specs:
        if kind == "note":
            continue
        values = [row_values(kind, payload, metrics) for _, metrics in columns]
        if kind == "coverage":
            cells = "".join(f"<td>{html.escape(v)}</td>" for v in values)
            out.append(f'<tr class="cov"><th>{html.escape(label)}</th>{cells}<td colspan="{len(pairs)}"></td></tr>')
            continue
        cells = "".join(f"<td>{pct(v, 4)}</td>" for v in values)
        gains = "".join(gain_cell(*matched_pair(kind, payload, columns[i][1], columns[j][1])) for i, j in pairs)
        cls = {"data": "data", "group": "lang", "total": "total"}[kind]
        out.append(f'<tr class="{cls}"><th>{html.escape(label)}</th>{cells}{gains}</tr>')
    return "\n".join(out)


def render(path, title, pairs=None, appendix=False):
    columns = b.read_existing_xlsx(Path(path))
    check_headline(path, columns)
    n = len(columns)
    pairs = pairs or default_pairs(n)
    ids = [chr(ord("A") + i) for i in range(n)]
    head = (
        "<tr><th>Metric</th>"
        + "".join(f"<th>{ids[i]}</th>" for i in range(n))
        + "".join(f"<th>{ids[i]} → {ids[j]}</th>" for i, j in pairs)
        + "{extra}</tr>"
    )
    headline = []
    for label, definition, groups in b.HEADLINE_ROWS:
        if groups is None:
            headline.append(f'<tr class="sec"><th colspan="{1 + n + len(pairs) + 1}">{html.escape(label)}</th></tr>')
            continue
        values = [b._mean_error(m, groups) for _, m in columns]
        cls = "hl" if label in ("EN-LB7 avg", "ML-LB avg", "LF avg") else "legacy"
        gains = "".join(gain_cell(*matched_pair("total", groups, columns[i][1], columns[j][1])) for i, j in pairs)
        headline.append(
            f'<tr class="{cls}"><th>{html.escape(label)}</th>'
            + "".join(f"<td>{pct(v, 4)}</td>" for v in values)
            + gains
            + f'<td class="def">{html.escape(definition)}</td></tr>'
        )
    sections = []
    for _, section, specs in b.main_table_specs() + (b.appendix_table_specs() if appendix else []):
        notes = "".join(f'<p class="note">{html.escape(label)}</p>' for kind, label, _ in specs if kind == "note")
        sections.append(
            f'<h2>{html.escape(section)}</h2>{notes}<div class="wrap"><table><thead>'
            f"{head.format(extra='')}</thead><tbody>\n{table_rows(specs, columns, pairs)}\n"
            "</tbody></table></div>"
        )
    legend = "; ".join(f"{ids[i]} = {html.escape(label)}" for i, (label, _) in enumerate(columns))
    return TEMPLATE.format(
        title=html.escape(title),
        legend=legend,
        headline_head=head.format(extra="<th>Definition</th>"),
        headline="\n".join(headline),
        sections="\n".join(sections),
    )


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ --bg:#ffffff; --fg:#1f2328; --muted:#656d76; --line:#d0d7de; --sec:#d9e1f2; --lang:#fff2cc; --tot:#e2efda;
        --pos:34,134,58; --neg:207,34,46; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#0d1117; --fg:#e6edf3; --muted:#8d96a0;
        --line:#30363d; --sec:#1c2b45; --lang:#3a3315; --tot:#1d3324; --pos:63,185,80; --neg:248,81,73; }} }}
:root[data-theme="dark"] {{ --bg:#0d1117; --fg:#e6edf3; --muted:#8d96a0; --line:#30363d; --sec:#1c2b45; --lang:#3a3315;
        --tot:#1d3324; --pos:63,185,80; --neg:248,81,73; }}
body {{ background:var(--bg); color:var(--fg); font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;
        margin:0; padding:16px; }}
h1 {{ font-size:20px; margin:0 0 4px; }} h2 {{ font-size:16px; margin:24px 0 8px; }}
p {{ color:var(--muted); max-width:1100px; margin:4px 0; }} p.note {{ font-size:12px; }}
.wrap {{ overflow-x:auto; }}
table {{ border-collapse:collapse; font-variant-numeric:tabular-nums; }}
th, td {{ border:1px solid var(--line); padding:4px 8px; text-align:center; white-space:nowrap; }}
th:first-child {{ text-align:left; }}
thead th {{ background:var(--sec); position:sticky; top:0; }}
tr.sec th {{ background:var(--sec); text-align:left; }}
tr.cov > * {{ color:var(--muted); font-style:italic; }}
tr.lang > * {{ background:var(--lang); }} tr.total > *, tr.hl > th {{ background:var(--tot); font-weight:600; }}
tr.hl td:not(.g) {{ font-weight:700; }}
td.g {{ text-align:right; }} td.g .ab {{ color:var(--muted); font-size:12px; margin-right:6px; }}
td.g.pos {{ background:rgba(var(--pos),var(--a)); }} td.g.neg {{ background:rgba(var(--neg),var(--a)); }}
td.def {{ text-align:left; white-space:normal; color:var(--muted); font-size:12px; min-width:260px; }}
</style></head><body>
<h1>{title}</h1>
<p>{legend}. Gain cells read “WER old → new (gain 1−new/old)”; green means lower error, red a regression;
color saturates at ±10%. Averages use matched dataset coverage.</p>
<h2>Headline</h2>
<div class="wrap"><table><thead>{headline_head}</thead><tbody>
{headline}
</tbody></table></div>
{sections}
</body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("xlsx")
    parser.add_argument("--out", help="Output HTML (default: workbook path with .html).")
    parser.add_argument("--title", default="OpenASR comparison")
    parser.add_argument("--pairs", help="Comma-separated old:new column letters, e.g. A:B,A:C,B:C.")
    parser.add_argument("--appendix", action="store_true", help="Also render the legacy appendix sections.")
    args = parser.parse_args()
    n = len(b.read_existing_xlsx(Path(args.xlsx)))
    pairs = parse_pairs(args.pairs, n) if args.pairs else None
    out = Path(args.out or Path(args.xlsx).with_suffix(".html"))
    out.write_text(render(args.xlsx, args.title, pairs, args.appendix))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
