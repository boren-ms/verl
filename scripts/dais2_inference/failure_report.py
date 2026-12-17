"Render the internal Chinese failure report from CPU-only derived tables."

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

SYSTEMS = ("B0", "M0", "PX", "R-win")
FOCUS = ("id", "de", "vi", "en", "zh")
FAILURE_NAMES = {
    "empty": "空输出",
    "short": "过短",
    "loop": "上游循环",
    "truncated": "截断",
    "early": "提前结束",
    "wrong_language": "高置信非目标语言",
    "mixed_language": "混语言候选",
    "parse_empty": "解析后空",
    "parsed_short": "解析后过短",
    "parsed_early": "有效时间覆盖缺失（含解析空）",
    "missing_speaker": "原始窗口缺 speaker 标记",
    "missing_timestamp": "原始窗口时间标记不足",
}


def load_csv(root, name):
    with (root / name).open() as stream:
        return list(csv.DictReader(stream))


def number(value):
    return float(value) if value not in (None, "", "None") else None


def percent(value):
    value = number(value)
    return f"{100 * value:.3f}%" if value is not None else "NA"


def comparison(baseline, observed):
    baseline, observed = number(baseline), number(observed)
    gain = 1 - observed / baseline if baseline and observed is not None else None
    return f"A={percent(baseline)}；B={percent(observed)}；收益={percent(gain)}"


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
            *(
                "| " + " | ".join(str(value).replace("|", "\\|").replace("\n", " ") for value in row) + " |"
                for row in rows
            ),
        ]
    )


def comparison_row(row):
    return comparison(row["baseline_der_A"], row["error_rate"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    args = parser.parse_args()
    scopes = load_csv(args.data, "scopes.csv")
    failures = load_csv(args.data, "failure-scopes.csv")
    records = load_csv(args.data, "failure-per-recording.csv")
    transitions = load_csv(args.data, "paired-transitions.csv")
    counterfactuals = load_csv(args.data, "counterfactuals.csv")
    examples = json.loads((args.data / "examples.json").read_text())
    receipt = json.loads((args.data / "provenance.json").read_text())
    pooled = [row for row in scopes if row["repeat"] == "pooled"]

    def select(protocol, system, language="Overall", bucket="all"):
        return next(
            row
            for row in pooled
            if (row["protocol"], row["system"], row["language"], row["overlap_bucket"])
            == (protocol, system, language, bucket)
        )

    official = "official_c0_overlap"
    protocol = "protocol_c025_nooverlap"
    lines = [
        "# DAIS-2 既有推理失败分析（内部 gated 数据）",
        "",
        f"完成时间：{receipt['created_at_pst']}（西雅图时间，PST）。",
        "",
        (
            "**仅供内部研究；不含完整参考转录、不含音频、不含凭据。没有"
            "重解码、没有 GPU 使用、没有创建或恢复 pool；PR "
            "#18 未修改、未合并。**"
        ),
        "",
        "## 1. 来源、执行与口径",
        "",
        ("- 数据 revision：`b04d0ef63a803388e4233d8cc0decd71f569563f`，1413 条、21 语言。"),
        (
            "- 推理 commit：`00f6706d2750522a4"
            "95ee66e21eb64eb4f123a85`；runti"
            "me `91fa39406da9305ce3ce59525f"
            "01d2d1fed4b185`；官方适配器 `3064c46"
            "beb5b4431eb0cf4719947f45ab8f3d"
            "198`；汇总 `bce986c22077039ee589d"
            "1ed0736d5f1e59b1375`。"
        ),
        (f"- 分析代码：`exp/dais2-failure-analysis-20261217`，commit `{args.code_commit}`，从推理 commit 新开分支。"),
        (
            "- CPU 节点：`"
            f"{receipt['hostname']}"
            "`；`nice="
            f"{receipt['nice']}"
            "`，`CUDA_VISIBLE_DEVICES=''`，`O"
            "MP_NUM_THREADS=OPENBLAS_NUM_TH"
            "READS=RAYON_NUM_THREADS=1`，单进程"
            "。先运行 `zsh -ic 'bls'`，选 128 CPU"
            "、load 7.93 的既有节点，没有申请资源。"
        ),
        (
            "- 校验："
            f"{len(receipt['verified_inputs'])}"
            " 个已用输入按此前 Azure inventory 的 si"
            "ze/SHA-256 核验；"
            f"{receipt['official_recordings']}"
            " 个官方逐条记录、"
            f"{receipt['protocol_recordings']}"
            " 个 `_protocol` 逐条记录完整覆盖八个 run。"
            "每条 c0 分母/miss/FA 与官方原始分数对齐，容差 "
            "0.00005 s；c0.25 不含重叠与原始 `_prot"
            "ocol` 对齐，容差 0.001 s。"
        ),
        (
            "- 所有主结果都是 **raw**，不是 P1；主口径官方 "
            "c0 含重叠，附录 `_protocol` c0.25 不含"
            "重叠。不更换 scorer、不重新评测模型。"
        ),
        (
            "- Azure 根：`az://orngwus2cresco"
            "/data/boren/data/verl/vibevoic"
            "e_asr/dais2/b04d0ef63a803388e4"
            "233d8cc0decd71f569563f/`；相对来源统"
            "一为 `inference/00f6706d2/`。"
        ),
        (
            "- 每个 system 的汇总都是 r1+r2 的原始错误时"
            "长/原始参考说话人时长之比；两次参考分母相同，因此等于两次 "
            "DER 均值。表中 r1+r2 的条数和时长按请求计，不能误"
            "读成物理录音数翻倍；失败表另给去重录音数与去重音频时长。逐次"
            "结果和完整分子分母见 CSV 的 `source_runs`"
            " / `source` 字段。"
        ),
        (
            "- 所有收益都严格为 **1 − B/A**；DER 表以 "
            "B0 为 A，当前系统为 B；移除失败表以全量 DER 为 "
            "A、移除后 DER 为 B。收益不是百分点差。NA 表示没有"
            "可评分分母。"
        ),
        "",
        "### 失败定义及局限",
        "",
        (
            "空输出=原始输出去掉时间/说话人/事件标签后无正文；过短=原始正文 whitespace"
            " 词数/参考 whitespace 词数 <0.3（zh 无"
            "可靠空格词界，因此单独用 Unicode 字母数字字符数，两"
            "种单位不混算）；循环=固定 runtime 的上游 `Rep"
            "etitionDetector`，逐 20 字符前缀扫描每个"
            "窗口；截断=任意原始窗口 `truncated=true`；"
            "提前结束=存在有效段，且最后有效段终点比音频末尾早 >30 s。"
            "无有效段时无法测量真实结束点，不冒充提前结束。类型可重叠，不能相加。"
        ),
        (
            "另外单列解析后空、解析后过短、有效时间覆盖缺失（把解析空视作"
            "覆盖 0）、任一原始窗口没有 [Sxx]、任一有文字窗口数字"
            "时间标记少于两个。语言检测一律看原始正文，不因官方 pars"
            "er 丢弃格式错误内容而把有转录误报为空。raw_last_"
            "marker_s 保存带窗口 offset 的最末数字标记，"
            "但非法格式的标记不等于有效段终点。"
        ),
        "",
        (
            "语言识别使用 CPU `lingua-language-de"
            "tector==2.1.1` 的 all-spoken-la"
            "nguages / low-accuracy 模式，不看参考"
            "转录内容。全文第一名置信度≥0.6、与第二名差≥0.2 才判"
            "目标/非目标；逐段至少 30 个字母、同样阈值，目标与异语言"
            "各占≥20% 字母量为混语言候选。`id/ms` 作为兼容组"
            "，避免近亲语言误报；英译/中译仅是输出语言候选，**不是已经"
            "证明翻译**。逐条全文标签、置信度、margin、目标/英文"
            "/中文/未知字母比例均保留在 `failure-per-re"
            "cording.csv`。"
        ),
        "",
        (
            "DER 贡献是该类录音的全部错误时长占本语言错误时长的比例，"
            "是关联分摊，不是该失败的因果效应；删除难例还改变分母，移除后"
            " DER 不能当作可部署收益。"
        ),
        "",
        (
            "miss 由逐时间区间 `max(Nref−Nhyp,0)`"
            " 按参考同时说话人数≥2 / ≤1 拆分。参考是官方 for"
            "ced-word activity，间隔≤0.2 s 合并。"
            "FA 暂停部分严格定义为 merged-word 参考无活动"
            "、但原始 alignment segment 的联合范围内有"
            "活动，测的是可能可被停顿切分修复的候选上界；不能把整段话的连"
            "续转录一概叫幻觉。"
        ),
        "",
        (
            "FA 不是天然只有两类：除段内停顿，还存在原始参考段外活动和"
            "参考语音期间多报说话人。因此表中二分为『段内停顿 / 非停顿"
            "』，并在 CSV 与附表将后者拆成『原始段外 / 多报说话人"
            "』，三者相加严格等于 FA。把多报说话人强塞进『段外』会误导"
            "。"
        ),
        "",
        "## 2. 主表：官方 c0、含重叠",
        "",
        (
            "来源：每行指定 system 的 `scores/{syst"
            "em}/r1/*/official.raw.json` + "
            "`r2`；单位均为 DER 分母上的百分比，miss+FA+"
            "conf=DER。"
        ),
        "",
    ]
    main_rows = []
    for system in SYSTEMS:
        row = select(official, system)
        main_rows.append(
            (
                row["source_runs"],
                comparison(row["baseline_der_A"], row["error_rate"]),
                percent(row["miss_rate"]),
                percent(row["fa_rate"]),
                percent(row["conf_rate"]),
                percent(row["miss_overlap_rate"]),
                percent(row["miss_nonoverlap_rate"]),
                percent(row["fa_pause_rate"]),
                percent(row["fa_not_pause_rate"]),
            )
        )
    lines += [
        table(
            [
                "来源 run",
                "DER A/B 与收益",
                "miss",
                "FA",
                "conf",
                "miss 重叠",
                "miss 非重叠",
                "FA 段内停顿",
                "FA 非停顿",
            ],
            main_rows,
        ),
        "",
        "### FA 非停顿补充拆分",
        "",
        table(
            ["来源 run", "原始参考段外", "参考有语音时多报说话人", "FA 原始分子/分母 s"],
            [
                (
                    select(official, system)["source_runs"],
                    percent(select(official, system)["fa_outside_original_rate"]),
                    percent(select(official, system)["fa_extra_speaker_rate"]),
                    (f"{float(select(official, system)['fa_s']):.6f} / {float(select(official, system)['den_s']):.6f}"),
                )
                for system in SYSTEMS
            ],
        ),
        "",
        "### 逐语言 DER 与三项",
        "",
        (
            "来源：各行 language 的 `scores/{syst"
            "em}/r1/{language}/official.raw"
            ".json` + r2；每个单元格给 DER，括号为 mis"
            "s/FA/conf，收益均相对同一行 B0 的 A。"
        ),
        "",
    ]
    language_rows = []
    languages = sorted({row["language"] for row in pooled if row["language"] != "Overall"})
    for language in languages:
        cells = [language]
        for system in SYSTEMS:
            row = select(official, system, language)
            cells.append(
                f"{system}"
                "/r1+r2："
                f"{comparison(row['baseline_der_A'], row['error_rate'])}"
                " ("
                f"{percent(row['miss_rate'])}"
                "/"
                f"{percent(row['fa_rate'])}"
                "/"
                f"{percent(row['conf_rate'])}"
                ")"
            )
        language_rows.append(cells)
    lines += [
        table(["语言", *SYSTEMS], language_rows),
        "",
        (
            "逐语言 miss 重叠/非重叠、FA 停顿/非停顿/原始段外"
            "/多报说话人的全部 21×4 数字，以及逐语言×重叠档拆分，"
            "见 `scopes.csv`（`protocol=offic"
            "ial_c0_overlap`、`repeat=pooled"
            "`）；单次 r1/r2 同表，原始秒数与比例并列。"
        ),
        "",
        "### 按 overlap_type 档拆分",
        "",
        table(
            ["档", "来源 run", "DER A/B 与收益", "miss 重叠/非重叠", "FA 停顿/非停顿", "conf"],
            [
                (
                    bucket,
                    select(official, system, bucket=bucket)["source_runs"],
                    comparison(
                        select(official, system, bucket=bucket)["baseline_der_A"],
                        select(official, system, bucket=bucket)["error_rate"],
                    ),
                    percent(select(official, system, bucket=bucket)["miss_overlap_rate"])
                    + " / "
                    + percent(select(official, system, bucket=bucket)["miss_nonoverlap_rate"]),
                    percent(select(official, system, bucket=bucket)["fa_pause_rate"])
                    + " / "
                    + percent(select(official, system, bucket=bucket)["fa_not_pause_rate"]),
                    percent(select(official, system, bucket=bucket)["conf_rate"]),
                )
                for bucket in ("low", "medium", "high")
                for system in SYSTEMS
            ],
        ),
        "",
        "## 3. id / de / vi 失败，对照 en / zh",
        "",
        "### 输出语言与说话人数误差",
        "",
        (
            "来源：`runs/{M0,PX}/r{1,2}/w*/dec"
            "ode/details.raw.jsonl`（原始）、`sc"
            "ores/{M0,PX}/r{1,2}/{language}"
            "/details.jsonl`（原有转换）；每个表格单元格是"
            "条数/该 run 总条数，比例按请求计。"
        ),
        "",
    ]
    language_audit_rows = []
    speaker_rows = []
    for language in FOCUS:
        for system in ("M0", "PX"):
            selected = [row for row in records if row["language"] == language and row["system"] == system]
            counts = Counter(row["language_category"] for row in selected)
            count = len(selected)
            language_audit_rows.append(
                [
                    language,
                    f"{system}/r1+{system}/r2",
                    count,
                    *[
                        (f"{counts[key]}/{count} ({100 * counts[key] / count:.2f}%)")
                        for key in (
                            "target",
                            "mixed",
                            "english_candidate",
                            "chinese_candidate",
                            "other",
                            "uncertain",
                            "empty",
                        )
                    ],
                ]
            )
            errors = [int(row["hypothesis_speakers"]) - int(row["reference_speakers"]) for row in selected]
            speaker_rows.append(
                (
                    language,
                    f"{system}/r1+{system}/r2",
                    sum(error < 0 for error in errors),
                    sum(error == 0 for error in errors),
                    sum(error > 0 for error in errors),
                    (f"{sum(abs(error) for error in errors) / count:.4f}"),
                    f"{sum(errors) / count:.4f}",
                )
            )
    lines += [
        table(
            ["语言", "来源 run", "N", "目标", "混语言", "英文候选", "中文候选", "其他", "未确定", "空"],
            language_audit_rows,
        ),
        "",
        table(["语言", "来源 run", "少报", "正确", "多报", "MAE", "有符号误差均值"], speaker_rows),
        "",
        "### 失败发生率、时长、DER 贡献与移除",
        "",
        (
            "每个失败独立统计，**不可相加**。『唯一条/h』按两次中任"
            "一次失败的物理 ID 去重；『请求条/h』为 r1+r2 暴"
            "露；『参考说话人 h』是 DER 分母，不是音频时长。所有表"
            "来自 `failure-scopes.csv`，更细的 r1"
            "/r2 也在同表。"
        ),
        "",
    ]
    for language in FOCUS:
        lines += [
            f"#### {language}",
            "",
            table(
                [
                    "来源 run",
                    "类型",
                    "请求条/比例",
                    "请求音频 h",
                    "唯一条/音频 h",
                    "参考说话人 h",
                    "占本语言错误",
                    "移除 DER A/B 与收益",
                ],
                [
                    (
                        row["source_runs"],
                        FAILURE_NAMES[row["failure"]],
                        (f"{row['count']}/{row['total_count']} ({percent(row['fraction'])})"),
                        f"{float(row['audio_duration_s']) / 3600:.4f}",
                        (f"{row['unique_recordings']} / {float(row['unique_audio_duration_s']) / 3600:.4f}"),
                        f"{float(row['reference_speaker_s']) / 3600:.4f}",
                        percent(row["error_share"]),
                        comparison(row["full_der_A"], row["without_flag_der_B"]),
                    )
                    for row in failures
                    if row["language"] == language and row["repeat"] == "pooled"
                ],
            ),
            "",
        ]
    lines += [
        "### M0 → PX 的配对变化",
        "",
        (
            "来源：`M0/r1 ↔ PX/r1`、`M0/r2 ↔ PX"
            "/r2`，按相同录音 ID 匹配；修好=仅 M0 失败，持续"
            "=两者失败，新增=仅 PX 失败。"
        ),
        "",
        table(
            ["语言", "类型", "配对数", "修好", "持续", "新增"],
            [
                (
                    row["language"],
                    FAILURE_NAMES[row["failure"]],
                    row["pairs"],
                    row["fixed"],
                    row["persistent"],
                    row["new"],
                )
                for row in transitions
            ],
        ),
        "",
        "### 逐语言参考/输出重叠比例",
        "",
        (
            "定义=≥2 个不同说话人同时活动的 wall-clock 时"
            "长/≥1 个说话人活动的 wall-clock 时长，不是『"
            "含重叠的 segment 数』；同一 speaker 重叠先"
            "取 union。来源：官方 forced reference"
            " / 原始 hypothesis RTTM，M0/r1+r2"
            "、PX/r1+r2。"
        ),
        "",
        table(
            ["语言", "参考重叠/参考语音", "M0/r1+r2 输出重叠/输出语音", "PX/r1+r2 输出重叠/输出语音"],
            [
                (
                    language,
                    percent(select(official, "M0", language)["ref_overlap_ratio"]),
                    percent(select(official, "M0", language)["hyp_overlap_ratio"]),
                    percent(select(official, "PX", language)["hyp_overlap_ratio"]),
                )
                for language in languages
            ],
        ),
        "",
        "## 4. 反事实上界与排行榜差距",
        "",
        (
            "来源：八组 `official.raw.json` 原始分子"
            "分母 + 本报告 overlap miss 逐区间拆分；消除"
            " overlap miss 仅减 miss，不动 FA/co"
            "nf/分母。去掉 id 同时移除 id 的分子分母，改变了 "
            "benchmark 数据分布，**不是可直接上榜的分数**。"
        ),
        "",
        table(
            [
                "来源 run",
                "消除重叠漏检：A/B/收益",
                "去掉 id：A/B/收益",
                "全量 error_s/den_s",
                "overlap_miss_s",
                "无 id error_s/den_s",
            ],
            [
                (
                    row["source_runs"],
                    comparison(row["full_der_A"], row["no_overlap_miss_der_B"]),
                    comparison(row["full_der_A"], row["without_id_der_B"]),
                    (f"{float(row['full_error_s']):.6f}/{float(row['full_den_s']):.6f}"),
                    f"{float(row['overlap_miss_s']):.6f}",
                    (f"{float(row['without_id_error_s']):.6f}/{float(row['without_id_den_s']):.6f}"),
                )
                for row in counterfactuals
            ],
        ),
        "",
        (
            "排行榜参考值由本任务指定，与输入报告同为官方 c0 含重叠："
            "Nemotron 3 Diarization 19.16%、"
            "DiariZen 24.00%、pyannote Preci"
            "sion-3 24.74%。这里只作固定参考，不查询外网，也"
            "不推测其分项错误。下表 A 是该外部固定 DER，B 为本次"
            "原始/反事实；来源是每行 run，负收益表示仍比对照差。"
        ),
        "",
        table(
            ["来源 run / 情景", "vs Nemotron A=19.16%", "vs DiariZen A=24.00%", "vs Precision-3 A=24.74%"],
            [
                (
                    row["source_runs"] + " / " + label,
                    comparison(0.1916, row[key]),
                    comparison(0.24, row[key]),
                    comparison(0.2474, row[key]),
                )
                for row in counterfactuals
                for label, key in (
                    ("原始", "full_der_A"),
                    ("消除重叠漏检", "no_overlap_miss_der_B"),
                    ("去掉 id", "without_id_der_B"),
                )
            ],
        ),
        "",
        "## 5. 附表：_protocol c0.25、不含重叠",
        "",
        (
            "来源：`scores/{system}/r{1,2}/{la"
            "nguage}/protocol.raw/scores.js"
            "on` → `der.collar0.25_nooverla"
            "p.per_session`；非官方主榜口径，不与上一节 p"
            "ublic DER 混排。miss 全部属于非重叠区域，时间"
            "切分同时排除 collar 与参考 overlap；原始三项"
            "来自已保存 md-eval 分数。"
        ),
        "",
        table(
            ["来源 run", "DER A/B 与收益", "miss", "FA", "conf", "FA 停顿/非停顿"],
            [
                (
                    select(protocol, system)["source_runs"],
                    comparison(select(protocol, system)["baseline_der_A"], select(protocol, system)["error_rate"]),
                    percent(select(protocol, system)["miss_rate"]),
                    percent(select(protocol, system)["fa_rate"]),
                    percent(select(protocol, system)["conf_rate"]),
                    percent(select(protocol, system)["fa_pause_rate"])
                    + " / "
                    + percent(select(protocol, system)["fa_not_pause_rate"]),
                )
                for system in SYSTEMS
            ],
        ),
        "",
        table(
            ["语言", *SYSTEMS],
            [
                (
                    language,
                    *[
                        (
                            f"{system}"
                            "/r1+r2："
                            f"{comparison_row(select(protocol, system, language))}"
                            " ("
                            f"{percent(select(protocol, system, language)['miss_rate'])}"
                            "/"
                            f"{percent(select(protocol, system, language)['fa_rate'])}"
                            "/"
                            f"{percent(select(protocol, system, language)['conf_rate'])}"
                            ")"
                        )
                        for system in SYSTEMS
                    ],
                )
                for language in languages
            ],
        ),
        "",
        table(
            ["重叠档", "来源 run", "DER A/B 与收益", "miss", "FA 停顿/非停顿", "conf"],
            [
                (
                    bucket,
                    select(protocol, system, bucket=bucket)["source_runs"],
                    comparison(
                        select(protocol, system, bucket=bucket)["baseline_der_A"],
                        select(protocol, system, bucket=bucket)["error_rate"],
                    ),
                    percent(select(protocol, system, bucket=bucket)["miss_rate"]),
                    percent(select(protocol, system, bucket=bucket)["fa_pause_rate"])
                    + " / "
                    + percent(select(protocol, system, bucket=bucket)["fa_not_pause_rate"]),
                    percent(select(protocol, system, bucket=bucket)["conf_rate"]),
                )
                for bucket in ("low", "medium", "high")
                for system in SYSTEMS
            ],
        ),
        "",
        (
            "逐语言×low/medium/high 的全部拆分在 `sc"
            "opes.csv`，`protocol=protocol_c"
            "025_nooverlap`；原始每条分数在 `protoc"
            "ol-per-recording.csv`。"
        ),
        "",
        "## 6. 典型样本：仅原始输出首尾片段",
        "",
        (
            "每语言选 M0/r1 三条，优先非目标语言/循环/截断/提前"
            "结束，再按 DER 错误率排序；同时给对应 PX/r1。只贴"
            "原始模型输出开头与结尾各至多 180 字符，不贴完整参考。来"
            "源是各 run 的 `runs/{system}/r1/w*"
            "/decode/details.raw.jsonl`，ID "
            "可回查 CSV。"
        ),
        "",
    ]
    for language in FOCUS:
        lines += [f"### {language}", ""]
        for example in [row for row in examples if row["language"] == language]:
            lines += [
                (
                    "- `"
                    f"{example['run']}"
                    "` / `"
                    f"{example['id']}"
                    "`：标记 "
                    f"{','.join(example['flags']) or 'none'}"
                    "；语言 "
                    f"{example['language_category']}"
                    "；词数比 "
                    f"{example['word_ratio']:.4f}"
                    "。"
                ),
                "  - 开头：`" + example["head"].replace("`", "'").replace("\n", " ") + "`",
                "  - 结尾：`" + example["tail"].replace("`", "'").replace("\n", " ") + "`",
                "",
            ]
    lines += [
        "## 7. 文件与复现",
        "",
        (
            "- `data/per-recording.csv`：113"
            "04 条官方原始分子分母、拆分、speaker count、"
            "重叠、来源；所有 DER 同时保留同录音同 repeat B"
            "0 的 A 和当前 B、收益。"
        ),
        ("- `data/protocol-per-recording.csv`：11304 条 c0.25 不含重叠的原始三项和时间拆分。"),
        ("- `data/failure-per-recording.csv`：M0/PX、两次、五语言每条输出语言比例、失败标记和 speaker count。"),
        ("- `data/scopes.csv`：Overall / 21 语言 / 3 重叠档 / language×bucket，r1/r2/pooled，全部秒数、分母与比例。"),
        ("- `data/failure-scopes.csv`：失败率、唯一条数与时长、错误贡献、移除后的 A/B/收益。"),
        (
            "- `data/paired-transitions.csv"
            "`、`data/counterfactuals.csv`、`"
            "data/examples.json`、`data/prov"
            "enance.json`：配对变化、反事实、输出摘录与校验来"
            "源。"
        ),
        ("- `cpu-tests.log`：纯合成 CPU 回归测试；`analysis.log`：逐 run 覆盖和失败关闭日志。"),
        "",
        "```sh",
        ("CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 \\"),
        ("  nice -n 19 .venv/bin/python -m scripts.dais2_inference.failure_analysis \\"),
        ("  --root INPUT --manifests MANIFESTS --inventories INVENTORIES --output OUTPUT/data"),
        "```",
        "",
    ]
    args.output.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
