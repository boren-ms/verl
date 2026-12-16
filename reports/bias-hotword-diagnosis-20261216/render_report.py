"""从小型审计证据生成中文报告；不访问 Azure、不重评分、不加载模型。"""

import gzip
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(name):
    if name.endswith(".gz"):
        with gzip.open(ROOT / name, "rt") as stream:
            return json.load(stream)
    return json.loads((ROOT / name).read_text())


def pct(numerator, denominator):
    return f"{100 * numerator / denominator:.1f}%" if denominator else "—"


def rate_change(before, after, denominator):
    gain = 100 * (1 - after / before) if before else 0
    return f"{100 * before / denominator:.2f} → {100 * after / denominator:.2f}（收益 {gain:+.1f}%）"


def cell(value):
    if value is None or value == "":
        return "—"
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(headers, rows):
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for header in headers) + " |"]
        + ["| " + " | ".join(cell(value) for value in row) + " |" for row in rows]
    )


def sorted_bins(values):
    return sorted(
        values,
        key=lambda value: (
            not bool(re.match(r"\d", value)),
            int(re.match(r"\d+", value)[0]) if re.match(r"\d", value) else value,
        ),
    )


def bin_table(bins):
    rows = []
    for key in sorted_bins(bins):
        values = bins[key]
        total, fixed = values["entities"], values.get("fixed", 0)
        rows.append(
            [
                key,
                total,
                fixed,
                total - fixed,
                pct(fixed, total),
                values.get("recordings", "—"),
                values.get("unique_entities", "—"),
            ]
        )
    return table(["分桶", "A错且有词", "修复", "仍错", "修复率", "录音数", "不同实体写法数"], rows)


def main():
    summary = load("summary.json")
    original = {label: load(f"official-result-{label.lower()}.json")["summary"] for label in ("B1", "B2", "B3")}
    audit = load("official-prompt-audit-b2.json")["stats"]["eer"]
    main_stats = summary["B2"]
    extended = main_stats["extended"]
    events = load("B2-events.json.gz")
    report = []

    def add(text):
        report.append(text.strip())

    add("# bias 热词解码诊断：覆盖、利用与新增错误（2026-12-16）")
    add("""
## 一句话结论

**覆盖不足已经确认，现有离线结果不足以把无净收益归因于模型完全不利用 bias：B2 仅覆盖 A 的 62/736 次实体错误（8.42%），却修好其中 34/62（54.84%）；净退化来自 64 次新增错误抵消 48 次修复，其中 35 次匹配 prompt 内另一个词，但这只是带偏候选，不能由离线数据认定全部是 bias 的因果损害。**

“去掉 H2 原文抵消收益”仍是待检验解释，不能直接确认：有明确 A H2 正确写法支持、且未落入错词匹配类的新增错只有 6 次；其余未覆盖实体还混有历史轨迹变化、评分边界差异和解码差异。下面给出严格可加总的观察分解，而不是伪造不可识别的因果分解。
""")
    add("## 1. 数据、评分与归因边界")
    add("""
- A 固定为 `enus-display-v3-s1826-20261204` 的 v3 s1826 generated text H2 原输出，不重新解码；注意 gramma 旧脚本里的 `A` 是另一个 no-context 条件，本分析只复用其中的对齐函数和 **`v3-events`**，没有误用其 `A-events`。
- B1/B2/B3 分别是 `bias-hotword-{b1,b2,b3}-v3-20261215/val_data_gen/0.jsonl`，均在 `az://orngwus2cresco/data/boren/outputs/v2611_eval/` 下；官方原件在同根目录 `bias-hotword-decode-20261215/analysis/official-{A,B1,B2,B3}.json.gz`。
- 主分析五集 125 条录音、3889 段、8584 次参考实体出现；每次出现按 `(dataset, recording, entity_index)` 配对，不将同名的多次出现合并。A/B 文件的录音顺序不同，必须按 ID 重排；已断言 ID 集合、音频分段、实体数及逐录音官方错误数一致。
- 冻结 SpeechInsight 2.28.4 `GetMetrics --nondisfluency -l en-us`，二进制 SHA256 `329cce87466c14b8d97a5bc05d665ebb36080601ac6057617b65aa260d3ad920`。完整录音错误数直接复用官方原件；逐段、候选词与 reference-self 的规范化在远程 CPU 用同一二进制完成。所有错误率收益统一为 `1 - B/A`，A 始终为现有 text H2。
- 当前段以 **A 的固定参考实体到音频分段的映射**为主，查询 B 的该段 `asr_detail.previous_contexts`，不是从参考或 A 历史虚构 prompt。删除实体通过相邻锚点定位，单列不确定性；B2 有 44/8584 次映射不确定，4 次 A/B 段归属不同；覆盖数按 B 段归属重算仍为 62，排除不确定映射则覆盖 58。
- 严格覆盖：某条实际表项的一个完整 alias 经冻结评分器规范化后等于完整 canonical 实体；同时报告“完整实体短语作为较长表项的连续子串”和表项原文与 canonical 字符串的逐字匹配（忽略大小写、不再规范化表项）。宽松覆盖只要求至少一个非停用内容词交集，**不能**解释为完整实体正确写法已存在。大小写、别名、数字和 `Dr.` 等按上述口径分别处理，绝不跨多个分散表项拼接成严格覆盖。
- `A错→B对` 是官方 EER 修复；“词在表中”与“输出变成表里的词”都是观察，不自动等于因果利用或因果带偏。类型分桶为本次对被覆盖错误实体做的人工粗分类，规则在 `entity-types.json`，不是原数据完整的 NER 类型标注。
""")
    headline = []
    for label in original:
        macro, micro = original[label]["macro"], original[label]["micro"]
        low, high = macro["ci95"]["gain"]
        headline.append(
            [
                label,
                f"{macro['A']:.2f} → {macro['B']:.2f}（收益 {100 * macro['gain']:+.1f}%）",
                f"[{100 * low:+.1f}%, {100 * high:+.1f}%]",
                f"{micro['A']:.2f} → {micro['B']:.2f}（收益 {100 * micro['gain']:+.1f}%）",
                f"736 → {summary[label]['total']['B_errors']} / 8584",
            ]
        )
    add(table(["条件", "五集等权 EER", "等权收益95% CI", "实体加权 EER", "实体错误原数"], headline))
    add(
        "CI 复用官方报告：按录音、按数据集分层的 A/B 配对 bootstrap 2000 次、seed 0；不覆盖重复推理方差，也不为这里的小分桶提供因果显著性。B2 实体加权收益 CI 为 [−5.74%, +1.18%]。"
    )
    dataset_rows = []
    for dataset, values in main_stats["per_dataset"].items():
        dataset_rows.append(
            [
                dataset,
                values["entities"],
                f"{values['A_errors']} → {values['B_errors']}",
                rate_change(values["A_errors"], values["B_errors"], values["entities"]),
                values["fixed"],
                values["new"],
            ]
        )
    add(table(["数据集", "参考实体数", "A→B2错误数", "EER", "修复", "新增错"], dataset_rows))
    add(
        "等权与实体加权不同向并不矛盾：`product` 只含 177 个实体，却在等权中占 1/5，其错误 −5 拉低宏平均；实体很多的 `banking +11`、`medical +10` 则决定加权退化，合计 `−5 +11 +10 = +16`，`shiproom/meetings` 错误总数不变但内部有修复和新增。"
    )
    add("## 2. prompt 够不够：实际覆盖与 54/161 的精确对账")
    coverage_rows = []
    for label, field in (
        ("官方规范化、完整表项严格匹配", "strict"),
        ("官方规范化、完整连续短语", "phrase_strict"),
        ("canonical与实际表项逐字相等（忽略大小写、不规范化表项）", "raw_canonical_entry"),
        ("宽松内容词交集", "loose"),
    ):
        values = extended[field]["covered"]
        covered = values["A_errors"]
        coverage_rows.append(
            [
                label,
                covered,
                pct(covered, 736),
                values["fixed"],
                covered - values["fixed"],
                pct(values["fixed"], covered),
            ]
        )
    add(table(["口径", "A错且覆盖", "占全部736错", "B2修复", "仍错", "覆盖后修复率"], coverage_rows))
    replay = main_stats["replay"]
    opportunities = extended["historical_opportunities"]
    add(f"""
对账不是 `62` 与 `54` 直接相减：

1. `736` 是全部 A 错误出现；`161` 是其中“相同正确实体在更早参考段出现过”的**历史 oracle 机会**，只占 21.88%。旧模拟的 `54/161` 不是 `54/736`，也不是实际解码收益。
2. 用 A 自己生成的历史重放 R4，得到严格覆盖总数 **{replay["重放A覆盖总数"]}**；其中有历史 oracle 支持的恰好 **{replay["重放A覆盖历史oracle"]}/161**，精确复现旧报告的 `54/161`。余下 11 次的完整写法可来自历史片段、别名或较大实体，参考历史未标注同一个完整实体，因此不在 161 的分母内。
3. B2 实际使用自己的生成历史，严格覆盖总数 **{replay["实际覆盖总数"]}**：历史 oracle 子集变成 **{replay["实际覆盖历史oracle"]}/161**，另有 **{replay["实际覆盖但无历史oracle"]}** 次无该 oracle 支持。相对 A-history 重放 **新得 {replay["实际新得覆盖"]}、丢失 {replay["实际丢失覆盖"]}，65 + 2 − 5 = 62**，是轨迹变化而非统计矛盾。
4. 旧宽松机会分母为 `{opportunities["prior_oracle_loose"]}`；实际 B2 在该机会集合内宽松覆盖 `{opportunities["loose_in_prior_oracle"]}/{opportunities["prior_oracle_loose"]}`，全部 A 错误的宽松覆盖是 166/736。旧 generated 严格机会分母为 `{opportunities["prior_generated"]}`，实际覆盖 `{opportunities["strict_in_prior_generated"]}/{opportunities["prior_generated"]}`，应与旧 `52/73` 在同口径下比较。
5. 实际 B2 的 EER 段最大完整输入 **{audit["max_full_prompt_tokens"]} token**、热词块 **{audit["max_context_tokens"]} token**，丢词/截断触发段 **{audit["any_drop_segments"]}**、丢段 **{audit["missing_segments"]}**、错误 **{audit["errors"]}**；没有 4096/8192 截断可以解释这次覆盖损失。旧模拟的预算保护差异在这一组没有实际触发。

因此，674/736（91.58%）的旧错误根本没有完整正确表项可直接借用。若固定实际 prompt 与分段、只允许直接修复已覆盖错误，连理想全修复也只有 62 次：EER {rate_change(736, 674, 8584)}（736 → 674）；这不是允许轨迹变化后的全局理论上限。

宽松口径特别说明：本报告直接检查实际表项中的内容词；旧模拟会先筛选“整个表项可在全录音参考找到”，再取内容词。因此旧 `159/283` 的宽松覆盖与这里的宽松计数还存在这一筛选差异，不能把宽松差值全部归于轨迹；严格 `54/161` 不受此差异影响，已精确对账。
""")
    add("## 3. 模型用没用：有词后的 34 次修复与 28 次持续错误")
    add("""
B2 对严格覆盖的 62 次 A 错误，官方评分 **修复 34、仍错 28**。28 次中，**24 次与 A 的归一化对齐输出相同、3 次输出为空、1 次改成另一个拼写**；唯一换错拼写的是 `Adina: avina → avena`。

这使“总分不涨就证明模型完全不利用热词”的判断缺乏依据，但也不是一项证明有 biasing 能力的随机对照：覆盖发生在模型已能从自身历史产生相关写法的条件下，实体难度和历史质量存在选择偏差；理论上修复也可能部分来自与 bias 无关的解码差异。尤其不能把 28 次全部叫作“不会拼或忽略 bias”。
""")
    caveats = extended["scoring_caveats"]
    add(
        f"其中 **{caveats['still_wrong_but_contains_correct_phrase']} 次仍错的对齐输出已经包含完整正确短语**，如 `so uveitis`、`so Matt`、`so Doctor Rogers`、`how many sociopaths`、`and Carlos`、`and doctor`、`so pain`；另 **{caveats['still_wrong_spacing_only']} 次仅为空格差异** `Health Professional Radio → healthprofessionalradio`。这是官方实体跨度/附加普通词/拼写格式层面的错误，不是单纯缺少正确词。被覆盖错误中 A 已含正确短语的有 {caveats['baseline_already_contains_reference']} 次，其中 {caveats['fixed_but_A_already_contained_phrase']} 次随后被修复；计数仍完全保留官方标准，不擅自改分。"
    )
    add("### 3.1 条件分桶（仅 A错且实际有完整正确表项）")
    for field, title in (
        ("prompt_terms", "词表长度（条目数，alias 合为一条）"),
        ("position", "正确词的实际表内位置（1-based，靠前通常较新）"),
        ("age_segments_alias", "对应表项的完整 alias 族最近一次历史距离（段）"),
        ("prior_count_alias", "对应表项的完整 alias 族历史出现次数"),
        ("entity_type", "人工实体类型"),
        ("dataset", "数据集"),
    ):
        add("#### " + title)
        add(bin_table(extended["bins"]["strict"][field]))
    add("""
**没有“表越长越不用”的单调证据**：21–50、51–100、101–200、201–400、401–1000 条的修复分别为 7/14、12/22、9/14、5/6、1/2；0–20 条反而为 0/4。位置前 10 为 6/19，11–25 为 15/21，也不是简单越前越好。样本很小，且长度、录音、实体种类和出现次数混杂，不能据此认定长表有益或做最优 cap。

主表的历史距离/次数按命中表项的完整 alias 族追溯，避免把 `Dr. Schlegel` 与 `doctor schlegel` 当成无关词；同一历史位置命中多个 alias 只计一次。事件文件也保留只匹配 canonical 的 `age_segments/prior_count`，其 9 次零出现/距离未知主要来自别名，不等于 prompt 泄漏；仍未知的情形不强行猜测。类型也是描述性粗分，不是“某类才有能力”的检验。
""")
    add("### 3.2 逐出现证据：全部 62 次 B2 严格覆盖的 A 错误")
    add(
        "A/B 输出是官方 `EntityAlignment.RecoToken`，`∅` 表示空；prompt 列保留实际原文及 alias；距离为对应表项完整 alias 族最近一次历史出现到当前段的段数。录音 ID 展示前 8 位，`段/实体` 均 0-based，完整 ID、原始整段输出和完整 prompt 见压缩事件与 `raw-examples.json.gz`。"
    )
    example_rows = []
    for event in events:
        if not event["A_error"] or not event["strict"]:
            continue
        example_rows.append(
            [
                event["recording"][:8] + f" / {event['segment']}:{event['entity_index']}",
                event["reference"],
                event["A_hypothesis"] or "∅",
                event["B_hypothesis"] or "∅",
                event["prompt_spelling"],
                event["position"],
                event["age_segments_alias"],
                event["prompt_terms"],
                event["failure_kind"],
            ]
        )
    add(
        table(
            ["录音 / 段:实体", "参考实体", "A输出", "B2输出", "prompt实际写法", "位置", "距当前段", "表长", "结果"],
            example_rows,
        )
    )
    add("## 4. 新增错误：不是简单的“没利用正确词”")
    categories = extended["new_error_categories"]
    add(
        f"A 对、B2 错共 **64 次**：正确完整写法在 prompt 中仍错 **{categories['correct_in_prompt']}** 次；不在 prompt 中 **{categories['correct_absent']}** 次。另有 **{categories['lure']}** 次的输出严格等于 prompt 另一词的规范化形式，其中 **{categories['lure_and_correct_present']}** 次同时有正确词，三类有交集，不能直接相加。唯一“有正确词还新增错”为 `Venky → Once`，它也落入错词匹配候选，可能受对齐或解码差异影响，不能只靠词表命中认定误抄。"
    )
    add(
        f"35 个错词匹配候选中，{categories['lure_repeats_same_entity_previous_error']} 次复现 B2 更早同一参考实体的相同错误输出，支持“错误历史可能自我强化”的机制；其中 {categories['lure_morphology_only']} 次只是紧凑字母串的复数/所有格差异，如 `Kegels → Kegel`、`Wells Fargo's → Wells Fargo`。`tendonitis → tendinitis` 等也提醒：官方严格实体错误不全等同于语义错误。以下是全部候选，不把 35 当作已证明的因果损害。"
    )
    lure_rows = [
        [
            event["recording"][:8] + f" / {event['segment']}:{event['entity_index']}",
            event["reference"],
            event["A_hypothesis"],
            event["B_hypothesis"],
            event["lure_spelling"],
            event["prompt_terms"],
            event["lure_prior_same_entity_wrong"],
        ]
        for event in events
        if not event["A_error"] and event["B_error"] and event["lure"]
    ]
    add(table(["录音 / 段:实体", "参考", "A输出", "B2输出", "prompt错误候选", "表长", "更早同实体同错次数"], lure_rows))
    add("## 5. 无词对照与删除增加")
    rows = []
    for title, field in (("严格完整表项", "strict"), ("完整连续短语", "phrase_strict"), ("宽松内容词", "loose")):
        for covered, name in ((True, "有词"), (False, "无词")):
            values = extended[field]["covered" if covered else "uncovered"]
            rows.append(
                [
                    title + " / " + name,
                    values["entities"],
                    f"{values['A_errors']} → {values['B_errors']}",
                    rate_change(values["A_errors"], values["B_errors"], values["entities"]),
                    values["fixed"],
                    values["new"],
                ]
            )
    add(table(["条件", "参考实体出现", "错误原数", "子集 EER", "修复", "新增错"], rows))
    first = extended["no_prompt_first_segment"]
    add(
        f"**无词组不是一个已经识别出‘只受去掉 H2 影响’的对照。** 无词组同时发生修复 14、新增错 63，仍可能混有历史分叉、批处理/推理差异和全录音评分对齐。内部检查显示：两组首段 base prompt、音频和空历史相同，125 条中原始首段输出有 **{extended['first_segment_output_differences']} 条不同**；但归属首段的实体 **{first['A_errors']} → {first['B_errors']}**，修复 {first['fixed']}、新增错 {first['new']}，所以这个检查只证明有表面输出扰动，**不能**据此声称已测得非零实体错误推理方差。要隔离 H2 的因果损失和实体级解码差异，仍需空历史及同环境 A 重放对照。首段差异全文在 `B2-first-segment-differences.json`。"
    )
    supported = extended["history_h2_uncovered"]
    add(
        f"无完整正确短语、但 A 最近两段含该正确实体的更窄子集有 {supported['entities']} 次出现：错误 {supported['A_errors']} → {supported['B_errors']}，EER {rate_change(supported['A_errors'], supported['B_errors'], supported['entities'])}，修复 {supported['fixed']}、新增 {supported['new']}；8 次新增中的 2 次也匹配 prompt 错词，因此独占分解只把其余 6 次列为 H2 损失候选。反过来，H2 的语法/共指帮助未必包含实体原词，故这个窄条件不是所有真实 H2 损失的上界或下界。"
    )
    deletions = extended["deletion_transitions"]
    add(
        f"### 5.1 删除 +82 的具体位置\n\n官方完整录音词级删除 **{deletions['A_total']} → {deletions['B_total']}（+82）**，不是“新增 82 次删除”：按同一参考 token 配对，**新删 {deletions['new']}、恢复 {deletions['recovered']}，175 − 93 = 82**。参考规范化后的 token 均成功映射，没有未映射删除；这些是词 token，不是实体出现数。"
    )
    for field, title in (
        ("dataset", "按数据集"),
        ("entity", "实体词/普通词"),
        ("boundary", "段内位置"),
        ("prompt_terms", "实际 B2 表长"),
    ):
        add("#### " + title)
        values = main_stats["deletion"][field]
        new_values = extended["new_deletion_breakdowns"][field]
        rows = []
        for key in sorted_bins(values):
            counts, changed = values[key], new_values.get(key, {})
            before, after = counts.get("A", 0), counts.get("B2", 0)
            display = {"True": "实体词", "False": "普通词"}.get(key, key)
            rows.append(
                [
                    display,
                    before,
                    after,
                    f"{after - before:+d}",
                    changed.get("new", 0),
                    changed.get("recovered", 0),
                    extended["segment_counts_by_length"].get(key, "—") if field == "prompt_terms" else "—",
                ]
            )
        add(table(["分桶", "A删除", "B2删除", "净变化", "新删", "恢复", "该表长总段数"], rows))
    add(
        "删除净增 **普通词 +86、实体词 −4**；`shiproom +40` 占总净增 48.8%；段中 +66 占 80.5%，段首 +10、段尾 +6。段首/尾指按 A 参考对齐所属段的前/后 5 个参考词，短段先归段首；这是词边界近似，不是带时间戳强制对齐。201–400 条表长净增 +31，但未做音频难度/段长/录音控制，不能将相关性写成长 prompt 导致删除；本组也没有任何实际截断。实体 EER 退化不能用“实体删除更多”来解释，因为实体 token 删除反而减少。"
    )
    add("## 6. A → B2 的严格可加总分解，以及能下到哪一级结论")
    counts = main_stats["transitions"]
    residual = counts.get("其他无词新增错", 0) + counts.get("有正确词仍新增错", 0) - counts.get("无词修复", 0)
    decomposition = [
        ["有正确热词且修复（观察收益）", "−34", "+4.62%", "34/48 次修复 = 70.8%", "不能排除解码差异带来的部分修复"],
        [
            "输出匹配另一个 prompt 词（带偏候选）",
            "+35",
            "−4.76%",
            "35/64 次新增错 = 54.7%",
            "包括形态差异；无去 bias 对照，因果数未知",
        ],
        [
            "正确词缺失但 A H2 有支持（去原文损失候选）",
            "+6",
            "−0.82%",
            "6/64 次新增错 = 9.4%",
            "与上行互斥；不代表所有真正的 H2 因果损失",
        ],
        [
            "其他/解码差异/评分边界（净）",
            f"+{residual}",
            "−1.22%",
            "23 次其他新增错 −14 次无词修复",
            "剩余项，不可进一步因果命名",
        ],
        ["合计", "+16", "−2.17%", "736 → 752 / 8584", "EER 8.57 → 8.76（收益 −2.2%）"],
    ]
    add(table(["互斥账目", "实体错误变化", "折合相对A的净收益", "原数/占比", "归因限制"], decomposition))
    add("""
算式：`752 = 736 −34 +35 +6 +(23−14)`，也等于 `736 −48 +64`。正确词还在表里的新增错 1 次已放入 35 个错词匹配候选，不重复扣减。

- **覆盖不足：已验证。** 只有 8.42% 旧错误有完整正确表项；即使把 28 次未修复全修好，固定 prompt 的收益也有限。
- **模型完全不利用：不受数据支持，但“因果 biasing 能力已被证明”也说过头。** 34/62 的修复率很可观，长表/靠后词也有修复；然而这不是词表开关的同输入对照，仍需 oracle/空历史实测。
- **去掉 H2 是主因：尚未验证。** 强候选 6 次小于 35 次错词匹配候选，而首段空历史也有输出变化。能确认的是新增错误抵消收益；优先怀疑覆盖、错误历史强化和协议/解码差异，不能凭本次分组把 +16 全归罪于去 H2。

这张表是“按可观察证据分箱”的精确恒等式，不是四个处理效应的点估计。严格因果的热词收益、带偏损害和 H2 损失在现有四组 free-running 轨迹中**不可单独识别**；若要求把它们当作已识别的百分比，离线数据不足。
""")
    add("## 7. 验证模型 biasing 能力：GPU 方案（只写方案，本次未运行）")
    add("""
先冻结 v3 s1826 权重、原 union7/音频分段/基准 prompt、采样/stop/seed、batch 组织及 SpeechInsight 版本；保持原 8192 上限，逐段保留完整实际 prompt 并审计 4096/8192。**第一轮使用冻结的 A H2 文本和冻结的 B2 R4 词表**，不让新输出改变下一段输入，否则又会混入历史反馈。Oracle 来自参考，是诊断能力上界，不是可部署方案，需显式标记参考/未来信息泄漏。
""")
    add(
        table(
            ["组", "输入", "关键比较与解释", "预计GPU时"],
            [
                ["N", "无 H2、无词表", "N vs A：隔离去 H2，须配相同执行环境的 A 重复对照", "2–3"],
                [
                    "Oseg",
                    "无 H2 + 当前段参考实体 oracle 词表",
                    "Oseg vs N：正确短名单在同一音频上是否真能驱动修复",
                    "2–3",
                ],
                [
                    "Orec",
                    "无 H2 + 整条录音参考实体去重表",
                    "Orec vs Oseg：相关词浓度/表长/未来实体干扰；含未来信息",
                    "2–3",
                ],
                [
                    "H2+Oseg",
                    "冻结 A H2 原文 + 当前段 oracle",
                    "对 A：保留原文后的纯附加热词收益；对 Oseg：原文的互补价值",
                    "2–3",
                ],
                [
                    "H2+R4",
                    "冻结 A H2 原文 + 冻结实际 B2 词表",
                    "对冻结 B2 输入重放：检验恢复原文能否保留收益并减少新增错",
                    "2–3",
                ],
                [
                    "可选等长干扰词",
                    "无 H2 + 与 Oseg 等长但不含当前实体的词表",
                    "排除仅由输入长度/通用 priming 导致的改善",
                    "另2–3",
                ],
                [
                    "建议 A 同环境重复",
                    "原 text H2 输入完全重放",
                    "估计 batching/内核/推理方差，首段已有变化证据",
                    "另2–3",
                ],
            ],
        )
    )
    add("""
预算依据：既有 B2 在 8 GPU 的 union7 5394 段作业消耗 **2.018 GPU时**；以每个新增全量条件 **2–3 GPU时**（含加载与词表余量）估计，五个必需新条件 **10–15 GPU时**，加等长干扰对照 **12–18 GPU时**，再加同环境 A 重复 **14–21 GPU时**。这是 GPU 数乘墙钟，**不是**每组墙钟 2–3 小时；8 GPU 时单组约 15–23 分钟。若做 3 次重复或增加 v2d_eurs/上游 Step40，按新增条件和重复数再乘，不暗中启动。

先可选 100–200 段 CPU 选定的探针，每条件预留 0.3–0.6 GPU时（小样本会受模型加载支配），包括 `ADHD/MRI`、人名持续错、错历史强化、实体已在输出但被评分跨度污染的例子。探针须同时含普通随机段，不能只报 62 次已知困难例子的结果；最终结论仍以全五集和录音配对 CI 为准。

预算优先级：仅检验 bias 能力可先做 N/Oseg 两组，全量 4–6 GPU时；若要给 H2 损失下因果结论，同执行环境的 A 重放就不是可省项，五个新条件加 A 共 12–18 GPU时；再加等长干扰对照为 14–21 GPU时。

判读标准：

1. `Oseg` 显著优于 `N`，且相同音频/冻结输入下的目标实体修复而非普通词碰巧变化：支持模型本来有可调用的 biasing 能力，动态 R4 的主要问题转为覆盖和错误词表。
2. `Oseg` 无收益而 `H2+Oseg` 显著优于 A：支持需要原文语境才能用好短词表，不是简单“词少一点就能修”。
3. oracle 两种输入均无稳定收益：不能再预设 v3 有当前指令格式下的有效 biasing；可再对共享上游 Step40 做相同 oracle 探针（另预算），区分 RL 后遗忘/协议不匹配与上游本来就没学会。
4. `H2+R4` 减少新增错、同时保留有词修复：才可把“去掉原文损失抵消收益”升级为实验支持的结论。要检验表长/位置本身，再冻结同一 oracle 集合，仅随机化顺序或加入受控干扰词，不能继续用不同录音的分桶代替干预。

当前段 oracle 从参考标注按音频段分配；44 次边界/删除定位不确定实体需人工复核，或同时给排除/两侧纳入的敏感性结果。保留实体原文和规范化 alias，禁止把参考整段句子混入所谓词表。整录音 oracle 去重且明确排序，所有截断/丢词要逐段可追溯。
""")
    add("## 8. 训练时见过这个 bias 格式吗？")
    training = load("training-audit.json")
    rows = []
    for label in ("v3", "v2d_eurs"):
        values = training[label]
        rows.append(
            [
                label,
                values["source_rows_per_epoch"],
                values["epochs"],
                values["expected_steps"],
                values["context"]["mode"],
                values["context"]["max_history"],
                values["context"]["training_source"],
                "0 / 配置生成的训练输入 = 0%",
            ]
        )
    add(
        table(
            [
                "训练配方",
                "每epoch源样本预算",
                "配置epoch",
                "配置总步数",
                "context mode",
                "history",
                "training_source",
                "该格式比例（配置级）",
            ],
            rows,
        )
    )
    add("""
静态追溯 `gspo_base`、v3 和 `v2d_eurs → v2d → v2a` 的 defaults，所有训练 source 都经过 `add_task_info` 重新构造 `prompt`，仅为 `verb`/`display`；`data/prompts.py:get_task_prompt` 没有 `Pay extra attention to the following phrases/words` 字面量。动态历史明确为 **generated text H2**，不是 bias；这个字面格式出现在 `agentic/context_prompt.py` 的 bias 分支、相关测试和说明中，不代表训练时用过该分支。`training-audit.json` 保存逐 source 配额、manifest URI、继承配置和文件 SHA256，`training_audit.py` 可复算。

因此，**能支持的是当前可追溯 RL 配方中显式构造该 bias 指令的比例为 0%**。v3 s1826 对应 1826×128=233728 个完整训练 batch 行；v2d_eurs 在本讨论使用 step1400，而配方全程为 2734 步，不把全程预算冒充 step1400 已经见过的样本。此处是静态构造路径审计，不是逐条重新扫描全部 rollout 训练日志的经验频率，也不是整个模型生命期的训练比例。

两条配方指向同一上游 `40_merged/qwen_hf` 初始化（`fast-llm-2611-qwen3-5-9b-...-40steps-bv-notxt-lid`）。本仓库/现有证据没有该上游完整 SFT 的抽样混合表和 prompt 计数，**上游 SFT/预训练中该格式的比例未知**；不能把 RL 的 0% 扩大为“模型从没见过 bias”。也不能因为存在 bias 渲染器就宣称模型本来已学会；第 7 节的同输入 oracle 对照才检验可用能力。
""")
    add("## 9. B1 / B3 附表")
    rows = []
    for label in ("B1", "B2", "B3"):
        values = summary[label]
        cover = values["extended"]["strict"]["covered"]
        loose = values["extended"]["loose"]["covered"]
        rows.append(
            [
                label,
                cover["A_errors"],
                f"{cover['fixed']}/{cover['A_errors']} = {pct(cover['fixed'], cover['A_errors'])}",
                cover["A_errors"] - cover["fixed"],
                loose["A_errors"],
                values["total"]["fixed"],
                values["total"]["new"],
                values["total"]["B_errors"],
            ]
        )
    add(
        table(["条件", "严格覆盖旧错", "覆盖后修复率", "仍错", "宽松覆盖旧错", "总修复", "总新增错", "B错误总数"], rows)
    )
    for label in ("B1", "B3"):
        add("### " + label + " 的互斥转移")
        add(table(["分类", "次数"], [[key, value] for key, value in summary[label]["transitions"].items()]))
        add(
            f"{label} 的完整短语子串口径覆盖 {summary[label]['extended']['phrase_strict']['covered']['A_errors']} 次旧错；严格独立表项口径见上表。各条件分桶的分母由各自实际 prompt 决定，不跨组当作相同条件样本比较。"
        )
        for field, title in (
            ("prompt_terms", "词表长度"),
            ("position", "位置"),
            ("age_segments_alias", "历史距离（alias族）"),
            ("prior_count_alias", "历史次数（alias族）"),
            ("entity_type", "类型"),
            ("dataset", "数据集"),
        ):
            add("#### " + label + " / " + title)
            add(bin_table(summary[label]["extended"]["bins"]["strict"][field]))
    add("## 10. 资源、验证与证据索引")
    add("""
- 开工执行 `zsh -ic bls`；使用已 Running 的 `remax-segcf-a1-n1-critical`，当时 load 12.82/128 CPU、可用内存约 1.49 TB。没有创建/恢复/暂停任何 pool，没有修改训练任务或其工作区。
- 重计算和原始 Azure 数据读写全部放远程 `/tmp/bias-hotword-diagnosis-20261216`，`nice 19`、`ionice -c 3`、`taskset -c 120`、单线程 .NET/BLAS、`CUDA_VISIBLE_DEVICES=`。最多一个评分进程，一核 CPU；官方评分器峰值观测约 9 GB RSS。没有 GPU 解码，也没有加载 ASR 权重。
- 代码经 `BRIX_AVAILABLE_CLUSTERS=prod-westus2-cw-6 bpush --wait=false` 仅发布快照，再在远程 `git fetch` + `git show`/`git archive` 提取到 `/tmp`；未 checkout/reset 远程训练源码，远程 HEAD 保持 `811721a3dcf6e3fc1d446d35240b965546be3832`。本机仅编排、回收小型审计证据和生成报告，没有下载原始 270 行 ASR 输出或重算全量评分。
- `diagnose.py`：125录音/3889段/8584实体、A=736、各组逐录音 EER、ID 与音频分段一致性、转移恒等式均用断言验证。`test_diagnosis.py`：`NE`/`PName` 参考标签、alias 位置、含逗号表项、完整短语/子词/跨条目、分桶及带偏分类优先级的 8 项 CPU 单元测试；结果见 `unit-tests.log`。
- `summary.json`：主表与所有分桶原数；`B?-events.json.gz`：逐实体出现审计；`B?-segments.json.gz`：逐段表长；`B?-deletions.json.gz` 与 `B?-new-deletions.json.gz`：词级删除和转移；`raw-examples.json.gz`：覆盖旧错的原始整段和完整实际 prompt；`B?-first-segment-differences.json`：首段相同输入的输出差异。
- `input-hashes.json`：四组远程原始输出 SHA256；`provenance.json`：评分器和复用对齐脚本 SHA256；`official-result-b?.json` 和 `official-prompt-audit-b2.json` 是已有官方小型证据副本；`entity-types.json` 为人工类型；`type-review.csv` 留存被覆盖错误实体清单。较大的官方评分/逐段规范化 cache 只留远程，不入本地提交。
- 重现需同一冻结评分包、远程依赖目录、NLTK 资源，以及 `training_audit.py` 的 `source/` 配置快照；它们沿用本节点既有分析环境，不修改训练 Python 环境。准备完这些只需在远程运行 `bash run_cpu.sh`；报告渲染为本地 `python render_report.py`，只读取小型证据，不访问 Azure。
- 结果归档：`az://orngwus2cresco/data/boren/outputs/v2611_eval/bias-hotword-diagnosis-20261216/evidence.tar.gz`。本地按请求提交报告、脚本和小型证据，不向 GitHub/origin 发布分支、不创建 PR；前述 bpush 仅用于远程执行所需的内部快照同步。人类仍需复核，尤其是人工类型、错词匹配的语义归因以及 oracle 试验预算。
- 本地提交检查：ruff-format 已规范化脚本；ruff 除报告长中文字符串及复用常量的 E501 超行外通过，未改动其文本内容。全仓库 check-docs-time-info、check-license、validate-structure 因本任务目录以外的既有文件失败，未修复无关文件；本地提交显式跳过这四个检查，其余提交钩子照常运行。远程 8 项单测记录对应分析执行版本，提交时仅额外进行格式化、移除未用导入/变量、绑定即时调用闭包默认值和 CSV 换行规范化，没有重评分。
""")
    (ROOT / "report.md").write_text("\n\n".join(report) + "\n")


if __name__ == "__main__":
    main()
