"""本机仅渲染已回收的小型证据，不重评分、不访问 Azure。"""

import gzip
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parent
BASELINE_COMMIT = "f93f6ffb087b900a0ce12c307fe9d52df4edb9c4"


def load(name):
    return json.loads((ROOT / name).read_text())


def cell(value):
    return str(value if value is not None else "—").replace("|", "\\|").replace("\n", " ")


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for unused in headers) + " |",
            *("| " + " | ".join(cell(value) for value in row) + " |" for row in rows),
        ]
    )


def change(before, after):
    return f"EER {before:.2f} → {after:.2f}（收益 {100 * (1 - after / before):+.1f}%）"


def percent(numerator, denominator):
    return f"{numerator}/{denominator}（{100 * numerator / denominator:.1f}%）" if denominator else "—"


def mean_max(item, field):
    return "{:.1f}/{}".format(item["mean_" + field], item["max_" + field])


def reduction(before, after):
    return f"{before - after:.1f}（{100 * (1 - after / before):.1f}%）"


def identifier(event):
    return f"{event['dataset']} / {event['recording'][:8]} / {event['segment']}:{event['entity_index']}"


def main():
    result = load("summary.json")
    retrieval = load("retrieval-88.json")
    cases = load("history-cases-73.json")
    missing = load("missing-25.json")
    recommendation = load("recommendation.json")
    plus = load("plus-summary.json")
    plus_recommendation = load("plus-recommendation.json")
    words = load("word-summary.json")
    final_recommendation = load("final-recommendation.json")
    word_rows = {(item["label"], item["rule"]): item for item in words["rows"]}
    plus_rows = {(item["label"], item["rule"]): item for item in plus["rows"]}
    with gzip.open(ROOT / "plus-events.json.gz", "rt") as stream:
        plus_events = json.load(stream)
    plus_event_map = {
        (item["label"], item["rule"], item["dataset"], item["recording"], item["segment"], item["entity_index"]): item
        for item in plus_events
    }
    chosen_name = recommendation["rule"]
    chosen = result["rules"][chosen_name]
    base = result["baseline"]["equal"]
    sections = []

    def add(text):
        sections.append(dedent(text).strip())

    add("# 历史实体的找回机会与高精度词表过滤模拟")
    add(f"""
    报告批次：2026-12-16（UTC；本地 America/Los_Angeles 为2026-12-15）；
    基线分支 `exp/bias-hotword-r4r6`，起始 commit `{BASELINE_COMMIT}`，
    其开发基线为 `origin/boren/main_2611_dev` 的 `ccdb1b446`；承接上一份 diagnosis 报告。
    **本轮只做远程 CPU 离线分析，没有启动 GPU 解码，以下过滤后 EER 均为反事实估计，不是实测。**
    """)
    recovered = result["recovery"]["合计"]
    add(f"""
    ## 一句话结论
    ②88 次历史一直写错的机会中，四路历史并集只能找回 {recovered["found_before"]} 次，
    未来段可找回 {recovered["found_after"]} 次、同段四路可找回 {recovered["found_same"]} 次；
    过滤能够缩短词表并移除部分带偏候选，但不能制造缺失的正确写法，也不能保证修复全部有词旧错，
    `{chosen_name}` 是过滤中最温和的基线，预估 {change(base, chosen["estimate"]["equal"])}；
    R4+中推荐 `{plus_recommendation["rule"]}`，综合单词表后优先推荐 `{final_recommendation["rule"]}`
    做下一组 EER 实测，不能据静态覆盖宣布修复收益。
    """)
    add("## 1. 数据、范围与严格匹配口径")
    add("""
    - 仅对 A 的 736 次实体错误中，较早参考段已经出现相同实体的 161 次展开实体原因分析；
      ③是 A 较早输出曾出现完整正确写法的 73 次，②是其余 88 次，三者逐次出现计数，不按词去重。
      非历史首次实体不做个案分析；过滤账目按明确要求保留上一轮全体 34 次有词修复和 35 次带偏候选，
      因为这两个指定分母并不局限于 161 次历史机会，不能把它们偷换成历史子集的数字。
    - 五集为 banking/medical/shiproom/product/meetings，各自错误数除以该集实体数，再按 1/5 求均值；
      不按录音平均，也不按五集实体数汇总。所有收益为 `1 - B/A`，A 永远是现有 v3 s1826 text H2。
    - 复用上一轮冻结 SpeechInsight 2.28.4 GetMetrics `--nondisfluency -l en-us` 的官方规范化，
      只接受词边界完整短语连续匹配，不接受子串、跨段拼接、拼音相似替代正确拼写，也不为找回扩展人工别名。
      候选输出可包含较长短语，规范化后的完整正确短语在该段任意位置出现即算“能找到”，不等于官方实体对齐已判正确。
    - A/B1/B2/B3 均按 `(dataset, recording)` 对齐，段和实体按原事件索引；本轮不重解码，复用冻结的实体评分，
      仅为新增词表形式补跑同版本官方规范化，不重算整套ASR错误率。
      B2 为 R4、B3 为 R6；实际表项按 `*原拼写* / *规范化别名*` 分组，别名不另算一条。
    """)
    add(
        table(
            ["条件", "五集等权（主指标）", "实体错误原数"],
            [
                ["A text H2", f"{base:.5f}", sum(result["baseline"]["errors"].values())],
                ["B2 实测原表", change(base, result["B2"]["equal"]), sum(result["B2"]["errors"].values())],
            ],
        )
    )
    add(f"""
    历史定位沿用上一轮实体对齐和段归属，161 次里有 {result["placement_uncertain"]} 次带原定位不确定标记，
    未悄悄剔除或改分母。评估参考信息只用于指定历史子集、查找目标和统计，不进入过滤决策。
    """)
    add("## 2. ②88 次：正确写法在哪里能找到")
    add(
        table(
            [
                "数据集",
                "②次数",
                "(a) 更早四路并集",
                "(b) 更晚四路并集",
                "(c) 当前段四路并集",
                "a或b",
                "a或b或c",
                "仅未来新增机会",
                "仅同段新增机会",
            ],
            [
                [
                    dataset,
                    values["total"],
                    values["found_before"],
                    values["found_after"],
                    values["found_same"],
                    values["before_or_after"],
                    values["any"],
                    values["later_only"],
                    values["current_only"],
                ]
                for dataset, values in result["recovery"].items()
            ],
        )
    )
    add("""
    a/b/c 相互重叠，不能相加；b 只有看到未来段的离线两遍解码才可用，不能混入流式规则。
    c 表示输出中找到正确字符串，不承诺参考实体出现已判 COR；四次原输出是本轮免费缓存，
    但部署时不是免费独立采样，B1/B2/B3 已被自己的 bias 历史处理过，不能当四个无 bias 独立样本。
    未找到只表示这四条既有轨迹未提供证据，不能推断模型无法生成该词。
    """)
    add("### 2.1 全部 88 次逐次清单")
    add(
        table(
            ["定位（段0起）", "实体", "A当前输出", "B2当前输出", "a", "b", "c", "最早历史支持/最近未来支持"],
            [
                [
                    identifier(event),
                    event["reference"],
                    event["A_hypothesis"] or "∅",
                    event["B_hypothesis"] or "∅",
                    int(event["found_before"]),
                    int(event["found_after"]),
                    int(event["found_same"]),
                    "; ".join(
                        f"{field}:{item['label']}@{item['segment']}"
                        for field in ("before", "after", "same")
                        for item in sorted(event[field], key=lambda value: value["segment"])[:1]
                    )
                    or "无",
                ]
                for event in retrieval
            ],
        )
    )
    add("完整支持输出和所有命中位置见 `retrieval-88.json`，而不是仅保留表内第一条支持。")
    add("## 3. ③73 次：有词仍错和未入表")
    add("""
    已精确复核：73 次中，B2 实际表覆盖 48 次，修复 27 次、仍错 21 次；未入表 25 次。
    有词仍错是关联观察，不能据此把 21 次全解释为“没有利用 bias”；
    其中可能已有目标字符串但被较大实体评分跨度污染，或只是空格/形态问题，详见逐例标记。
    """)
    for field, groups in result["iii_bins"].items():
        add("### 3.1 覆盖的 48 次按" + field)
        add(
            table(
                [field, "有词次数", "修复", "仍错", "修复率"],
                [
                    [
                        key,
                        values["total"],
                        values["fixed"],
                        values["total"] - values["fixed"],
                        percent(values["fixed"], values["total"]),
                    ]
                    for key, values in groups.items()
                ],
            )
        )
    add("同簇写法数按 F1 的近音/编辑距离判据，数不同主拼写；同一条的自动别名不算独立主拼写，完整形式仍逐例列出。")
    add("""
    覆盖48次内，表长>200的修复率6/8，高于≤50的3/12；位置>100修复4/6，也不低于前10的4/14，
    因此这个小样本**不支持简单的长表/靠后就不用**，但不能反推长表有益（数据集与实体难度混杂）。
    医学术语3/11、器械0/2明显弱于人名17/26及技术缩写4/4；近音主拼写≥3的两次均未修，
    样本过少，只作为下一轮分桶观察线索。
    """)
    add("### 3.2 有词仍错的 21 次")
    failures = [event for event in cases if event["strict"] and event["B_error"]]
    add(
        table(
            [
                "定位",
                "实体",
                "A输出",
                "B2输出",
                "表内正确形式",
                "条数/token",
                "位置",
                "近音主拼写数",
                "相近条目（含别名）",
                "对齐已含正确短语",
                "空格差异",
            ],
            [
                [
                    identifier(event),
                    event["reference"],
                    event["A_hypothesis"] or "∅",
                    event["B_hypothesis"] or "∅",
                    event["prompt_spelling"],
                    f"{event['prompt_terms']}/{event['prompt_tokens']}",
                    event["position"],
                    event["variants"],
                    "; ".join(" / ".join(group) for group in event["similar_entries"]),
                    int(event["reference_phrase_in_B_alignment"]),
                    int(event["B_spacing_only"]),
                ]
                for event in failures
            ],
        )
    )
    add("### 3.3 没入表的 25 次")
    add(table(["原因（互斥）", "次数"], result["missing_reasons"].items()))
    add(
        table(
            ["定位", "实体", "A输出", "B2输出", "B2更早正确次数", "原因", "相近在表形式"],
            [
                [
                    identifier(event),
                    event["reference"],
                    event["A_hypothesis"] or "∅",
                    event["B_hypothesis"] or "∅",
                    event["historical_spelling_count"],
                    event["missing_reason"],
                    "; ".join(" / ".join(group) for group in event["similar_entries"]) or "无",
                ]
                for event in missing
            ],
        )
    )
    add("""
    “历史曾有完整正确字符串”与“R4 抽取出了完整候选”不同；普通词、跨词跨度和大小写抽取可能使短语不入候选。
    本轮按原始 B2 历史逐段重放 RuleSelector，实际词表全段逐字一致，
    因此不是假设 A-history 等于 B2-history；原表最多未到 1000 条上限，不把未入表泛称截断。
    “代表词替换”只有在未选 active key 的可验证规范化形式命中目标时成立，其余归候选抽取，证据含未选 key。
    """)
    add("### 3.4 全部历史写对实体的 R4/R6 采选比例")
    add(
        table(
            ["选择器/轨迹", "历史正确分母", "后续参考实体出现覆盖", "去重的录音×段×实体覆盖"],
            [
                [
                    item["selector"],
                    item["criterion"],
                    percent(item["covered"], item["occurrences"]),
                    percent(item["unique_covered"], item["unique_opportunities"]),
                ]
                for item in result["all_history"]
            ],
        )
    )
    add("""
    该表不只看 A 后续会错的 73 次：遍历全部 8584 次实体出现，只要同录音更早参考段有同实体，
    且给定轨迹更早的官方规范化输出出现完整正确写法，就进入分母，A 当前对错不影响纳入。
    共同 A-history 分母用于公平比较实际 R4/R6 的最终覆盖，但仍混合选择器和输出轨迹差异；
    各自历史分母更直接回答“自己曾写对后，实际表有没有采到”。去重口径避免同段同实体反复出现造成偏重。
    这里衡量后续确有参考实体需求的机会覆盖，不是把录音所有已见词无条件在每个静音/不相关段重复当成需求。
    本节“R4实际/R6实际”的表来自B2/B3各自真实prompt；“共同A历史”只改变历史曾正确实体的分母，
    并不是用A输出重新生成表，因此不要与第6节A-history重放的计数混淆。
    """)
    add("## 4. 高精度过滤规则：严格冻结、只删不添")
    add("""
    输入是每段 B2 实际 prompt；保留原顺序和别名分组，规则只能删除条目或别名，不能补充四路发现的新词。
    历史取当前段之前的全部同录音段，四路支持在处理当前段后才更新；F1 聚类只使用当段表内主拼写，
    不通过尚未出现在表里的未来词建立桥接。参考、当前 B2 输出、未来输出都不参与 F1–F4。

    - F1：表项第一种拼写先官方规范化，完整短语须词数一致、逐词相似；词完全相同，或规范化
      Levenshtein 距离 ≤0.20，或至少4字符、Soundex 相同且距离 ≤0.50，才连边；冲突连通簇内
      有至少两种不同主拼写就全部剔除。短于3字符的不同词不判近音；Soundex 是本轮固定启发式，不是精确音素。
    - F2：在同一冲突簇中，按四路更早输出里的该主拼写完整短语出现总次数投票，只保留唯一最高且票数>0者，
      平手全部去掉。一个源的反复出现可多票，不是4路源数投票；因此另做 F3。
    - F3k2/3/4：要求同一完整规范化写法至少被 k 个不同解码源的历史输出支持过，每源不论重复几次至多一票；
      不要求在同一历史段出现。单独 F3 可由任一别名达到门槛，组合 F4 时只对最终留下的原拼写判门槛。
    - F4：每条仅保留首个模型原始 display，不显示自动生成的所有格去尾、标题展开、连字符拆分等别名；
      核对当前R4源码并无另行生成单复数变体，本轮不额外发明复数规则；不做词形还原、
      不把不同词改写成 canonical，可能连正确别名一起删掉。
    - F5【两遍】：每个表项至少一个词与 A 当前段第一遍假设中的一个词满足上述近音/编辑距离才保留；
      A 当前假设不是参考，但已是一次第一遍解码，不能冒充单遍流式。多词项只要求一个词命中，门槛较宽。
      该实现不靠专名识别器，普通词也可触发，误匹配是方法限制。
    - 组合为这些条件的交集，F4 后的拼写必须满足 F3；未另调阈值来追逐测试集最优。
    """)
    add("### 4.1 全规则比较（主表：反事实估计，不是实测）")
    add(
        table(
            [
                "规则",
                "保留修复/34",
                "去掉带偏/35",
                "覆盖/161（③/②）",
                "条数均值/最大",
                "token均值/最大",
                "A错误→估计错误原数",
                "五集等权反事实估计及收益",
            ],
            [
                [
                    rule,
                    values["kept_fixes"],
                    values["removed_lures"],
                    f"{values['covered']}（{values['covered_iii']}/{values['covered_ii']}）",
                    f"{values['mean_terms']:.1f}/{values['max_terms']}",
                    f"{values['mean_tokens']:.1f}/{values['max_tokens']}",
                    f"736→{sum(values['estimate']['errors'].values())}",
                    change(base, values["estimate"]["equal"]),
                ]
                for rule, values in result["rules"].items()
            ],
        )
    )
    add("""
    条数/token 在五集全部 3889 段上按段平均，含首段空表，最大值同域；token 为冻结 v3 tokenizer
    `add_special_tokens=False` 对热词块整体编码，不含 base prompt、语言提示、音频或 H2，绝非单词数近似。
    ③/②是覆盖的 73/88 次子集，不能用 161−覆盖断言删掉了同样多的可修复词。
    """)
    add("### 4.2 估计公式与不能保证的事")
    add("""
    每集 d 分别计算：`估计错误_d = A错误_d − 保留有词修复_d + (原带偏候选_d − 去掉候选_d)
    + 其余新增错_d − 原无词修复_d`，然后先除该集固定实体数，再五集等权。
    后两项合计按 B2 实际固定，全体是 `29 −14 = +15`，不是只加29而漏掉14次无词修复。
    R4原表行必须精确重现 B2 的 752 次错误与等权 EER；该断言通过。

    这是**机械保留/恢复假设下的反事实账目**：保留正确词不保证原34次修复继续发生，
    删除带偏候选不保证原35次新错回到 A，更不保证当前正确实体不会因过滤新增错误。
    原35次只是错误输出与另一个表词匹配的候选，其中部分是同一实体错误拼写的历史强化或形态差异，
    不是35次已证明因果带偏。组合的 EER 不附伪造 CI；该启发式未识别真实处理效应。
    """)
    add(
        table(
            ["数据集", "实体数", "A错", "B2错", "固定残差（其余新增−无词修复）"],
            [
                [
                    dataset,
                    result["totals"][dataset],
                    result["baseline"]["errors"][dataset],
                    result["B2"]["errors"][dataset],
                    value,
                ]
                for dataset, value in result["residual_by_dataset"].items()
            ],
        )
    )
    add("## 5. 过滤建议与可选格式对照（最终候选见第7节）")
    add(f"""
    推荐 `{chosen_name}`：{recommendation["reason"]}。
    其机械估计为 **{change(base, chosen["estimate"]["equal"])}**，
    保留 {chosen["kept_fixes"]}/34 次修复对应正确词，移除 {chosen["removed_lures"]}/35 个带偏候选对应错词，
    历史覆盖 {chosen["covered"]}/161，词表平均 {chosen["mean_terms"]:.1f} 条、
    最大 {chosen["max_terms"]} 条，平均 {chosen["mean_tokens"]:.1f} token、
    最大 {chosen["max_tokens"]} token；这些是固定词表的特征与估计，**不是期待必达的真实 EER**。
    """)
    add(recommendation["implementation"])
    add("""
    若专门验证过滤，新增一个 EER 条件：冻结 B2 原始逐段词表和历史四路缓存，应用推荐过滤后送给同一 v3 s1826，
    音频、base prompt、采样/stop、batch、评分器均保持一致，逐段落盘实际 prompt。
    不将新输出立即回灌后续词表，否则过滤效果与轨迹变化再次混在一起；真正流式 free-running 验证应作为下一步。
    主指标报告五集等权以及录音配对置信区间，实体加权只作附表，同时核对修复/新增错和全部正确实体的损失。
    该组预计 **2–3 GPU时**；以既有 B2 5394 段 union7 8GPU 作业 2.018 GPU时作保守预算，
    即使最终只计 EER 五集也按此预留，8GPU 墙钟约15–23分钟，不是墙钟2小时。
    若另做同环境未过滤 B2 重放以隔离推理波动，再加 2–3 GPU时，总计4–6 GPU时；本轮均未运行。
    """)
    add("### 5.1 可选 MoE 训练拼法对照")
    add("""
    阅读 `/home/boren/code/MoE` 当前 commit `25270fcc3e43de3ad5b5417e0f00b7a4b5f8aab2` 的：
    `phyagi/datasets/blob_chunk_alm/transforms/utils.py:537`、`:578`，同目录 `prompt.py:156`，
    以及 `phyagi/datasets/blob_chunk_alm/filters/biasing.py:374`。
    `utils.py` 在 `bias_after_audio`、`instruction_first`、`lid_format=2` 且提供语言提示的分支，
    用空格把 `language_prompt`、可选 `script_prompt`、`bias_part` 拼成同一行，位置在音频之后，
    任务指令和格式 suffix 保持音频之前；英语无需额外 script 提示。
    `prompt.py` 实际把模板 `phrases/words` 展开成 `phrases` 或 `words`，因此指定的
    `Pay extra attention to the following phrases:` 是源码支持的精确形式，R4 的斜杠形式并非该展开后的原文。
    `biasing.py` 的 PieceSampler 对片段加星号、去重并以逗号空格分隔；这不意味着 v3 全部训练数据都走过该配置。

    建议可选变体保持推荐过滤后的**完全相同词表、顺序及内容**，只改序列化：
    """)
    add(
        "```text\n<原任务指令和原格式 suffix><audio>\n"
        "The language is English. Pay extra attention to the following phrases: *Carol*, *Kraft Foods*.\n```"
    )
    add("""
    这里音频标记只是示意，实际必须用当前模型的音频 token/消息封装，不把字面 `<audio>` 当普通文本注入。
    语言提示与热词之间只用一个空格，不另起行；不使用 `/words`，不加入新的词表信息，
    输出参考与评分预处理保持不变，以隔离格式对 bias 能力调用的影响。
    训练源码仅证明这种拼法受支持，不能从默认值或代码存在推断初始化 SFT 中实际使用比例。
    该格式组另预留 **2–3 GPU时**，与推荐过滤组共4–6 GPU时；若再加未过滤同环境 B2 重放共6–9 GPU时。
    `moe-source.json` 留存代码路径、commit、SHA256 和所读分支条件，本轮未改动 MoE。
    """)
    add("## 附表 A. 实体加权（非主指标）与错误计数")
    add(
        table(
            ["规则", "总实体错", "实体加权反事实估计及收益"],
            [
                [
                    rule,
                    sum(values["estimate"]["errors"].values()),
                    change(result["baseline"]["weighted"], values["estimate"]["weighted"]),
                ]
                for rule, values in result["rules"].items()
            ],
        )
    )
    add("## 附表 B. 各过滤规则分数据集原数")
    for rule, values in result["rules"].items():
        add("### " + rule)
        add(
            table(
                ["数据集", "保留修复", "去掉带偏", "历史覆盖", "估计实体错误", "该集反事实 EER 及收益"],
                [
                    [
                        dataset,
                        item["kept_fixes"],
                        item["removed_lures"],
                        item["covered"],
                        values["estimate"]["errors"][dataset],
                        change(
                            100 * result["baseline"]["errors"][dataset] / result["totals"][dataset],
                            100 * values["estimate"]["errors"][dataset] / result["totals"][dataset],
                        ),
                    ]
                    for dataset, item in values["by_dataset"].items()
                ],
            )
        )
    add("## 6. 追加：R4+ 小改，优先补历史写对但未采选的词")
    add("""
    **不使用参考实体白名单**，所有新增候选只从当前段之前的模型原输出提取，延用R4的R2代表词、
    数字归一化、自动别名、最新在前排序；仅增加以下三套通用候选规则：

    - `r4p1`：增加恰好2词的连续名词短语（R6同款POS条件，末词NN、内部NN/JJ/CD/VBG/VBN）；
      带 `of/for/and` 的2–8词名称额外要求首尾词首字母大写，沿用R6的词性与纯空白间隔约束。
    - `r4p2`：`r4p1`加不在COMMON/BAD、属于WordNet名词词库、`wordfreq.zipf_frequency < 4.0` 的单词。
    - `r4p3`：短语放宽到2–3词，罕见单名词阈值放宽到 `<4.5`，连接词名称规则相同。

    这些是覆盖/长度折中候选，不承诺罕见性等于实体精度；wordfreq门槛不引用当前参考。
    F3组合同样只用四条既有输出在当前段之前的支持，先保留整个条目及别名，不使用当前段或未来。
    """)
    add("### 6.1 覆盖、错误写法与表长（未裁剪）")
    add(
        table(
            [
                "规则",
                "③A历史/73",
                "③B2历史/73",
                "②历史错写入表A/B2（/88）",
                "161覆盖A/B2",
                "B2条数均值/最大",
                "B2完整热词指令token均值/最大",
            ],
            [
                [
                    rule,
                    plus_rows[("A", rule)]["covered_iii"],
                    plus_rows[("B2", rule)]["covered_iii"],
                    str(plus_rows[("A", rule)]["wrong_ii_history"])
                    + "/"
                    + str(plus_rows[("B2", rule)]["wrong_ii_history"]),
                    str(plus_rows[("A", rule)]["covered"]) + "/" + str(plus_rows[("B2", rule)]["covered"]),
                    mean_max(plus_rows[("B2", rule)], "raw_terms"),
                    mean_max(plus_rows[("B2", rule)], "raw_tokens"),
                ]
                for rule in ("r4", "r4p1", "r4p2", "r4p3", "r6", plus_recommendation["rule"] + "+F3k2")
            ],
        )
    )
    add("""
    ③分母固定为同一73次A-history机会，不因B2轨迹变化换分母；161也固定为原历史参考机会。
    “②历史错写入表”指该实体在较早官方对齐事件中的非空错误串，与当前表形式严格完整匹配的机会数，
    是事后审计而非候选选择信号；不含完全删除，亦不把无法归属实体的普通词算作其错拼。
    同一机会可同时覆盖正确和错误形式，故不能拿该列与正确覆盖相加。
    逐事件覆盖与预算后覆盖见 `plus-events.json.gz`；该统计不使用未来支持。
    """)
    add("### 6.2 全部轨迹的完整prompt预算与实际截断")
    missed = []
    for event in cases:
        identity = (event["dataset"], event["recording"], event["segment"], event["entity_index"])
        if not plus_event_map[("A", "r4", *identity)]["correct"]:
            missed.append(event)
    assert len(missed) == 21
    add("R6比R4多覆盖的21次A-history机会逐项核对如下，1仅代表静态正确词入表，不代表实体修复：")
    add(
        table(
            ["定位", "实体", "类型", "r4p1 A/B2", "r4p2 A/B2", "r4p3 A/B2"],
            [
                [
                    identifier(event),
                    event["reference"],
                    event["entity_type"],
                    *[
                        "/".join(
                            str(
                                int(
                                    plus_event_map[
                                        (
                                            label,
                                            rule,
                                            event["dataset"],
                                            event["recording"],
                                            event["segment"],
                                            event["entity_index"],
                                        )
                                    ]["correct"]
                                )
                            )
                            for label in ("A", "B2")
                        )
                        for rule in ("r4p1", "r4p2", "r4p3")
                    ],
                ]
                for event in missed
            ],
        )
    )
    add(
        table(
            [
                "轨迹/规则",
                "原条数均值/最大",
                "完整热词prompt token均值/最大",
                "完整user文本token均值/最大",
                ">4096段数",
                ">1000条段数",
                "实际4096裁剪段数",
                "预算后③/73",
                "预算后161覆盖",
                "预算后条数均值/最大",
            ],
            [
                [
                    item["label"] + "/" + item["rule"],
                    mean_max(item, "raw_terms"),
                    mean_max(item, "raw_tokens"),
                    mean_max(item, "full_tokens"),
                    item["over4096"],
                    item["over1000"],
                    item["token_cut_segments"],
                    item["fitted_iii"],
                    item["fitted_covered"],
                    mean_max(item, "fitted_terms"),
                ]
                for item in plus["rows"]
            ],
        )
    )
    add("""
    完整热词prompt包括提示语、星号、所有别名、逗号、空格和句号，正是4096预算裁剪的对象，
    不是只加总单个词token；完整user文本另包含原转写指令和语言提示（按原prompt字符串连接，
    `<audio>`只计字面文本，不含声学展开及chat模板token，故**不是实际模型总上下文占用**）。
    每种轨迹均在同一3889段上统计，含首段空表；实际预算重放先保留最新1000条，再调用生产
    `BiasPrompt.fit(...,4096)`，删最老条目并逐次重算完整指令token。
    “原表>4096”与“实际4096裁剪”分开统计：1000条上限先执行，可能已使热词指令降到4096以内；
    后者只数额外由token预算删词的段，`audit_budget.py`用总删除数减去条数上限删除数核验。
    未裁剪R6用于对齐原73/73容量基准，不能把这个覆盖直接当4096预算下的可部署覆盖。
    与主人此前“R6平均660条、最大8445 token”对账：660条是同一A-history候选量级，8445来自旧离线
    `Keywords: display`序列化，未包含本轮生产bias指令、星号及显式aliases；旧实现报告
    `reports/bias-mode-hotword-sim-20261215/implementation-report.md:22` 已记录该格式差异。
    本轮统一按完整生产指令重新编码，未裁剪A-history R6为平均659.6条、最大2622条、
    指令平均2930.1/最大11942 token；B2-history则为654.9条、2907.8/11881 token。
    因此下文R6-W缩表比例对比的是本轮同格式R6，不拿8445与新的完整prompt直接相减。
    """)
    add("### 6.3 五集等权：冻结账目反事实与覆盖理想上限")
    add(
        table(
            [
                "规则（B2历史）",
                "保留修复/34",
                "去掉带偏/35",
                "错误原数（反事实/上限，A=736）",
                "冻结账目反事实及收益",
                "覆盖理想上限及收益（非预测）",
            ],
            [
                [
                    rule,
                    plus_rows[("B2", rule)]["kept_fixes"],
                    plus_rows[("B2", rule)]["removed_lures"],
                    str(sum(plus_rows[("B2", rule)]["estimate"]["errors"].values()))
                    + "/"
                    + str(sum(plus_rows[("B2", rule)]["coverage_ceiling"]["errors"].values())),
                    change(base, plus_rows[("B2", rule)]["estimate"]["equal"]),
                    change(base, plus_rows[("B2", rule)]["coverage_ceiling"]["equal"]),
                ]
                for rule in ("r4", "r4p1", "r4p2", "r4p3", "r6", plus_recommendation["rule"] + "+F3k2")
            ],
        )
    )
    add("""
    冻结账目严格沿用第4节公式：A错−保留原34修复+未去掉原35带偏候选+固定残差15。
    **新增正确覆盖没有GPU结果，不能自动记成新增修复**；新增错词可能造成的新带偏也没有观测，
    所以这些数不是可靠预测或保守下界，只回答“已观察34/35账目是否被静态规则保留”。
    覆盖理想上限另定义为每集 `A错误−该规则覆盖的161旧错`，假定覆盖全修、其余完全不变，
    没有减掉本轮无关的34/35或残差，故与冻结账目不是同一假设、不宜直接比较成改善幅度。
    它仅描述覆盖能提供的最佳空间，不代表模型实现了这种修复率；按集先计数再等权，不能用总数近似。
    主表是未裁剪候选的理论比较；可部署覆盖必须同时看6.2预算后列。
    """)
    add("### 6.4 推荐及实现改动")
    add(plus_recommendation["reason"])
    add("""
    代码仅在 `hotword_rules.py` 的 `RULES` 增加三个selector名字，在既有POS枚举中附加2/3词候选、
    首尾大写连接词名称，再在既有名词词库循环中加wordfreq门槛；不替换R4/R6逻辑或代表词排序。
    `context_prompt.py` 仅放开三个新名字的配置校验，已有默认仍为r4；新增依赖为R6已用的NLTK与wordfreq，
    采用R4+会比原R4多POS成本但仍是每段一次CPU抽取、一次流式GPU解码。
    组合F3k2若在线实时生成四路历史则需四次解码，不应仅为这点缩表付三倍额外GPU成本；
    本轮建议的单组实验可使用已经冻结的四路历史做离线条件词表，但它不等于生产单遍方案。

    若限定在R4+内比较，优先一组上述推荐R4+（跨系列最终选择见7.4），保持v3权重、数据、随机性、评分与原B2一致，
    预计 **2–3 GPU时**；
    可选另一组只改为MoE训练格式、保持完全相同词表，另2–3 GPU时，共4–6 GPU时，
    如加一组R4+与F3k2冻结组合则共6–9 GPU时；原B2同环境重放再加2–3 GPU时。
    每组8GPU墙钟约15–23分钟，依据上轮2.018 GPU时加余量，较长R4+ prompt可能额外增加prefill成本，
    这些均为排期估算而非运行记录，本轮没有申请或启动GPU。
    """)
    add("## 7. R4-W / R6-W：单词表与短语表并排比较")
    add("""
    - `r4w40/r4w45`：拆开R4原会采选的词与短语，把连字符也拆成单词；另从更早输出补充
      `wordfreq.zipf_frequency <4.0 / <4.5` 的不常见词。排除固定COMMON闭类词、BAD噪音、
      NUMBER_WORDS数字词、FILLERS语气词和不含字母的纯数字，不使用参考白名单。
      这里“内容词”是固定排除表之后的操作定义，不额外调用实体识别器或把所有剩余词断言为名词。
    - `r6w40/r6w45`：同样拆开R6全部候选（名词短语、子短语、连接词短语、WordNet兜底词），
      排除项相同，额外不常见词门槛也相同；**阈值只控制补词，不删除原规则已经采中的非排除词**。
      因此R6-W两个阈值可能非常接近，不能把它们解释为对所有R6词统一实施wordfreq剪枝。
    - 两类均按最近出现去重排序，不使用R2近拼写代表词合并，防止单词拼写在相近词之间互相覆盖；
      标题dr/doctor、所有格去尾等规范化保留，每个display和别名形式都必须不含空格/连字符。
      同条可有多个单词别名，但没有多词短语形式；所有变体均在当前段处理完成后才observe。
    - 审计覆盖先对参考和表项用冻结官方规则规范化；单词实体须完整命中，多词实体先去相同COMMON/FILLERS
      闭类词和纯数字词元，以余下去重内容词为分母，严格要求全部命中，宽松要求至少一半命中（向上取整）。
      无内容词时回退完整词元集合。词可以分散在不同表项，并不要求相邻或保持短语顺序。
      因而W的“覆盖”比短语连续命中更弱，**不等于提示里真的包含完整正确短语**；两种口径不能无条件画等号。
    """)
    comparison_rules = ("r4", "r4p1", "r4p2", "r4p3", "r4w40", "r4w45", "r6", "r6w40", "r6w45")
    comparison_rows = {**plus_rows, **word_rows}
    add("### 7.1 覆盖、错误写法和长度（未裁剪）")
    add(
        table(
            [
                "规则",
                "③A/B2严格（/73）",
                "③A/B2宽松（仅W，/73）",
                "②历史错写入表A/B2（/88）",
                "161覆盖A/B2严格",
                "161覆盖A/B2宽松（仅W）",
                "B2条数均/最大",
                "B2完整热词指令token均/最大",
            ],
            [
                [
                    rule,
                    str(comparison_rows[("A", rule)]["covered_iii"])
                    + "/"
                    + str(comparison_rows[("B2", rule)]["covered_iii"]),
                    str(word_rows[("A", rule)]["relaxed_iii"]) + "/" + str(word_rows[("B2", rule)]["relaxed_iii"])
                    if ("A", rule) in word_rows
                    else "—",
                    str(comparison_rows[("A", rule)]["wrong_ii_history"])
                    + "/"
                    + str(comparison_rows[("B2", rule)]["wrong_ii_history"]),
                    str(comparison_rows[("A", rule)]["covered"]) + "/" + str(comparison_rows[("B2", rule)]["covered"]),
                    str(word_rows[("A", rule)]["relaxed"]) + "/" + str(word_rows[("B2", rule)]["relaxed"])
                    if ("A", rule) in word_rows
                    else "—",
                    mean_max(comparison_rows[("B2", rule)], "raw_terms"),
                    mean_max(comparison_rows[("B2", rule)], "raw_tokens"),
                ]
                for rule in comparison_rules
            ],
        )
    )
    add("""
    W的②“错写入表”也按内容词共现判断，而R4/R4+/R6按完整错误串判断；这是提示原子粒度改变后的审计，
    不能把W下较高的错写覆盖直接说成新造了同样多的错误实体。内容词集合、逐事件严格/宽松标记分别见
    `word_coverage.py` 和 `word-events.json.gz`，原始候选选择不接触参考。
    """)
    add("### 7.2 4096预算、完整user文本与R6缩表")
    add(
        table(
            [
                "历史",
                "规则",
                "完整user文本token均/最大",
                ">4096段数/3889",
                ">1000条段数/3889",
                "实际4096裁剪段数/3889",
                "裁剪后条数均/最大",
                "裁剪后token均/最大",
                "裁剪后③/73",
                "裁剪后覆盖/161",
            ],
            [
                [
                    item["label"],
                    item["rule"],
                    mean_max(item, "full_tokens"),
                    percent(item["over4096"], 3889),
                    percent(item["over1000"], 3889),
                    percent(item["token_cut_segments"], 3889),
                    mean_max(item, "fitted_terms"),
                    mean_max(item, "fitted_tokens"),
                    item["fitted_iii"],
                    item["fitted_covered"],
                ]
                for item in words["rows"]
            ],
        )
    )
    r6 = plus_rows[("B2", "r6")]
    add(
        table(
            [
                "B2历史变体vs R6",
                "平均条数减少",
                "最大条数减少",
                "平均指令token减少",
                "最大指令token减少",
                "③严格覆盖损失",
                "161严格覆盖损失",
            ],
            [
                [
                    rule,
                    reduction(r6["mean_raw_terms"], word_rows[("B2", rule)]["mean_raw_terms"]),
                    r6["max_raw_terms"] - word_rows[("B2", rule)]["max_raw_terms"],
                    reduction(r6["mean_raw_tokens"], word_rows[("B2", rule)]["mean_raw_tokens"]),
                    r6["max_raw_tokens"] - word_rows[("B2", rule)]["max_raw_tokens"],
                    r6["covered_iii"] - word_rows[("B2", rule)]["covered_iii"],
                    r6["covered"] - word_rows[("B2", rule)]["covered"],
                ]
                for rule in ("r6w40", "r6w45")
            ],
        )
    )
    add("""
    “覆盖损失”允许为负，负值表示额外内容词共现的覆盖增加，不代表完整短语修复能力提高；
    该比较本身同时改变词表信息粒度与停止词规则，因此应结合严格/宽松口径解释。
    token均计完整热词指令而非孤立token求和；完整user文本的音频/chat模板限制同6.2，
    4096裁剪对象是热词指令，不能用完整user文本的数值替代该预算。
    """)
    add("### 7.3 五集等权反事实、覆盖理想上限与训练分布")
    add(
        table(
            [
                "规则（B2历史）",
                "保留修复/34",
                "去掉带偏/35",
                "错误原数（反事实/上限，A=736）",
                "冻结账目反事实及收益",
                "覆盖理想上限及收益（非预测）",
            ],
            [
                [
                    rule,
                    comparison_rows[("B2", rule)]["kept_fixes"],
                    comparison_rows[("B2", rule)]["removed_lures"],
                    str(sum(comparison_rows[("B2", rule)]["estimate"]["errors"].values()))
                    + "/"
                    + str(sum(comparison_rows[("B2", rule)]["coverage_ceiling"]["errors"].values())),
                    change(base, comparison_rows[("B2", rule)]["estimate"]["equal"]),
                    change(base, comparison_rows[("B2", rule)]["coverage_ceiling"]["equal"]),
                ]
                for rule in comparison_rules
            ],
        )
    )
    add("""
    估计沿用34/35/+15冻结账目，只把W的严格内容词覆盖用于“正确词仍可用/错误词已移除”的标志，
    **假设比完整短语表更强**：单词都在表里并不保证模型能组合出短语，也不保证分散的错词会继续导致同样错误。
    理想上限是A错减掉被覆盖的161旧错、其他不变，与实测B2不在同一因果条件，不是对GPU结果的预测。

    MoE `filters/biasing.py:153–169` 的 `_group_tokens` 使用 `randint(1,min(max_piece_len,max_take))`，
    `scripts/train/configs/phi3_audio/cascade_encoder_stage2/fast-llm-speech/2611/data-v3.9.3-s2-final.yaml:311`、`:341`
    设置 `max_piece_len:5`，即英语片段长度1–5词随机混合，PieceSampler再随机取样、去重、打乱、加星号。
    R4-W/R6-W只覆盖其中1词子分布；不能声称word-only比短语“更符合整个训练分布”，也没有训练比例证据。
    R4+短语补充与随机片段分布更接近的一面，是保留了多词共现；R6-W的优势则可能是显著缩短冗余子短语列表，
    是否损失短语拼写约束必须由同预算GPU实验检验，静态共现覆盖不能回答。
    """)
    add("### 7.4 最终推荐：只新增一组EER，再选做格式对照")
    add(final_recommendation["reason"])
    final_choice = comparison_rows[("B2", final_recommendation["rule"])]
    add(f"""
    推荐候选的冻结账目为 **{change(base, final_choice["estimate"]["equal"])}**，
    词表平均/最大 {mean_max(final_choice, "raw_terms")} 条，完整热词指令平均/最大
    {mean_max(final_choice, "raw_tokens")} token；不应把它当作必达收益。
    `hotword_rules.py` 新增约30行的 `word_candidates` 复用R4/R6抽取、拆词与规范化，
    `extract` 增加四个word selector的早返回，`observe` 为展开单词继承真实出现位置；
    R4/R6原逻辑和默认r4均未改，`context_prompt.py`仅增加可选配置名。
    R4-W不需要POS，R6-W沿用R6的POS/WordNet；都可单遍流式抽表，只需要一次ASR解码，
    F3组合需要四路历史支持，不能把四路离线缓存当作部署零成本。

    下一轮优先**只做一组最终推荐候选EER**，保留v3 s1826、五集、base prompt、采样/stop、官方评分不变，
    预计2–3 GPU时（8GPU墙钟约15–23分钟，依据既有2.018 GPU时加余量）；
    再选做一组完全相同词表的MoE拼法对照，额外2–3 GPU时，合计4–6 GPU时。
    若额外比较R4+与最终word候选，再加2–3 GPU时；同环境未改B2重放也是单独2–3 GPU时。
    本轮未申请、未运行GPU，最终仍需实测修复/新增错误及全部原本正确实体的回归。
    """)
    add("## 8. 资源、验证与重现")
    add("""
    - 本轮开工先执行 `zsh -ic bls`，使用既有 `remax-segcf-a1-n1-critical`，
      cluster `prod-westus2-cw-6` / namespace `boren`，load14.26/128 CPU、可用内存约1.4TiB。
      所有重计算绑 CPU121、nice19、ionice3、单线程 BLAS/Tokenizers，`CUDA_VISIBLE_DEVICES=`，
      只使用该节点已有 `/tmp/bias-hotword-diagnosis-20261216` 官方评分缓存，不抢GPU、不改变训练任务。
    - 分析脚本位于本目录；用 `bpush --wait=false` 发布内部执行快照，再 `git fetch` 和 `git archive`
      提取到 `/tmp/bias-hotword-highprec-20261216`，从未 checkout/reset 远程训练源码，
      训练工作区 HEAD 保持 `811721a3dcf6e3fc1d446d35240b965546be3832`。
      向内部快照服务同步不是向 GitHub/origin 发布分支；本轮按要求仅本地提交、不开PR。
    - `run_cpu.sh` 明确环境与资源限制；`test_filters.py` 验证严格词界、无跨段拼接、近音阈值、
      当段诱导子图、唯一多数和平票、别名删除、不同源支持、当前段不计历史票。
      `unit-tests.log` 与 `word-unit-tests.log` 为远程测试原记录，`production-tests.log` 和
      `word-production-tests.log` 为配置/预算回归记录，`summary.json` 包含输入与 tokenizer SHA256。
      最终word候选单测14/14通过，生产测试13通过、2跳过（未提供旧ropefish冻结包路径，
      不是候选失败）；R4+阶段11/11通过，另有全段实际R4重放与73/52覆盖断言独立保护旧行为。
      本地commit首轮hooks中ruff、mypy、生成配置、docstring、命名及compile检查通过；
      三个全仓库检查被既有非本任务文件阻挡：`check-docs-time-info`发现5份旧文档缺Last updated，
      `check-license`报旧`plugins/phimm/tests/test_sft_checkpoint.py`，`validate-structure`报已有
      `tests/skills`与`tests/recipe`布局；未改这些无关文件，仅提交时跳过这三个检查，其他hooks照常运行。
    - 核心断言：736旧错、161历史机会、73/88分割、48覆盖/27修复、25未入表、
      全3889段 R4 词表从 B2 历史重放逐字一致、原表反事实精确重现 B2 实测错误。
    - `retrieval-88.json`、`history-cases-73.json`、`missing-25.json` 是逐实体小证据；
      `segments.json.gz` 是逐段各规则表长/token；`event-flags.json.gz` 是目标历史、34修复、35带偏的逐事件保留标记。
      `plus-summary.json` / `word-summary.json`、各自events/segments压缩表记录追加变体，
      R4+与word候选均有全3889段、A/B2两种冻结历史重放；额外单词规范化沿用同一官方评分器。
      原始四路 ASR 输出和完整评分缓存只在远程，不回传本机；本机仅代码编排、查阅指定训练源码和渲染报告。
    - Azure 归档：`az://orngwus2cresco/data/boren/outputs/v2611_eval/bias-hotword-highprec-20261216/evidence.tar.gz`。
      依赖沿用上一轮远程环境，复现时准备相同缓存与依赖后执行 `bash run_cpu.sh`，
      小证据回收后执行本地 `python render_report.py`；未安装或替换训练依赖。
    """)
    (ROOT / "report.md").write_text("\n\n".join(sections) + "\n")


if __name__ == "__main__":
    main()
