"""从远程 CPU 模拟摘要生成实现报告，不重新扫描音频或冻结事件。"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMMIT = "3068ccb1fcac9af99eaffb6a79ab59119c30faca"
NAMES = {
    "B1": "B1 原有 bias",
    "B2-unprotected": "B2 R4，仅 T1000",
    "B2": "B2 R4，保护后",
    "B3-unprotected": "B3 R6，仅 T1000",
    "B3": "B3 R6，保护后",
}


def table(headers, rows):
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        + ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    )


def transition(before, after, metric):
    return f"{metric} {before:.4f} → {after:.4f}（收益 {100 * (1 - after / before):.2f}%）"


def ratio(numerator, denominator):
    return f"{numerator}/{denominator}（{100 * numerator / denominator:.2f}%）"


def main():
    eer = json.loads((ROOT / "eer-r4r6-summary.json").read_text())
    long = json.loads((ROOT / "openlong-r4r6-summary.json").read_text())
    for suite, expected in (("eer", 125), ("openlong", 440)):
        progress = json.loads((ROOT / f"{suite}-r4r6-progress.json").read_text())
        assert progress["finished"] == progress["total"] == expected
    values = eer["datasets"]["v3"]
    assert values["B2"]["covered_strict"] == 54
    assert values["B3"]["covered_strict"] == 73
    assert all(value["oracle_strict"] == 161 and value["oracle_loose"] == 283 for value in values.values())
    assert long["datasets"]["OpenLong"]["B1"]["oracle_strict"] == 24671
    for data, aggregate in ((eer, "v3"), (long, "OpenLong")):
        for condition in ("B2", "B3"):
            assert data["datasets"][aggregate][condition]["max_full_tokens"] <= 4096
            assert data["datasets"][aggregate][condition]["full_over_4096"] == 0
    lines = [
        "# R4/R6 实现与 T1000 离线复算（最终追加报告）",
        "",
        "## 1. 当前结论与边界",
        "",
        f"实现提交为 `{COMMIT}`，分支 `exp/bias-hotword-r4r6`，"
        "基于开发分支 `ccdb1b44609fdc5946a53444b46ad9b16b6fa96a`。"
        "仅本地提交，未 push、未开 PR、未改 main 或旧训练配置。",
        "",
        "主人最终指定 B1/B2/B3 均为 bias、generated、chain_size="
        "-1、max_history=1000、max_terms=1000，不再推荐或改变 M。"
        "B1 必须在 ccdb1b446 原始实现运行；新代码只提供 r4/r6，默认 r4，没有"
        " legacy 选项，也没有 text_bias。A 不重跑。",
        "",
        "本报告只是冻结输出、冻结错误位置下的 CPU 流式反事实覆盖与理想修复上限：先评价当前段词"
        "表，再读取该段既有模型输出更新历史。没有模型权重加载、GPU 使用或新 ASR 解码，不能"
        "把上限写成实际识别收益。2026-12-15 coordinator 已通知 ExpMan"
        "ager 的 EER B1 完成，B2/B3 实现和启动材料已交付；实际 B1/B2/B3"
        " 分数不由本报告臆测。",
        "",
        "最初 H2/H4/H1000 × T∞/50/100/200、Step40 对照、R2/R"
        "4 不限长比较及双向各10个代表例子保留在 `report.md`、`all-metric"
        "s.csv`、`representative-examples.json`。原报告中的 T"
        "200 推荐已被主人 T1000 决定取代；本追加报告为最新预算和配置依据。",
        "",
        "## 2. 实现、别名和4096保护",
        "",
        "- 新 `agentic/hotword_rules.py` 从 ropefish 的 c"
        "ollector.py/rules.py 移植 R4/R6，不依赖 reports 目录运"
        "行。R4 包含原 R2 近似拼写簇代表、dr/doctor 等头衔、所有格、连字符/标点别"
        "名、纯数字及数词序列；R6 再加 POS 名词短语、of/for/and 连接短语和 Wo"
        "rdNet 名词。出现一次即收。",
        "- 近似拼写簇的代表仍按冻结规则的频次、最近段和字典序选择；最终词表按实际最后出现的段号和"
        "段内位置倒序，按 term key 去重，先 max_terms 截断。历史窗口按响应段数"
        "计，空响应同样推进窗口。",
        "- 为让离线允许命中的通用规范化别名确实进入模型输入，新词表将同一 concept 的 d"
        "isplay 和不同 alias 显式渲染成 `*Dr. Schlegel* / *doc"
        "tor schlegel*`。max_terms 计 concept，不是斜杠分隔的 su"
        "rface 数；token 保护计全部实际呈现内容，绝不虚算未呈现的别名。",
        "- `ContextPrompt` 给词块加4096预算；`ASRAgentLoop.ge"
        "nerate_row` 对真正的 HF processor 输出再次检查，完整聊天任务模板"
        "、音频展开和热词合计必须不超过 min(4096, rollout.prompt_leng"
        "th)。超过就从最旧热词开始删，重建后核验，不截音频、不截 token、不主动丢段。空词表"
        "仍超限则明确 ValueError。",
        "- `asr_detail.asr_bias_terms_dropped` 为逐段删除 c"
        "oncept 数，包含 max_terms、词块预算、完整 prompt 预算三类删除。它"
        "不是仅4096删除数；离线报告的触发段数通过仅T1000与保护后词表比较单独计算。",
        "- bias 模式的旧 filter_common/filter_numbers/filt"
        "er_fillers/common_words 参数仍可解析，但新采选不再用 legacy"
        " 过滤，它们不能再覆盖 R4/R6 的数字和词频规则。text 和 context_awa"
        "re 关闭路径不导入规则采选器，仍按原行为和原 rollout 长度限制运行。",
        "",
        "新词表格式比旧离线 `Keywords: display` 多了指令、星号和显式 alia"
        "ses，所以原 R6 不限长最长8445 token不能直接与这里的实际bias词块比较；"
        "这里所有token均重新计算。",
        "",
        "## 3. 数据、口径与完整prompt计数",
        "",
        "EER 使用 v3 s1826 的125条录音/3889段，SpeechInsight 2"
        ".28.4 官方分段事件和 normalizer，736/8584；严格/宽松/原gene"
        "rated机会分母为161/283/73。OpenLong 使用 v2d_eurs@140"
        "0 H2 冻结输出，440条/44692段，冻结 E7 bbd5f52d3 normali"
        "zer，generated K可修 D+S 分母24671；不修 I。",
        "",
        "覆盖 covered 仅统计预先固定 oracle 内的错误；fixed 是表能覆盖的所有"
        "既有错误，可能包括 raw 历史可支持但未被标为完整历史正确实体的机会。上限用 fixed"
        " 扣原错误，不把 coverage 分子偷换成实际修复数。严格要求完整 canonical"
        " 实体与完整别名相等；宽松只要内容词交集，不把多个散词拼成严格实体。",
        "",
        "表写法正确率只评实际 display 是否在整条参考中出现；条目正确率允许其中任一实际呈现"
        " alias 正确。错条目比例=1−条目正确率。错表暴露/千参考词是各段错 concept"
        " 展示次数，不是错误概率；既有输出错词复现/千参考词是冻结输出与当时错表的重合量，不证明热"
        "词引起了照抄。",
        "",
        "tokenizer 使用 v2d_eurs@1400；三模型 tokenizer.json"
        "、tokenizer_config.json、vocab.json、merges.txt "
        "SHA一致，见 tokenizer-comparison.json。两目标 checkpo"
        "int 的 processing_qwen3_5_audio.py 和 preproces"
        "sor_config.json 指纹一致，见 processor-audit.json。",
        "",
        "完整prompt预算不是仅估计词块长度：按 processor 源码对 `<audio>`"
        " 分片tokenize，音频embedding数量另计。EER只读取125个WAV头（均1"
        "6kHz），结合冻结段边界，按 frame=(samples−400)//160+1、em"
        "bed=ceil(frame/8)计算，不读取波形或运行声学特征提取；OpenLong直接"
        "复用逐段 context_audit 实际 prompt_tokens，扣掉原H2文本再加"
        "新bias完整文本。最大词块与最大完整prompt分别追踪，不能假设出现在同一段。",
        "",
        "### 全部历史核实",
        "",
    ]
    segment_rows = []
    for data, aggregate in ((eer, "v3"), (long, "OpenLong")):
        for dataset, counts in data["segments"].items():
            if dataset != aggregate:
                segment_rows.append([dataset, counts["recordings"], counts["segments"], counts["max_segments"]])
    lines += [
        table(["子集", "录音数", "段数", "单录音最多段"], segment_rows),
        "",
        "EER 最大164段、OpenLong最大298段，均严格小于1000，三条件的H1000确实等于全部已有历史；不使用基线不支持的H=-1。",
        "",
    ]
    for title, data, aggregate, metric, denominator in (
        ("4. EER v3 s1826", eer, "v3", "EER", 161),
        ("5. OpenLong v2d_eurs@1400", long, "OpenLong", "WER", 24671),
    ):
        settings = data["datasets"][aggregate]
        baseline = settings["B1"]
        rows, costs, bounds = [], [], []
        for key, value in settings.items():
            display = 100 * value["display_correct_entries"] / value["entries"]
            coverage = ratio(value["covered_strict"], denominator)
            rows.append(
                [
                    NAMES[key],
                    coverage,
                    f"{value['covered_loose']}/283" if aggregate == "v3" else "同严格",
                    f"{value['generated_covered']}/73" if aggregate == "v3" else "—",
                    f"{value['fixed_strict']}/{value['fixed_loose']}",
                ]
            )
            costs.append(
                [
                    NAMES[key],
                    f"{display:.2f}%",
                    f"{value['wrong_pct']:.2f}%",
                    f"{value['mean_entries']:.2f}/{value['max_entries']}",
                    value["max_tokens"],
                    value["max_full_tokens"],
                    ratio(value["prompts_over_4096"], value["prompts"]),
                    ratio(value["full_over_4096"], value["prompts"]),
                    f"{value['wrong_exposure_per_1k']:.2f}/{value['observed_wrong_copies_per_1k']:.3f}",
                ]
            )
            children = [items[key] for scope, items in data["datasets"].items() if scope != aggregate]
            before = sum(child["before"] for child in children) / len(children)
            after = sum(child["after_strict"] for child in children) / len(children)
            loose = sum(child["after_loose"] for child in children) / len(children)
            bounds.append(
                [
                    NAMES[key],
                    transition(value["before"], value["after_strict"], metric),
                    transition(before, after, metric),
                    transition(before, loose, metric),
                ]
            )
        lines += [
            f"## {title}",
            "",
            "仅T1000表示已执行max_terms但未启用4096保护；保护后为新实现实际预算。B1始终为原始实现、无保护。",
            "",
            table(["条件", "严格覆盖", "宽松覆盖", "原generated覆盖", "fixed严/宽"], rows),
            "",
            "### 条目和长度代价",
            "",
            table(
                [
                    "条件",
                    "display正确率",
                    "错条目比例",
                    "平均/最大concept数",
                    "最长词块token",
                    "最长完整prompt token",
                    "词块>4096段",
                    "完整>4096段",
                    "错表暴露/既有输出错词复现（每千词）",
                ],
                costs,
            ),
            "",
            "### 理想上限",
            "",
            table(["条件", "实体/词数加权，严格", "子集等权，严格", "子集等权，宽松"], bounds),
            "",
        ]
        if baseline["full_over_4096"]:
            proposed = ((baseline["max_full_tokens"] + 127) // 128) * 128
            lines += [
                "**B1 可执行性警告：上表 B1 上限假设冻结轨迹所有段都可继续评价；"
                "它不是旧代码在4096预算下能完整跑完的分数。旧代码遇到任一超限段会报错，"
                "不能把失败录音静默丢掉后仍按完整三集比较。**",
                "",
                f"仅配置备选（未执行、需批准）：旧checkout设置data.max_prompt_length={proposed}，"
                f"覆盖本冻结轨迹最大{baseline['max_full_tokens']} token，并核验"
                f"data.max_model_length={proposed}+768={proposed + 768}及vLLM容量。"
                "这会改变B1的4096输入预算，必须单独注明；新生成历史仍可能不同，不能保证实际解码不再超限。",
                "",
            ]
        lines.append(
            "OpenLong主结果采用三集等权；词数加权列仅用于审计，严格/宽松在此相同。"
            if aggregate == "OpenLong"
            else "EER主报告同时列实体加权与五集等权；宽松只是更乐观的词级提示上限。"
        )
        lines += ["", "### 4096保护触发", ""]
        for key in ("B2", "B3"):
            before, after = settings[key + "-unprotected"], settings[key]
            lines.append(
                f"- {NAMES[key]}：词块原本超限{ratio(before['prompts_over_4096'], before['prompts'])}；"
                f"完整prompt原本超限{ratio(before['full_over_4096'], before['prompts'])}；"
                f"实际删词保护触发{ratio(after['budget_pruned_prompts'], after['prompts'])}，"
                f"保护后完整超限{after['full_over_4096']}段。"
            )
        lines += [
            f"- B1 原始实现：完整prompt超限{ratio(baseline['full_over_4096'], baseline['prompts'])}；"
            "旧代码超限时抛ValueError，不自动截断或丢段。若OpenLong需处理，应先请求批准提高"
            "旧代码prompt预算并检查模型容量，或另行定义带删词适配的B1，不能静默改基线。",
            "",
        ]
    lines += [
        "## 6. 解释、配置影响和风险",
        "",
        "EER R4不限表和T1000保护后均54/161；R6不限表单测75/161，T1000"
        "降为74/161，再加完整4096保护降为73/161。保护不是免费保持召回；必须用保护后"
        "的73而不是75汇报B3的离线上限。R6比R4多普通名词、名词短语和连接短语，覆盖更高，但"
        "词表和错表暴露更大；五集等权上限也不保证随micro覆盖单调改善。",
        "",
        "当前证据不支持把新规则预先称为更好的解码策略：EER保护后R4与R6的五集等权严格上限"
        "几乎相同（20.4161与20.4130），而OpenLong原bias覆盖23435，高于R6的19702和"
        "R4的9264。R4主要减少词表代价；R6在更高覆盖和更多错表暴露之间折中，实际效果仍待GPU"
        "解码。主人指定T1000保持不变，不另行推荐M。",
        "",
        "原bias与R4并非包含关系：原bias纳入COMMON_WORDS以外的普通小写词、过滤"
        "纯数字、连续大写短语最多3词且不单独发射其组成单词；R4使用更严格的低词频/名称候选和5词"
        "大写片段，额外发射人名单词别名并做头衔/所有格/连字符/数字处理。具体差集各10例见原re"
        "port.md和representative-examples.json。",
        "",
        "以下已有配置将由原bias切换为默认r4并增加4096保护，只列出，未修改；路径公共前缀为"
        " plugins/phimm/src/recipe/phimm/config/v2611_"
        "dev/earnings/prompt_ctx/：",
        "",
        "- remax_earnings_short_contiguous23_full_bias.yaml",
        "- remax_earnings_short_contiguous23_bias_history2.yaml",
        "- remax_contig5_bias_h4.yaml",
        "- remax_earnings_short_random_merge23_full_bias.yaml",
        "- remax_earnings_short_random_merge23_prev_bias.yaml",
        "- remax_earnings_short_random_merge23_prev_bias_unfiltered.yaml（继承bias，旧filter=false不再控制新规则）",
        "",
        "同目录 remax_earnings_short_contiguous23_text_hi"
        "story2.yaml 和 remax_earnings_short_contiguous"
        "5_text_history4.yaml 虽继承bias基类，但显式覆盖mode=text"
        "，因此不改变其text路径。",
        "",
        "bias替换而非叠加text历史。训练run中bias相对text的历史观察不能由离线热词"
        "覆盖反驳，必须由ExpManager实际B1/B2/B3解码验证；本任务不训练、不加入te"
        "xt_bias、不重跑A。",
        "",
        "## 7. 测试、依赖、启动和GPU时",
        "",
        "293 passed in 49.97s，远程单CPU、nice19、CUDA_VISIB"
        "LE_DEVICES为空；测试包括逐段提取Counter与冻结R4/R6一致、逐段词表集合"
        "一致及54/75覆盖、最近排序与窗口、max_terms、全prompt4096删词和计数"
        "、无词仍超限报错、text/off原行为、六份Hydra配置。日志r4r6-tests.l"
        "og；ruff和git diff --check均通过。测试命令与冻结fixture说明见"
        "下节。",
        "",
        "报告提交的全仓pre-commit检查发现基线已有的3类失败：5篇docs缺Last updated、"
        "3个既有文件缺license、8个既有tests路径违反布局规则；没有修改这些无关文件。"
        "报告提交仅跳过check-docs-time-info/check-license/validate-structure三个"
        "既有失败hook，其余hook照常执行。",
        "",
        "训练/评测镜像原生都缺wordfreq和NLTK语料，评测镜像原生nltk还是3.9.3，"
        "不能直接使用。完整bundle为本机和remax-segcf-a1-n1-critical"
        "-0的 /tmp/bias-r4r6-runtime-complete.tar.gz，SH"
        "A256=e01d31898d36d0898d203b208df9f3168a97d87d"
        "13c4cd3094414e85a982f33c；固定nltk3.9.2、wordfreq"
        "3.1.1、rapidfuzz3.14.3，附tagger与WordNet。训练节点严格p"
        "reflight通过，见training-runtime-ready.json；原评测节点"
        "曾校验通过但现已销毁，新节点必须重新分发并在每个Ray worker内校验，不能把过去的r"
        "eady视作新节点可用。",
        "",
        "完整运行命令、六份配置路径、B1旧checkout隔离、bundle安装和启动前校验见de"
        "code-runbook.md。EER B2/B3 config-name分别为eval_"
        "eer_bias_b2_r4和eval_eer_bias_b3_r6，已在3068ccb1"
        "f交付。OpenLong配置为eval_openlong_bias_b2_r4和eval_"
        "openlong_bias_b3_r6，仅EER实际正收益才跑；OpenLong新结果仍必"
        "须回送冻结E7normalizer重评分。",
        "",
        "GPU时只是预估、不是本次测量：EER B1/B2各0.8–2 GPUh、B3为1–2.5"
        " GPUh，总2.6–6.5 GPUh；B1已完成，剩B2/B3预留1.8–4.5 GPU"
        "h。条件性OpenLong B1为7–10、B2为6–9、B3为8–13 GPUh，总21"
        "–32 GPUh。历史锚点为8×H100 OpenLong H2三集40.34分钟=5.3"
        "8 GPUh，长prompt prefill与R6 CPU成本另加余量；实际吞吐待ExpM"
        "anager记录。本worker GPU时为0。",
        "",
        "## 8. 产物与复现",
        "",
        "- simulate_r4r6.py：复用冻结prepared和原生snapshot，实现B1以及新采选器T1000前后保护；不加载模型。",
        "- eer/openlong-r4r6-summary.json：完整逐子集/加权统计；r4r6-all-metrics.csv为方便审计的扁平表。",
        "- eer/openlong-r4r6-progress.json：必须finished=total，分别125和440；run.log为过程日志。",
        "- eer/openlong-r4r6-maxima.json.gz：逐子集每条件词块/完"
        "整prompt极值的真实prompt、录音、段号和audio embedding数。",
        "- eer/openlong-r4r6-normalization.json.gz：本次新"
        "增display和aliases的冻结normalizer结果；eer-wave-head"
        "er-audit.json记录125个WAV头。",
        "- processor-audit.json、tokenizer-comparison.j"
        "son和r4r6-validation.json：processor/toke"
        "nizer/评分器/normalizer指纹与资源限制。",
        "- simulate_r4r6-executed.py.gz保存远程实际执行的源码原样字节，SHA对应"
        "r4r6-validation.json；提交时formatter仅调整顶层import顺序和空白，"
        "可读版simulate_r4r6.py与执行快照在顶层import顺序归一后AST相同，"
        "见source-format-audit.json。生产代码未被格式化或再次修改。",
        "",
        "远程先bls选Running节点，不恢复Paused pool；本次使用remax-seg"
        "cf-a1-n1-critical-0，最终限CPU120/121两核、nice19、ionice3、"
        "各进程单线程，EER/OpenLong串行、录音间最多2进程并行。"
        "缓存/双核版本完整EER的1200项统计与原单核版本完全一致，"
        "253.18秒降为106.59秒，见r4r6-optimization-parity.json。"
        "测试短时使用同节点CPU121、nice19，没有改训练代码、安装共享环境或占用GPU。",
        "",
        "```bash",
        "cd /tmp/bias-mode-hotword-sim-20261215",
        "export PYTHONPATH=/tmp/dynamic-hotword-rules-"
        "v2-20261215/deps:/tmp/hotword-route-20261215/"
        "deps:/tmp/bias-r4r6-code/plugins/phimm/src",
        "export NLTK_DATA=/tmp/dynamic-hotword-rules-v2-20261215/nltk_data",
        "export DOTNET_ROOT=/tmp/eer-history-keyword-oracle-20261215/pack/dotnet",
        "export DOTNET_PROCESSOR_COUNT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1",
        "export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=",
        "for suite in eer openlong; do",
        "  nice -n 19 ionice -c 3 taskset -c 120,121 uv ru"
        "n --no-project --python /opt/conda/bin/python"
        ' simulate_r4r6.py --suite "$suite" --jobs 2',
        "done",
        "```",
        "",
        "源snapshot SHA必须47ae104b674736236296e2fffc0e33"
        "e500fdbd0cf884b26132d142443f4e3a17；EER GetMet"
        "rics SHA必须329cce87466c14b8d97a5bc05d665ebb360"
        "80601ac6057617b65aa260d3ad920。模拟脚本需要原报告脚本、相同可"
        "信prepared和冻结JSONL/audio header访问；大缓存不入git，禁止读"
        "取不可信pickle。",
        "",
        "定向测试在bundle环境设置HOTWORD_FROZEN_ROOT=/tmp/dynam"
        "ic-hotword-rules-v2-20261215，再用uv run --no-pr"
        "oject --python /opt/conda/bin/python -m pytes"
        "t plugins/phimm/tests/test_hotword_rules.py p"
        "lugins/phimm/tests/test_agent_loop.py plugins"
        "/phimm/tests/test_context_prompt.py plugins/p"
        "himm/tests/test_bias_eval_configs.py -q --tb="
        "short。不提供冻结fixture时两项逐段回归会skip，不能把skip说成54/75"
        "验证通过。",
        "",
        "最终报告仅从已返回摘要生成：uv run --no-project --python 3."
        "12 python reports/bias-mode-hotword-sim-20261"
        "215/render_implementation_report.py。不在本机重跑大规模"
        "模拟。",
    ]
    (ROOT / "implementation-report.md").write_text("\n".join(lines) + "\n")
    rows = []
    for suite, data in (("EER", eer), ("OpenLong", long)):
        for dataset, settings in data["datasets"].items():
            for condition, metrics in settings.items():
                rows.append({"suite": suite, "dataset": dataset, "condition": condition, **metrics})
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with (ROOT / "r4r6-all-metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
