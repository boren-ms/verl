"""从冻结的逐设置结果生成中文报告与完整指标表。"""

import csv
import gzip
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CORPORA = ("banking", "medical", "shiproom", "product", "meetings")
LONG_CORPORA = ("earnings21", "earnings22", "coraal")
SETTINGS = ["R2", "R4", *[f"bias-H{history}-T{terms}" for history in (2, 4, 1000) for terms in (-1, 50, 100, 200)]]


def load(name):
    path = ROOT / name
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        return json.load(stream)


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |", *["| " + " | ".join(str(value).replace("|", "/").replace("\n", " ") for value in row) + " |" for row in rows]])


def label(setting):
    if setting in ("R2", "R4"):
        return setting + "（不限表长）"
    return setting.replace("bias-H", "H=").replace("-T-1", ", T=∞").replace("-T", ", T=")


def score(metric, before, after):
    gain = 100 * (1 - after / before) if before else 0
    return f"{metric} {before:.4f} → {after:.4f}（收益 {gain:.2f}%）"


def macro(summary, prefix, setting, field, corpora):
    return sum(summary[prefix + corpus][setting][field] for corpus in corpora) / len(corpora)


def examples():
    rows = load("eer-examples.json.gz")
    choices = {
        "bias_only": ["patients", "decay", "diagnosis", "infection", "patient", "lending", "genes", "joints", "fertility", "muscle"],
        "R4_only": ["doctor schlegel", "matt", "aaron", "doctor mobin master", "mobin", "doctor neinstein", "doctor", "doctor jampolis", "brad", "doctor hammond"],
    }
    reasons = {"matt": "bias 合并大写短语，不额外发射 Matt 单词/人名别名", "aaron": "bias 去标点得到 Aarons，不做名词所有格去 s", "mobin": "bias 只保留大写短语 Mobin Master，没有 Mobin 单词", "brad": "bias 合并大写短语，不额外发射 Brad 单词/人名别名"}
    selected = []
    output = []
    for direction, references in choices.items():
        output += ["### " + ("bias 能覆盖、R4 不能：10 个" if direction == "bias_only" else "R4 能覆盖、bias 不能：10 个"), ""]
        body = []
        for reference in references:
            item = next(row for row in rows if row["direction"] == direction and row["dataset"].startswith("v3/") and row["reference"] == reference)
            display = item["support"][0][1]
            candidates = [(index, text) for index, text in enumerate(item["history"]) if display in text]
            assert candidates, (reference, display)
            source_segment, text = candidates[-1]
            start = text.index(display)
            snippet = "…" + text[max(0, start - 45):start + len(display) + 60] + "…"
            reason = "普通小写内容词不在 COMMON_WORDS 中，bias 直接保留；R4 未将此前词形收入表" if direction == "bias_only" else reasons.get(reference, "R4 保留头衔短语并提供 dr→doctor 别名；bias 无此通用变体")
            evidence = {key: value for key, value in item.items() if key != "history"}
            evidence.update(source_segment=source_segment, source_text=text, reason=reason)
            selected.append(evidence)
            body.append([reference, display, item["dataset"].split("/")[1], f"{source_segment} → {item["segment"]}", item["recording"], reason, snippet])
        output += [table(["canonical 实体", "胜方表内 display", "子集", "来源段→错误段", "recording", "差别", "历史原文摘录"], body), ""]
    (ROOT / "representative-examples.json").write_text(json.dumps(selected, ensure_ascii=False, indent=2) + "\n")
    return output


def main():
    eer_full = load("eer-summary.json")
    long_full = load("openlong-summary.json")
    eer = eer_full["datasets"]
    long = long_full["datasets"]
    chosen = "bias-H1000-T200"
    best = "bias-H1000-T-1"
    main_item = eer["v3"][chosen]
    unlimited = eer["v3"][best]
    long_item = long["OpenLong"][chosen]
    long_before = macro(long, "", chosen, "before", LONG_CORPORA)
    long_after = macro(long, "", chosen, "after_strict", LONG_CORPORA)
    lines = [
        "# 现成 bias 上下文模式作为动态热词表：离线 CPU 模拟（2026-12-15）", "",
        "## 1. 结论与推荐", "",
        f"- 推荐初次受控解码探针采用 **`max_history: 1000` / `max_terms: 200`**，其余三个 filter 保持默认 true。它在本次所测有限 cap 中取得最大的 v3 严格/宽松覆盖：**{main_item["covered_strict"]}/161、{main_item["covered_loose"]}/283，generated {main_item["generated_covered"]}/73**；最大 bias 词块 {main_item["max_tokens"]} token。",
        f"- 不限表长的现成 bias 给出 **{unlimited["covered_strict"]}/161、{unlimited["covered_loose"]}/283、{unlimited["generated_covered"]}/73**，超过 R4 的 54/161、159/283、52/73，但其最大词块为 **{unlimited["max_tokens"]} token，单独已经超过 4096**，不能直接推荐原样使用。",
        f"- 推荐配置的 OpenLong generated K D+S 覆盖为 **{long_item["covered_strict"]}/24671**，三集等权理想上限为 **{score("WER", long_before, long_after)}**。所有收益均用 `1 − B/A`，不是实际新解码收益。",
        "- 现成 bias 不是 R4 的超集：它无 dr/doctor 头衔展开、无名词所有格别名、无独立的人名单词别名；连续大写短语最多 3 词，且合并后不再额外发射其中的单词。另一方面，它保留所有 COMMON_WORDS 以外的普通小写内容词，不要求低词频或 POS 名词标签。",
        "- `bias` 与 `text` 二选一。切到 bias 后不再保留前 2 段原文上下文；OpenLong 的 H2 指冻结输入解码的来源，不表示本次又把 H2 原文拼进 bias prompt。丢失原文历史后的真实识别影响，本次没有解码，不能从收集器覆盖推断。", "",
        "## 2. 数据、源码与计数口径", "",
        "- 直接 import 远程 `/root/code/verl/plugins/phimm/src/recipe/phimm/agentic/context_prompt.py` 的 `_bias_terms` 与 `ContextPrompt`，每条录音每组配置单独建状态；先读取原生 `state.terms` / `state.prompt` 评价当前段，再 `observe` 当前模型输出。没有重写抽词、规范化去重、最近出现排序、窗口淘汰或 bias prompt 渲染。",
        f"- 原生源码 SHA256 为 `{eer_full["context_sha256"]}`；只读快照为 `context_prompt_snapshot.py`。本实验最大 EER 录音 {eer_full["max_segments_per_recording"]} 段，OpenLong 最大 {long_full["max_segments_per_recording"]} 段，均小于 1000，所以 H=1000 确实等于全部已有历史。空响应也推进窗口。",
        "- 复用 ropefish 报告的 `collector.py`、`simulate_remote.py`、`evaluate.py`、`rules.py` 和可信 `*-prepared.pkl.gz`；R2/R4 都是出现 1 次即收、不截断、仅流式。R2 保留原近似拼写去重，R4 在其基础上增加数词序列与通用规范化别名；新增 bias 不改变基线。",
        "- EER：v3 step1826（主）和 Step40 SFT（A，对照），各 125 条、3889 段。完整 canonical 实体与段定位直接复用 gramma 事件，冻结 SpeechInsight 2.28.4 官方 GetMetrics；v3 为 736/8584，Step40 为 777/8584。官方二进制 SHA256 `329cce87466c14b8d97a5bc05d665ebb36080601ac6057617b65aa260d3ad920`。新候选写法也交给该二进制归一化，不用其他 normalizer 冒充。",
        "- 主集严格/宽松/原 generated 分母分别为 **161 / 283 / 73**；Step40 自身分母是 **187 / 313 / 108**，不可机械套用 v3 的分母。严格指某条完整规范化表条目与完整 canonical 实体一致；宽松只要一个内容词交集，不把多个散词拼成严格实体。",
        "- OpenLong：v2d_eurs@1400 H2，earnings21 / earnings22 / coraal 共 440 条、44692 段；冻结 E7 `bbd5f52d3` normalizer 与既有词级对齐。generated K 分母 24671 只包含历史 generated 内容词可支持的 D+S，I 不修。",
        "- `covered` 只统计固定历史 oracle 内的错误；`fixed` 是当前表能命中的全部原错误，可包括历史 raw 文本正确但没有被判作完整 COR 实体的机会。因此折算上限用 `fixed` 扣原错误，不用 coverage 分子偷换；严格/宽松折算分别报告。",
        "- 写法正确率：表中实际 display 用相应冻结 normalizer 后，是否完整出现在该录音参考中；只作事后评价，不反馈选词。R4 条目正确允许其通用别名命中，所以它的 display 正确率与条目正确率可不同；bias 没有额外别名，两者完全相同。", "",
        "## 3. EER 每设置覆盖", "",
    ]
    for model, title in (("v3", "v3 step1826 主集"), ("A", "Step40 SFT 对照")):
        rows = []
        for setting in SETTINGS:
            item = eer[model][setting]
            rows.append([label(setting), f"{item["covered_strict"]}/{item["oracle_strict"]}", f"{item["covered_loose"]}/{item["oracle_loose"]}", f"{item.get("generated_covered", 0)}/{item["generated_oracle"]}", f"{item["fixed_strict"]}/{item["fixed_loose"]}"])
        lines += ["### " + title, "", table(["配置", "严格覆盖", "宽松覆盖", "原 generated 覆盖", "fixed 严/宽"], rows), ""]
    lines += ["## 4. EER 每设置折算上限", "", "所有分数为百分率，展示 4 位小数；收益由未四舍五入的原始比例计算。实体加权为 micro，五个子集各占 1/5 为 macro。", ""]
    for model, title in (("v3", "v3 step1826 主集"), ("A", "Step40 SFT 对照")):
        rows = []
        for setting in SETTINGS:
            item = eer[model][setting]
            before = macro(eer, model + "/", setting, "before", CORPORA)
            rows.append([label(setting), score("EER", item["before"], item["after_strict"]), score("EER", item["before"], item["after_loose"]), score("EER", before, macro(eer, model + "/", setting, "after_strict", CORPORA)), score("EER", before, macro(eer, model + "/", setting, "after_loose", CORPORA))])
        lines += ["### " + title, "", table(["配置", "实体加权严格", "实体加权宽松", "五集等权严格", "五集等权宽松"], rows), ""]
    lines += ["## 5. OpenLong 每设置覆盖与三集等权上限", "", "D+S 严格/宽松条件相同；完整短语条目必须先在参考中正确，随后才允许用其内容词支持错误词。三集等权与按参考词数加权不可混用。", ""]
    rows = []
    for setting in SETTINGS:
        item = long["OpenLong"][setting]
        before = macro(long, "", setting, "before", LONG_CORPORA)
        rows.append([label(setting), f"{item["covered_strict"]}/24671", item["fixed_strict"], score("WER", before, macro(long, "", setting, "after_strict", LONG_CORPORA)), score("WER", item["before"], item["after_strict"])])
    lines += [table(["配置", "generated K 可修 D+S", "fixed D+S", "三集等权上限", "参考词加权（补充）"], rows), "", "## 6. 表代价、真实 token 极值与照抄暴露", "",
              "平均表长按所有段加权，包含首段空表。错条目比例与错条目暴露按归一化条目/别名正确性统计；实际 display 正确率另列。错暴露/千参考词 = 各段错条目数之和 / 参考词数 ×1000；既有错拷贝/千参考词 = 错条目在冻结当前段输出中完整出现次数 / 参考词数 ×1000。后者不是新 bias prompt 的因果效应，前者也不是独立错误计数。", "",
              "本次遍历 **全部实际表** 精确计 token 并取最大，不是仅数最大条目数那张表。bias 使用原生 `ContextPrompt.prompt`，即 `Pay extra attention to the following phrases/words: *a*, *b*.`；空表为零 token。R2/R4 使用原框架 `Keywords: display, ...`，不把存储用 normalized/alias 再双写入 prompt。", "",
              "tokenizer 来自 v2d_eurs@1400；四个核心文件 SHA256 与 v3 step1826、Step40 一致，沿用 `tokenizer-comparison.json` 并核对当前实际文件。`tokenizers` 后端与 `AutoTokenizer.encode(..., add_special_tokens=False)` 定向一致性测试通过。", "",
              "**4096 列只判断新增词块自身**。仅词块超过 4096 必定超限；未超不代表加上音频展开、任务文本、系统提示后完整多模态 prompt 一定不超。bias 会替换 text 历史，因此不能拿原 H2 整体 token 数直接相加；本报告没有伪造新的完整 prompt 长度。", ""]
    for scope, title, source in (("v3", "v3", eer), ("A", "Step40", eer), ("OpenLong", "OpenLong 合计", long)):
        rows = []
        for setting in SETTINGS:
            item = source[scope][setting]
            rows.append([label(setting), f"{item["display_precision_pct"]:.2f}%", f"{item["wrong_pct"]:.2f}%", f"{item["mean_entries"]:.2f}/{item["max_entries"]}", item["max_tokens"], "是" if item["max_tokens"] > 4096 else "仅词块未超", f"{item.get("prompts_over_4096", 0)}/{item["prompts"]}", f"{item["wrong_exposure_per_1k"]:.2f}/{item["observed_wrong_copies_per_1k"]:.2f}"])
        lines += ["### " + title, "", table(["配置", "display 正确率", "错条目比例", "平均/最大条目", "最大渲染 token", "词块超4096", "超限段数/总段数", "错暴露/既有错拷贝 每千词"], rows), ""]
    lines += ["## 7. bias 相对 R2/R4 多了/少了什么", "",
              "- 多：不要求大写、Zipf 低频、数字字母混合、POS 或名词词典，只要不在现成 COMMON_WORDS/filler 中就保留普通词；例如 patients、diagnosis、infection。COMMON_WORDS 是源码里的固定英语词集，不等同于 R2 的 COMMON，更不等同于 EER 评估 stopwords。",
              "- 少：纯数字被默认过滤，R4 的数字/数词序列不会原样进入 bias；大写连续短语最多 3 词，而 R2/R4 最多 5 词并发射独立词及人名首尾别名；bias 大写短语是贪心分组而非枚举子短语。小写多词实体也不会自动组合。",
              "- 少：没有 dr→doctor 等头衔展开、名词所有格去 s、连字符拆分后的附加别名；bias 的 `_key` 去标点只用于判等，不是 canonical 实体规范化。显示中保留内部连字符/版本点，不代表它增加了 R4 的通用别名。",
              "- 不同：bias 按最近出现取最新 display，规范化 key 精确去重，不按出现频次挑近似拼写代表。R2/R4 会把编辑距离近的拼写归成簇并挑代表，所以即使不给 bias 截断，双方也不是严格包含关系。",
              "- 现成去标点可能产生偶合：历史 `Colin\x27s` 被 bias 显示成 `Colins`，能匹配 canonical `colins`，但这不代表学习了正确名字映射。本报告仍只按冻结评分口径计数，不把这类命中包装成稳健实体识别。", "",
              "下面两组各 10 个均取 v3，比较 **H=1000、T=∞ 与同样一次即收、不限表长的 R4**，只用过去段；指严格完整实体命中差集，不是仅列出词形差别。代表例子不是推荐 T=200 的保证命中名单；cap/window 可能淘汰它们。来源及完整原文见 `representative-examples.json`，全部差集见 `eer-examples.json.gz`。", ""]
    lines += examples()
    lines += ["## 8. 推荐配置的边界", "",
              "```yaml", "asr:", "  context_aware:", "    enable: true", "    mode: bias", "    max_history: 1000", "    max_terms: 200", "    filter_common: true", "    filter_numbers: true", "    filter_fillers: true", "```", "",
              "推荐理由：在本次有限 cap 候选中，200 给出最好的 v3 覆盖，H=1000 可保留跨较远段重复的热词，同时硬限制表长；H=2/4 很便宜但遗忘损失明显。它并非严格覆盖压过 R4：v3 严格为 48 对 54，generated 为 48 对 52；这是用较小的实际表和更高写法正确率交换若干完整实体机会，而不是新收集器全面胜出。下一步应先验证完整多模态预算，再做受控新解码；不能把本报告的理想修复量当作去掉 H2 后的真实收益。", "",
              "## 9. 资源、验证与复现", "",
              "先执行 `zsh -ic bls`，只使用 Running 的 remax-segcf-a1-n1-critical-0；当时 load 约 15.5/128 CPU。所有大规模模拟及官方评分都在该节点 CPU120，nice19、ionice3、单线程、`CUDA_VISIBLE_DEVICES=`；EER/OpenLong 串行，不创建训练任务、不恢复 Paused pool、不占 GPU。环境管理用 uv，不改训练环境。", "",
              "```sh", "brix scp remax-segcf-a1-n1-critical-0 reports/bias-mode-hotword-sim-20261215/*.py reports/bias-mode-hotword-sim-20261215/run_cpu.sh :/tmp/bias-mode-hotword-sim-20261215/", "brix ssh remax-segcf-a1-n1-critical-0 bash /tmp/bias-mode-hotword-sim-20261215/run_cpu.sh", "uv run --no-project --python 3.12 python reports/bias-mode-hotword-sim-20261215/render_report.py", "```", "",
              "远程先决缓存位于 `/tmp/dynamic-hotword-rules-v2-20261215`、`/tmp/eer-history-keyword-oracle-20261215`、`/tmp/hotword-route-20261215`；复用路径和依赖详见 `run_cpu.sh`。prepared pickle 只可加载本实验可信冻结来源，未提交大体积 pickle、模型权重或完整原解码。", "",
              "- `test_bias.py`：10 项定向测试全部通过（4.958 秒；见 `tests.log`），覆盖真实渲染、text/bias 互斥、3 词大写分组、数字/filler、最新写法去重、空段窗口淘汰、cap、无头衔别名、当前段排除及 tokenizer 一致性。",
              "- `audit_results.py` / `validation.json`：32 组逐集 R2/R4 基线全部通过 13 字段严格回归并验证固定分母；224 组各 scope/设置的最大 token 表均已重放，核对原生 prompt、合法来源窗口、真实 tokenizer 和极值。EER 模拟耗时约 91 秒，OpenLong 约 668 秒。",
              "- `*-summary.json` / `all-metrics.csv`：每个设置、每个子集、每个聚合 scope 的覆盖、代价与上限原始计数；`*-hits.json.gz` 是逐事件命中，`*-maxima.json.gz` 是全量表遍历得到的最大 token 表与独立最大条目数。",
              "- `runtime-audit-current.json`：本次实际资源与源码/评分器/normalizer/cache SHA；`runtime-audit-previous.json`、`tokenizer-comparison.json` 和 `speechinsight_tools_manifest.json` 是沿用的冻结审计。",
              "- 未修改共享分支、未 push、未开 PR；只有本工作区报告目录的本地 commit。报告和脚本使用 AI 辅助，提交 PR 前仍需人类逐行复核并运行相关测试。", ""]
    (ROOT / "report.md").write_text("\n".join(lines))
    flat = [dict(scope=scope, setting=setting, **item) for source in (eer, long) for scope, settings in source.items() for setting, item in settings.items()]
    fields = ["scope", "setting", *sorted(set().union(*(row.keys() for row in flat)) - {"scope", "setting"})]
    with (ROOT / "all-metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(flat)
    print("报告完成", len(flat), "行完整指标")


if __name__ == "__main__":
    main()
