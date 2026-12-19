# MOSS 输出格式回退（只推理）

从保存的 vLLM、90 s、M3b `details.raw.jsonl` 及其原始 `config.*.json` 出发：

```bash
python -m vibevoice_asr.moss.format_fallback \
  --raw /internal/PX/r1/w0/decode/details.raw.jsonl \
  --config /internal/PX/r1/w0/decode/config.original.json \
  --model /internal/models/moss \
  --output /internal/PX-format-fallback/r1/w0/decode/details.raw.jsonl
python -m vibevoice_asr.moss.session_merge \
  "/internal/PX-format-fallback/r1/w*/decode/details.raw.jsonl" \
  --campplus /internal/models/campplus.bin \
  --out-m2 /internal/PX-format-fallback/r1/link-m2 --thresholds 0.4
python -m vibevoice_asr.moss.convert \
  "/internal/PX-format-fallback/r1/w*/decode/details.raw.jsonl" \
  /internal/PX-format-fallback/r1/details.jsonl \
  --speaker-map /internal/PX-format-fallback/r1/link-m2/speaker_map.thr0.4.json
```

`--path-map OLD=NEW` 可重定位原始音频，不改变输入保存的 `audio_path`。
每个原始窗口仅在非空但没有有效段，或丢弃的非空白字符数不少于总数一半时触发。
字符覆盖直接追踪 vendored 官方 streaming parser 的有效段源文本范围；不修改 parser，
不使用正则另定义合法语法，也不把合法时间戳和 speaker 标记算作丢弃字符。
`clean_text` 后只含事件标签的段不算有效语音段，纯空白输出不触发。

失败窗按 30 s 切分，末窗不足 90 s 时只解码实际存在的子窗，最后一段可不足 30 s。
每个子窗使用原父窗口同一份 M3b 音频 prefix 和保存的完整 prompt；仍是 greedy、同 seed、
同 token/context 限制。保留原始父窗口和所有后续原始记忆记录，因此不会因为修复输出而
改变后续合格窗口的 prefix。没有失败窗口的录音不加载模型、不读取音频。

子窗保存在父窗口的 `format_fallback` 中，父窗口原字段不改。子窗的 `index` 从该录音
原始最大窗口编号之后分配，互不冲突。M2 把子窗作为独立 cannot-link 单元，阈值为 0.4；
同一个子窗的 speaker 不合并，不同子窗允许关联。转换仍按原有 midpoint/prefix 规则
去掉 prefix 段。子窗再次不合格不递归，仍保留可解析部分；没有伪造 `S01`。
含回退的录音必须显式提供 M2 speaker map，不支持 M3c 或无 map 的转换。

输出路径必须不存在；中断后不要直接重用不完整产物。receipt 保存输入、配置、输出 SHA256
和 worker wall time；配置和 gated 数据仅内部使用，不应提交原始数据或凭据。
`format_fallback_generate_s` 是增量生成时间，`generate_s` 包括原解码和回退；转换后的
`generated_tokens` 包括原始尝试和重试。GPU 时间需要另计模型加载、M2 和资源占用。

定向 CPU 测试：

```bash
PYTHONPATH=plugins/vibevoice_asr/src .venv/bin/pytest -q \
  plugins/vibevoice_asr/tests/test_moss_format_fallback.py \
  plugins/vibevoice_asr/tests/test_moss_session_merge.py \
  plugins/vibevoice_asr/tests/test_moss_memory.py \
  plugins/vibevoice_asr/tests/test_moss_format.py
```
