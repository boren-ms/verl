"""在远程 CPU 上用生产代码渲染 C2 的真实历史词表示例。"""

import json
from pathlib import Path
from types import SimpleNamespace

from tokenizers import Tokenizer

from recipe.phimm.agentic.context_prompt import ContextPrompt, append_context
from recipe.phimm.reward.asr_response import get_hyp_text


def main():
    root = Path("/tmp/bias-hotword-diagnosis-20261216")
    result = Path("/tmp/bias-r6w-implementation-20261216")
    tokenizer = Tokenizer.from_file("/tmp/dynamic-hotword-rules-v2-20261215/v3-tokenizer/tokenizer.json")
    adapter = SimpleNamespace(encode=lambda text, **kwargs: tokenizer.encode(str(text), **kwargs).ids)
    for line in (root / "B2.jsonl").open():
        row = json.loads(line)
        if row["asr_data_source"] != "medical":
            continue
        detail = json.loads(row["asr_detail"])
        context = ContextPrompt(
            "bias", bias_selector="r6w", bias_format="moe", max_history=1000, max_terms=1000, tokenizer=adapter
        )
        for segment, output in enumerate(detail["segment_outputs"]):
            if segment > 0 and context.entries:
                messages = append_context(detail["prompt"], context.prompt, "moe")
                user = next(message["content"] for message in reversed(messages) if message["role"] == "user")
                result.joinpath("c2-user-prompt.txt").write_text(user + "\n")
                result.joinpath("c2-example.json").write_text(
                    json.dumps(
                        {
                            "dataset": row["asr_data_source"],
                            "recording": str(detail["extra_info"]["id"]),
                            "segment": segment,
                            "messages": messages,
                            "terms": len(context.entries),
                            "dropped": context.prompt.dropped,
                            "user_text_tokens": len(adapter.encode(user, add_special_tokens=False)),
                            "history_source": "B2 冻结输出；不是 C2 GPU 解码轨迹",
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n"
                )
                print(user)
                return
            context.observe(get_hyp_text(output))
    raise ValueError("未找到可渲染的 medical 历史段")


if __name__ == "__main__":
    main()
