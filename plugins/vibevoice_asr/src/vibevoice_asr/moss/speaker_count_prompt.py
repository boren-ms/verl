"""D3 的窗级人数清单与官方消息的最小追加。"""

import copy
import math


def count_speakers(words, offset, length):
    """Count reference speakers with positive speech overlap with the actual audio window."""
    stop = offset + length
    return len(
        {
            str(speaker)
            for start, end, speaker, text in words
            if str(text).strip() and min(float(end), stop) > max(float(start), offset)
        }
    )


def add_speaker_count(messages, count):
    """Preserve every official message field; append exactly one sentence to its text item."""
    if type(count) is not int or count < 1:
        raise ValueError("Speaker count must be a positive integer")
    result = copy.deepcopy(messages)
    texts = [
        item
        for message in result
        if message["role"] == "user"
        for item in message["content"]
        if item.get("type") == "text"
    ]
    if len(texts) != 1:
        raise ValueError("Expected exactly one official user text item")
    texts[0]["text"] += f"这段音频共有 {count} 位说话人。"
    return result


def window_count(plan, index, offset, length):
    item = plan[index]
    if (
        item["index"] != index
        or not math.isclose(item["offset"], offset, abs_tol=1e-4)
        or not math.isclose(item["length"], length, abs_tol=1e-4)
    ):
        raise ValueError("Count manifest does not match the actual audio window")
    count = item["speakers"]
    if type(count) is not int or count < 1:
        raise ValueError("No valid positive reference speaker count")
    return count
