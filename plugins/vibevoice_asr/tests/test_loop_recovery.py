from vibevoice_asr import loop_recovery as lr


def test_detector_flags_long_repetition_only():
    d = lr.RepetitionDetector()
    d.text = '[{"Start":0,"End":1,"Speaker":0,"Content":"hello there, how are you doing today"},'
    assert d.check()[0] is False
    d.text += '{"Start":1,"End":2,"Speaker":1,"Content":"' + "yeah, " * 40
    looping, good_end = d.check()
    assert looping and good_end < len(d.text)


def test_loop_state_rolls_back_to_segment_boundary_window_before_end():
    seg = '{"Start":%d,"End":%d,"Speaker":0,"Content":"segment number %d with some words"},'
    text = "[" + "".join(seg % (i, i + 1, i) for i in range(40))
    state = lr.LoopState("")
    _, looping = state.update(text)
    assert not looping
    assert text[: state.safe_len].endswith("},")
    assert len(text) - state.safe_len >= lr.WINDOW
    loop_text = text + '{"Start":40,"End":41,"Speaker":0,"Content":"' + "no no no no " * 60
    _, looping = state.update(loop_text)
    assert looping
    assert loop_text[: state.safe_len] == text[: state.safe_len]


def test_clean_continuation_matches_upstream_cases():
    assert lr.clean_continuation('[{"Start":1}') == '{"Start":1}'
    assert lr.clean_continuation('},{"Start":1}') == '{"Start":1}'
    assert lr.clean_continuation('{"2.99,"End":3}') == '{"Start":2.99,"End":3}'
    assert lr.clean_continuation("}]") == "}]"


class MergedTokenizer:
    """Token 0 is special (''); token 1 is the merged string '"},{'; others are chars."""

    def decode(self, ids, skip_special_tokens=True):
        return "".join("" if i == 0 else '"},{' if i == 1 else chr(i) for i in ids)


def test_prefix_token_ids_backs_off_to_clean_token_boundary():
    tok = MergedTokenizer()
    ids = [0] + [ord(c) for c in '[{"C":"a'] + [1] + [ord(c) for c in '"C":"b']
    text = tok.decode(ids)
    target = text[: text.index("},") + 2]  # safe boundary falls inside the merged '"},{' token
    got, kept = lr.prefix_token_ids(tok, ids, target)
    assert got[0] == 0 and kept == '[{"C":"a' and target.startswith(kept)
    full, kept = lr.prefix_token_ids(tok, ids, text)
    assert full == ids and kept == text
