from crpuc.tokenizer import ClusterTokenizer
from crpuc.tokenization.khmer_kcc import segment_kcc


def test_vocab_loads_2101():
    tok = ClusterTokenizer()
    assert len(tok) == 2101


def test_special_ids_match_shipped_vocab():
    tok = ClusterTokenizer()
    # Netra's shipped vocab: pad=0, unk=1, sos=2, eos=3
    assert tok.pad_idx == 0
    assert tok.unk_idx == 1
    assert tok.sos_idx == 2
    assert tok.eos_idx == 3


def test_encode_has_sos_eos_wrapped():
    tok = ClusterTokenizer()
    ids = tok.encode("ក")
    assert ids[0] == tok.sos_idx
    assert ids[-1] == tok.eos_idx
    assert len(ids) == 3


def test_roundtrip_simple_khmer():
    tok = ClusterTokenizer()
    text = "ក្រុង"
    assert tok.decode(tok.encode(text)) == text


def test_roundtrip_longer_line():
    tok = ClusterTokenizer()
    text = "ភ្នំពេញជារាជធានីនៃប្រទេសកម្ពុជា"
    assert tok.decode(tok.encode(text)) == text


def test_coeng_is_atomic_in_vocab():
    """The whole point of the cluster vocab: coeng+subscript is one token."""
    tok = ClusterTokenizer()
    ids = tok.encode("ក្រ")  # ក + U+17D2 + រ
    body = ids[1:-1]
    # either the whole cluster "ក្រ" is one id, or it decomposed; must not be
    # the naive per-codepoint 3-id split of a token that exists in the vocab.
    assert len(body) >= 1
    if "ក្រ" in tok.char2idx:
        assert len(body) == 1


def test_kcc_segmentation():
    segs = segment_kcc("សាលាក្តី")
    assert len(segs) == 3
    assert "".join(segs) == "សាលាក្តី"


def test_kcc_keeps_coeng_with_subscript():
    segs = segment_kcc("ក្រ")
    assert len(segs) == 1


def test_decode_strips_pad_and_stops_at_eos():
    tok = ClusterTokenizer()
    ids = [tok.sos_idx, tok.char2idx["ក"], tok.eos_idx, tok.char2idx["ខ"]]
    assert tok.decode(ids) == "ក"
