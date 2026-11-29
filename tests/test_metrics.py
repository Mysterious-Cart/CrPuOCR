from crpuc.metrics import (
    aggregate,
    char_error_rate,
    coeng_survival,
    count_coeng,
    edit_distance,
    word_error_rate,
)


def test_edit_distance_identical():
    assert edit_distance("ក្រុង", "ក្រុង") == 0


def test_edit_distance_one_sub():
    assert edit_distance("abc", "abd") == 1


def test_edit_distance_insert_delete():
    assert edit_distance("abc", "abxc") == 1
    assert edit_distance("abc", "") == 3
    assert edit_distance("", "abc") == 3


def test_cer():
    assert char_error_rate("abcd", "abcd") == 0.0
    assert char_error_rate("abcd", "abce") == 0.25
    assert char_error_rate("", "") == 0.0
    assert char_error_rate("", "x") == 1.0


def test_wer():
    assert word_error_rate("a b c", "a b c") == 0.0
    assert word_error_rate("a b c", "a b d") == 1 / 3


def test_count_coeng():
    # ក្រ = ក + U+17D2 + រ  -> one coeng
    assert count_coeng("ក្រ") == 1
    assert count_coeng("ក្រុង") == 1
    assert count_coeng("ក") == 0


def test_coeng_survival():
    ref = "ក្រ"
    assert coeng_survival(ref, "ក្រ") == 1.0
    assert coeng_survival(ref, "ក") == 0.0          # subscript dropped
    assert coeng_survival("ក", "ខ្ញ") == 1.0        # no ref coeng -> 1.0


def test_aggregate():
    refs = ["ក្រុង", "ខ្ញុំ"]
    hyps = ["ក្រុង", "ខ្ញ"]
    m = aggregate(refs, hyps)
    assert m.n == 2
    assert 0.0 <= m.cer <= 1.0
    assert m.exact == 0.5
    assert 0.0 <= m.coeng <= 1.0
