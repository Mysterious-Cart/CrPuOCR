import torch

from crpuc.model.pos import PositionalEmbed2D


def test_forward_shape():
    pos = PositionalEmbed2D(d_model=16, max_h=32, max_w=64)
    field = pos(4, 10)
    assert field.shape == (4, 10, 16)


def test_forward_flat_matches_reshape():
    pos = PositionalEmbed2D(d_model=8, max_h=32, max_w=64)
    field = pos(3, 5)
    flat = pos.forward_flat(3, 5)
    assert flat.shape == (15, 8)
    assert torch.allclose(flat, field.reshape(-1, 8))


def test_extrapolates_beyond_table_size():
    pos = PositionalEmbed2D(d_model=8, max_h=4, max_w=4)
    field = pos(9, 17)  # larger than tables -> must bilinearly resize, not crash
    assert field.shape == (9, 17, 8)
    assert torch.isfinite(field).all()


def test_separable_structure():
    """pos[h,w] should equal h-row term + w-column term."""
    pos = PositionalEmbed2D(d_model=6, max_h=16, max_w=16)
    field = pos(3, 4)
    emb_h = pos._resize(pos.table_h, 3)  # (6,3)
    emb_w = pos._resize(pos.table_w, 4)  # (6,4)
    expected = emb_h.t()[:, None, :] + emb_w.t()[None, :, :]
    assert torch.allclose(field, expected, atol=1e-6)
