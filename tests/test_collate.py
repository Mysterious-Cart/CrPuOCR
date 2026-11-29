import torch

from crpuc.data.collate import (
    LengthBucketedBatchSampler,
    TokenBudgetBatchSampler,
    make_padding_mask,
    pad_tokens,
)
from crpuc.model.patchify import choose_downsample_factor, tokens_per_sample


def test_pad_tokens_basic():
    seqs = [torch.randn(3, 4), torch.randn(5, 4)]
    padded, lengths = pad_tokens(seqs)
    assert padded.shape == (2, 5, 4)
    assert lengths.tolist() == [3, 5]
    assert torch.allclose(padded[0, :3], seqs[0])
    assert (padded[0, 3:] == 0).all()


def test_make_padding_mask():
    lengths = torch.tensor([2, 4])
    mask = make_padding_mask(lengths, max_len=4)
    assert mask.shape == (2, 4)
    assert mask[0].tolist() == [False, False, True, True]
    assert mask[1].tolist() == [False, False, False, False]


def test_length_bucketed_sampler_covers_all_indices():
    sizes = [(32, 64 + 16 * i) for i in range(20)]
    sampler = LengthBucketedBatchSampler(sizes, batch_size=4, shuffle=False)
    seen = [i for batch in sampler for i in batch]
    assert sorted(seen) == list(range(20))


def test_token_budget_respects_budget():
    sizes = [(32, 200 + 40 * i) for i in range(30)]
    budget = 2048
    sampler = TokenBudgetBatchSampler(sizes, batch_tokens=budget, max_images=64, shuffle=False)
    for batch in sampler:
        total = 0
        for i in batch:
            h, w = sizes[i]
            f = choose_downsample_factor(h, w, 8, 1024)
            total += tokens_per_sample(h, w, 8, f)
        # a single sample may exceed budget on its own; only assert when >1 sample
        if len(batch) > 1:
            assert total <= budget


def test_token_budget_respects_max_images():
    sizes = [(32, 64)] * 200  # tiny lines, all cheap
    sampler = TokenBudgetBatchSampler(sizes, batch_tokens=10**9, max_images=8, shuffle=False)
    for batch in sampler:
        assert len(batch) <= 8
