import itertools

import torch

from lilnormalizer import taxonomy as tx
from lilnormalizer.model import CRF


def legal(path):
    if path[0] not in tx.ALLOWED_START or path[-1] not in tx.ALLOWED_END:
        return False
    ok = set(tx.allowed_transitions())
    return all((a, b) in ok for a, b in zip(path, path[1:]))


def path_score(crf, em, path):
    t, s, e = crf._params()
    sc = s[path[0]] + em[0, path[0]]
    for k in range(1, len(path)):
        sc = sc + t[path[k - 1], path[k]] + em[k, path[k]]
    return sc + e[path[-1]]


def make():
    torch.manual_seed(0)
    crf = CRF(5)
    with torch.no_grad():
        crf.trans.normal_()
        crf.start.normal_()
        crf.end.normal_()
    return crf


def test_forward_and_viterbi_match_brute_force():
    crf = make()
    B, L = 3, 5
    em = torch.randn(B, L, 5)
    lengths = [5, 3, 1]
    mask = torch.zeros(B, L, dtype=torch.bool)
    for b, n in enumerate(lengths):
        mask[b, :n] = True
    vit = crf.viterbi(em, mask)
    for b, n in enumerate(lengths):
        paths = [p for p in itertools.product(range(5), repeat=n) if legal(p)]
        scores = torch.stack([path_score(crf, em[b, :n], p) for p in paths])
        logz = torch.logsumexp(scores, 0)
        # NLL of every legal path, padded with O past the length
        for p in paths[:20]:
            tags = torch.zeros(1, L, dtype=torch.long)
            tags[0, :n] = torch.tensor(p)
            nll = crf.nll(em[b:b + 1], tags, mask[b:b + 1])[0]
            assert torch.allclose(nll, logz - path_score(crf, em[b, :n], p), atol=1e-4)
        best = paths[int(scores.argmax())]
        assert tuple(vit[b]) == best and len(vit[b]) == n


def test_viterbi_never_returns_illegal_path():
    crf = CRF(5)
    em = torch.zeros(1, 6, 5)
    em[0, :, tx.I] = 50.0                     # emissions want I everywhere, which is illegal
    path = crf.viterbi(em, torch.ones(1, 6, dtype=torch.bool))[0]
    assert legal(path)


def test_nll_gradients_flow():
    crf = make()
    em = torch.randn(2, 4, 5, requires_grad=True)
    tags = torch.tensor([[tx.B, tx.I, tx.E, tx.O], [tx.S, tx.O, tx.O, tx.O]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
    crf.nll(em, tags, mask).sum().backward()
    assert em.grad.abs().sum() > 0 and crf.trans.grad.abs().sum() > 0
    assert em.grad[1, 2:].abs().sum() == 0      # padded positions get no gradient
