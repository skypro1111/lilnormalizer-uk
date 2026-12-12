import pytest
import torch
import torch.nn.functional as F

from lilnormalizer import data as D
from lilnormalizer import taxonomy as tx
from lilnormalizer.infer import beam_decode, greedy_decode
from lilnormalizer.model import ModelConfig, TextNormalizer, marginal_nll

from .helpers import ROWS, tiny_model, vocab


def batch_of(v, rows=ROWS):
    enc = D.Encoder(v)
    return D.collate([enc(r) for r in rows])


def test_param_budget_full_size():
    m = TextNormalizer(ModelConfig(vocab_size=544))
    pb = m.param_breakdown()
    assert 8_000_000 <= pb["total"] <= 12_000_000, pb
    assert pb["part1"] + pb["part2"] + pb["part3"] == pb["total"]
    # v4 Option B: asymmetric 6+6 layers at d=256 (~12.7M)
    m6 = TextNormalizer(ModelConfig(vocab_size=544, dec_layers=6))
    pb6 = m6.param_breakdown()
    assert pb6["part1"] == pb["part1"] and pb6["part2"] == pb["part2"]
    assert 12_000_000 <= pb6["total"] <= 13_500_000, pb6


def test_symbol_reading_mode_unmasked():
    assert "SYMBOL" not in tx.MODE_MASKED_CLASSES
    assert tx.MODE_MASKED_CLASSES == frozenset({"URL", "EMAIL", "HASHTAG", "MENTION", "CODE"})
    s_sym = {"semiotic_class": "SYMBOL", "reading_mode": "DIGIT_BY_DIGIT",
             "case": "NA", "gender": "NA", "number": "NA", "animacy": "NA", "morph_alts": {}}
    assert D.span_targets(s_sym)["mode_on"] is True
    s_url = dict(s_sym, semiotic_class="URL", reading_mode="TRANSLIT_EN")
    assert D.span_targets(s_url)["mode_on"] is False


def test_selection_score_prefers_non_english_and_span_f1():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("norm_train", Path(__file__).resolve().parents[1] / "scripts/train.py")
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    m_early = {"sentence_em": {"all": {"acc": 0.822}, "non_heldout_english": {"acc": 0.960}},
               "span_boundary": {"f1": 0.9959}}
    m_late = {"sentence_em": {"all": {"acc": 0.821}, "non_heldout_english": {"acc": 0.965}},
              "span_boundary": {"f1": 0.9970}}
    assert tr.selection_score(m_late) > tr.selection_score(m_early)


def test_collate_targets():
    v = vocab()
    b = batch_of(v)
    assert b["ids"].shape[0] == 4 and len(b["span_b"]) == 8
    # spans are BIOES-tagged on tokens
    assert (b["tags"][2] == tx.O).all()
    # morph_alts of the money span -> two allowed cases, others one-hot
    case = b["attr_allowed"][tx.ATTR_NAMES.index("case")]
    assert case.sum(1).tolist() == [1, 1, 1, 2, 1, 1, 1, 1]
    # reading_mode is masked for URL (and the other 5 web/code/symbol classes)
    assert b["mode_mask"].tolist() == [True, False, True, True, True, True, True, False]
    # empty norm (emoji deletion) -> target is just EOS
    emoji = 4
    assert b["tgt_out"][emoji, 0].item() == 2 and b["tgt_out"][emoji, 1].item() == 0


def test_marginal_nll():
    logits = torch.randn(4, 8)
    allowed = torch.zeros(4, 8, dtype=torch.bool)
    allowed[0, 3] = True
    allowed[1, [1, 4]] = True
    allowed[2, :] = True
    allowed[3, [0, 7]] = True
    l = marginal_nll(logits, allowed)
    assert torch.allclose(l[0], F.cross_entropy(logits[:1], torch.tensor([3]))[None], atol=1e-6)
    p = logits.softmax(-1)
    assert torch.allclose(l[1], -torch.log(p[1, 1] + p[1, 4]), atol=1e-5)
    assert torch.allclose(l[2], torch.zeros(()), atol=1e-5)


def test_forward_backward_gradient_reaches_all_parts():
    v = vocab()
    m = tiny_model(v)
    m.train()
    out = m.losses(batch_of(v), tf_ratio=0.3)
    for k in ("crf", "cls", "morph", "dec", "loss"):
        assert torch.isfinite(out[k]), k
    out["loss"].backward()
    must = {
        "part1.emb": m.part1.emb.weight, "part1.stem": m.part1.stem.proj.weight,
        "part1.layer0": m.part1.layers[0].attn.qkv.weight, "part1.crf": m.part1.crf.trans,
        "part1.tag_head": m.part1.tag_head.weight, "part1.cls_head": m.part1.cls_head[0].weight,
        "part2.mlp": m.part2.mlp[0].weight, "part2.case_head": m.part2.heads[0].weight,
        "part2.mode_head": m.part2.heads[4].weight, "part2.form_dist": m.part2.form_dist.weight,
        "part3.layer0.cross": m.part3.layers[0].cross.kv.weight, "part3.in_span": m.part3.in_span.weight,
        "part3.rel_start": m.part3.rel_start.weight, "part3.rel_end": m.part3.rel_end.weight,
        "part3.class_emb": m.part3.class_emb.weight,
    }
    for name, p in must.items():
        assert p.grad is not None and p.grad.abs().sum() > 0, name
    # the outside-span index of the relative embeddings stays zero
    assert m.part3.rel_start.weight.grad[-1].abs().sum() == 0


def test_morph_alts_loss_is_marginal():
    """With both NOM and ACC allowed, moving mass between them leaves the case loss unchanged."""
    v = vocab()
    m = tiny_model(v)
    m.eval()
    b = batch_of(v, ROWS[1:2])
    out1 = m.losses(b)
    ci = tx.ATTR_INDEX["case"]
    with torch.no_grad():   # swap NOM and ACC rows of the case head
        w = m.part2.heads[0].weight
        bb = m.part2.heads[0].bias
        w[[ci["NOM"], ci["ACC"]]] = w[[ci["ACC"], ci["NOM"]]].clone()
        bb[[ci["NOM"], ci["ACC"]]] = bb[[ci["ACC"], ci["NOM"]]].clone()
    out2 = m.losses(b)
    # the money span (alts) is invariant; the time span (LOC, one-hot) too: total case loss equal
    assert torch.allclose(out1["m_case"], out2["m_case"], atol=1e-5)


def test_empty_batch_of_negatives():
    v = vocab()
    m = tiny_model(v)
    out = m.losses(batch_of(v, [ROWS[2]]))
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and out["dec"].item() == 0.0


def _decoder_inputs(m, v, n=3):
    b = batch_of(v)
    h, em = m.encode(b["ids"], b["mask"])
    sb, ss, se = b["span_b"][:n], b["span_s"][:n], b["span_e"][:n]
    cls_logits, z, attr = m.span_heads(h, b["mask"], sb, ss, se)
    prefix = m.conditioning(cls_logits.softmax(-1), z, [a.softmax(-1) for a in attr])
    mem, mm = m.part3.memory(h, b["mask"], sb, ss, se)
    return prefix, mem, mm


def test_kv_cache_matches_full_forward():
    v = vocab()
    m = tiny_model(v).eval()
    with torch.no_grad():
        prefix, mem, mm = _decoder_inputs(m, v)
        T = 12
        torch.manual_seed(1)
        toks = torch.randint(260, len(v), (prefix.shape[0], T))
        tgt_in = torch.cat([torch.full((prefix.shape[0], 1), 1), toks], 1)
        full = m.part3(prefix, tgt_in, mem, mm)                       # (N, T+1, V)
        logits, cache = m.part3.start(prefix, mem, mm)
        steps = [logits]
        for t in range(T):
            steps.append(m.part3.step(toks[:, t], cache))
        inc = torch.stack(steps, 1)
    assert torch.allclose(full, inc, atol=1e-4), (full - inc).abs().max()


def test_beam1_equals_greedy_and_beam_runs():
    v = vocab()
    m = tiny_model(v).eval()
    with torch.no_grad():
        prefix, mem, mm = _decoder_inputs(m, v)
        ml = torch.tensor([20, 5, 0])
        g = greedy_decode(m.part3, prefix, mem, mm, ml)
        b1 = beam_decode(m.part3, prefix, mem, mm, ml, 1)
        b4 = beam_decode(m.part3, prefix, mem, mm, ml, 4)
    assert g == b1
    assert [len(x) <= l for x, l in zip(b4, ml.tolist())] == [True] * 3
    assert g[2] == [] and b4[2] == []
