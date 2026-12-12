import importlib.util
import random
from pathlib import Path

import torch

from lilnormalizer.model import ModelConfig, TextNormalizer
from lilnormalizer.vocab import MASK, PAD

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location("pretrain_encoder", ROOT / "scripts/pretrain_encoder.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mask_spans_ratio_and_labels():
    pe = load_script()
    rng = random.Random(0)
    ids = list(range(300, 400))
    inp, lab = pe.mask_spans(ids, rng)
    masked = [i for i, t in enumerate(inp) if t == MASK]
    assert 12 <= len(masked) <= 25
    assert all(lab[i] == ids[i] for i in masked)
    assert all(lab[i] == PAD for i in range(len(ids)) if i not in masked)


def test_pretrained_encoder_loads_into_part1():
    pe = load_script()
    cfg = ModelConfig(vocab_size=300, d=64, heads=4, ff=128, enc_layers=2, dec_layers=1, part2_hidden=32)
    mlm = pe.MLM(cfg, teacher_dim=128)
    sd = {k: v for k, v in mlm.enc.state_dict().items() if k.startswith(pe.ENCODER_PREFIXES)}
    m = TextNormalizer(cfg)
    missing, unexpected = m.part1.load_state_dict(sd, strict=False)
    assert not unexpected
    assert all(k.startswith(("tag_head", "crf", "pooler", "cls_head")) for k in missing)
    assert torch.equal(m.part1.layers[1].ff[0].weight, mlm.enc.layers[1].ff[0].weight)


def test_align_chars_to_subwords_and_distill_loss():
    pe = load_script()
    # text "привіт світ": subwords [(0,0) BOS, (0,6) "привіт", (7,11) "світ", (0,0) EOS]
    sw_offs = [(0, 0), (0, 6), (7, 11), (0, 0)]
    char_offs = list(range(11))
    al = pe.align_chars_to_subwords(char_offs, sw_offs)
    assert al == [1, 1, 1, 1, 1, 1, -1, 2, 2, 2, 2]

    cfg = ModelConfig(vocab_size=300, d=64, heads=4, ff=128, enc_layers=2, dec_layers=1, part2_hidden=32)
    mlm = pe.MLM(cfg, teacher_dim=96)
    ids = torch.randint(4, 300, (2, 11))
    mask = torch.ones((2, 11), dtype=torch.bool)
    sw_idx = torch.tensor([al, al], dtype=torch.long)
    teacher_h = torch.nn.functional.layer_norm(torch.randn(2, 4, 96), (96,))
    masked_tok = torch.zeros((2, 11), dtype=torch.bool)
    masked_tok[:, 2:5] = True
    logits, h = mlm(ids, mask, return_hidden=True)
    d_loss, cos_val = pe.distill_feature_loss(h, mlm.proj, teacher_h, sw_idx, masked_tok)
    assert torch.isfinite(d_loss) and -1.0 <= cos_val <= 1.0
    (d_loss + logits.mean() * 0.0).backward()
    assert mlm.enc.layers[0].attn.qkv.weight.grad is not None
    assert mlm.enc.layers[0].attn.qkv.weight.grad.abs().sum() > 0
