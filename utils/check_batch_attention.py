#!/usr/bin/env python3
"""Does each "batch attention" (BA) module actually mix information across samples?

Test: run a batch, then replace samples 1..B-1 with new random data and run again. If the
module attends across the batch, sample 0's output must change; if it does not, the
difference is exactly zero. Random init, eval mode (dropout off), CPU.

Run from the repo root:
    CUDA_VISIBLE_DEVICES="" python utils/check_batch_attention.py

Result on 2026-12-07: only model/ba_at.py (the 2024 meta_train/BA_at model) mixes samples.
Every `InterBatchAttention` module (BA_RNN, BA_SegRNN, BA_PatchTST, BA_PatchTST_CA,
BA_Patch_dual) transposes [B, T, D] -> [T, B, D] and feeds it to nn.MultiheadAttention with
batch_first=False, which reads dim 0 as the sequence. The attention therefore runs over T
inside each sample: it is an extra temporal self-attention block, not batch attention.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from model import BA_Patch_dual, BA_PatchTST, BA_PatchTST_CA, BA_RNN, BA_SegRNN  # noqa: E402
from model.ba_at import SelfAttention  # noqa: E402

B = 6


def report(name, f, x, perturb):
    with torch.no_grad():
        y1 = f(x)
        y2 = f(perturb(x))
    d = (y1[0] - y2[0]).abs().max().item()
    verdict = "MIXES samples" if d > 1e-5 else "no cross-sample interaction"
    print(f"{name:<44} max|d out[sample 0]| = {d:.2e}  -> {verdict}")
    return d


def perturb_batch_first(x):  # x [B, ...]
    x = x.clone()
    x[1:] = torch.randn_like(x[1:]) * 3
    return x


def perturb_batch_second(x):  # x [T, B, ...]
    x = x.clone()
    x[:, 1:] = torch.randn_like(x[:, 1:]) * 3
    return x


def main():
    torch.manual_seed(0)
    x3 = torch.randn(B, 400, 3)
    x1 = torch.randn(B, 400, 1)

    report("BA_PatchTST.Patchtst", BA_PatchTST.Patchtst(3, 25, 64, 4, 128, 2, 200, 400).eval(),
           x3, perturb_batch_first)
    report("BA_PatchTST_CA.Patchtst", BA_PatchTST_CA.Patchtst(3, 25, 64, 4, 128, 2, 200, 400).eval(),
           x3, perturb_batch_first)
    report("BA_Patch_dual (use_inter_batch_attn=True)",
           BA_Patch_dual.Patchtst_DualBranch(3, 25, 64, 4, 128, 2, 200, 400,
                                             use_inter_batch_attn=True).eval(),
           x3, perturb_batch_first)
    report("BA_SegRNN.Seq2seq", BA_SegRNN.Seq2seq(1, 48, 256, 2, 256).eval(), x1, perturb_batch_first)

    m = BA_RNN.Seq2seq(BA_RNN.Encoder_RNN(1, 256, 2), BA_RNN.Decoder_RNN(256, 1, 2)).eval()
    xs = torch.randn(400, B, 1)  # BA_RNN takes [seq, batch, 1]

    def f_rnn(x):
        out = m(x, x, B)
        return out.transpose(0, 1) if out.shape[1] == B else out

    report("BA_RNN.Seq2seq", f_rnn, xs, perturb_batch_second)

    att = SelfAttention(32).eval()  # ba_at.Seq2seq feeds it [seq, batch, E]
    report("ba_at.SelfAttention (2024 meta_train/BA_at)",
           lambda z: att(z)[0].transpose(0, 1), torch.randn(100, B, 32), perturb_batch_second)

    mha = torch.nn.MultiheadAttention(64, 4, batch_first=False).eval()
    report("control: same MHA on [B,T,D], no transpose",
           lambda z: mha(z, z, z)[0], torch.randn(B, 16, 64), perturb_batch_first)


if __name__ == "__main__":
    main()
