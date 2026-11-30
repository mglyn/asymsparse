"""Check weighted recurrence against FP64 representative-attention oracle."""

import torch, triton
from asymsparse.backends.sm90.compensation.k1_tail import _apply
import os, unittest


@torch.inference_mode()
def main(sum_v=False):
    torch.set_num_threads(8)
    torch.manual_seed(197)
    results = []
    for prefix, video, cap, q0, h0 in [
        (0, 1, 1, 0, 0),
        (64, 129, 2, 0, 1),
        (512, 2177, 3, 14, 1),
        (0, 257, 2, 1, 0),
    ]:
        n = prefix + video
        h = 3
        hb = 2
        g = triton.cdiv(video, 128)
        q = torch.randn(n, h, 128, device="cuda", dtype=torch.bfloat16)
        base = torch.randn_like(q)
        lse = torch.randn(h, n, device="cuda") + 8
        order = torch.stack(
            [torch.randperm(video, device="cuda", dtype=torch.int32) for _ in range(h)]
        )
        km = torch.randn(hb, cap, g, 128, device="cuda", dtype=q.dtype)
        vm = torch.randn_like(km)
        for mode in ["random", "zero", "full"]:
            counts = torch.randint(
                0, 129, (hb, cap, g), device="cuda", dtype=torch.int32
            )
            if mode == "zero":
                counts.zero_()
            if mode == "full":
                counts.fill_(128)
            outputs = []
            for fn in [_apply]:
                out = base.clone()
                fn[(cap * 2, hb)](
                    q,
                    out,
                    lse,
                    order,
                    km,
                    vm,
                    counts,
                    n,
                    h,
                    g,
                    h0,
                    Q0=q0,
                    CAP=cap,
                    BQ=64,
                    prefix=prefix,
                    SUM_V=sum_v,
                    num_warps=4,
                )
                outputs.append(out)
            oracle = base.double().clone()
            mask = torch.zeros(n, h, device="cuda", dtype=torch.bool)
            for bh in range(hb):
                head = h0 + bh
                for local in range(cap):
                    rows = torch.arange(
                        (q0 + local) * 128,
                        min((q0 + local + 1) * 128, video),
                        device="cuda",
                    )
                    orig = order[head, rows].long() + prefix
                    logits = (
                        q[orig, head].double() @ km[bh, local].double().T / (128**0.5)
                    )
                    logits += counts[bh, local].double().log()[None, :]
                    logits = torch.cat(
                        [
                            lse[head, rows + prefix, None].double()
                            * torch.log(
                                torch.tensor(2.0, device="cuda", dtype=torch.float64)
                            ),
                            logits,
                        ],
                        dim=1,
                    )
                    weights = torch.softmax(logits, dim=1)
                    oracle[orig, head] = (
                        weights[:, 0, None] * base[orig, head].double()
                        + weights[:, 1:] @ (vm[bh, local].double() / counts[bh, local].clamp_min(1).double()[:, None] if sum_v else vm[bh, local].double())
                    )
                    mask[orig, head] = True
            errors = []
            for out in outputs:
                assert torch.isfinite(out).all() and torch.equal(
                    out[~mask], base[~mask]
                )
                if mode == "zero":
                    assert torch.equal(out, base)
                err = (
                    (out.double() - oracle)[mask].norm() / oracle[mask].norm()
                ).item()
                assert err < 0.006
                errors.append(err)
            row = dict(
                prefix=prefix,
                video=video,
                cap=cap,
                q0=q0,
                h0=h0,
                counts=mode,
                oracle_relative_l2=errors[0],
            )
            results.append(row)


@unittest.skipUnless(
    os.environ.get("FINEROUTE_GPU_TESTS") == "1", "requires reserved SM90 GPU"
)
class WeightedCompensationTests(unittest.TestCase):
    def test_fp64_oracle_and_chunk_boundaries(self):
        main()

    def test_sum_v_fp64_oracle_and_chunk_boundaries(self):
        main(sum_v=True)
