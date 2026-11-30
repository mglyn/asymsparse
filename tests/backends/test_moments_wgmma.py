import os, unittest
import torch, triton as tr
from asymsparse.backends.sm90.compensation.moments_wgmma import direct
from asymsparse.backends.sm90.compensation.moments_tensor import moments_tensor


@unittest.skipUnless(
    os.environ.get("FINEROUTE_GPU_TESTS") == "1", "requires reserved SM90 GPU"
)
class MomentsTests(unittest.TestCase):
    @torch.inference_mode()
    def test_chunked_moments(self):
        torch.set_num_threads(8)
        torch.manual_seed(218)
        rows = []
        for prefix in [0, 512]:
            for nv in [1, 33, 129, 8193]:
                n = prefix + nv
                h = 5
                g = tr.cdiv(nv, 128)
                w = tr.cdiv(nv, 32)
                k, v = [
                    torch.randn(n, h, 128, device="cuda", dtype=torch.bfloat16)
                    for _ in range(2)
                ]
                mask = torch.randint(
                    -(2**31), 2**31 - 1, (h, g, w), device="cuda", dtype=torch.int32
                )
                mask[0] = 0
                mask[1] = -1
                for q0 in sorted(set([0, g // 2])):
                    cap = min(g - q0, 17)
                    for h0, hb in [(0, 3), (3, 2)]:
                        a, b, c, d = [
                            torch.empty(
                                (hb, cap, g, 128), device="cuda", dtype=torch.bfloat16
                            )
                            for _ in range(4)
                        ]
                        count = torch.empty(
                            (hb, cap, g), device="cuda", dtype=torch.int32
                        )
                        refc = torch.empty_like(count)
                        moments_tensor[(tr.cdiv(cap, 32), g, hb)](
                            k,
                            v,
                            mask,
                            mask,
                            a,
                            b,
                            refc,
                            n,
                            h,
                            g,
                            w,
                            h0,
                            CLUSTERED=False,
                            QG=32,
                            REUSE_K=True,
                            CAP=cap,
                            Q0=q0,
                            prefix=prefix,
                            num_warps=4,
                        )
                        direct(n, h, prefix, hb, CAP=cap)(
                            k, v, mask, c, d, count, h0, q0
                        )
                        assert (
                            torch.equal(a, c)
                            and torch.equal(b, d)
                            and torch.equal(count, refc)
                        ), (prefix, nv, q0, h0)
                        rows.append(
                            dict(
                                prefix=prefix,
                                nv=nv,
                                q0=q0,
                                h0=h0,
                                batch=hb,
                                cap=cap,
                                bitexact=True,
                            )
                        )
        print("bitexact", len(rows), "cases", flush=True)


if __name__ == "__main__":
    unittest.main()
