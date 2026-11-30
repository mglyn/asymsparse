"""Opt-in SM80 GPU numerical tests. Enable with FINEROUTE_GPU_TESTS=1 on an SM80 GPU."""
import os
import unittest
import torch
from asymsparse.backends.sm80.routing.native_select import NativeSelector


def unpack(mask, n):
    ids=torch.arange(n,device=mask.device)
    return ((mask.long()[...,ids//32]>>(ids%32))&1).bool()


@unittest.skipUnless(os.environ.get('FINEROUTE_GPU_TESTS')=='1','requires reserved SM80 GPU')
class SelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(8)
        torch.manual_seed(217)
        torch.backends.cuda.matmul.allow_tf32=False


    @torch.inference_mode()
    def test_bf16_cooperative_repeated_ties(self):
        # Multiple histogram writers must finish before the CTA leader signals
        # the inter-CTA barrier. Vary row offsets to stress concentrated bins.
        torch.manual_seed(217)
        rows, n = 65, 75089
        scores = (torch.randn(rows, n, device='cuda') * .2 +
                  torch.arange(rows, device='cuda')[:, None] / 3).bfloat16()
        quotas = torch.full((rows,), n // 7, device='cuda', dtype=torch.int32)
        partials = scores[:, None, :].expand(rows, 2, n)
        selector = NativeSelector(partials, quotas)
        expected = torch.zeros_like(scores, dtype=torch.bool)
        expected.scatter_(1, torch.argsort(scores.float(), descending=True, stable=True)[:, :n//7], True)
        for _ in range(20):
            self.assertTrue(torch.equal(unpack(selector(partials, quotas), n), expected))


    @torch.inference_mode()
    def test_bf16_native_signed_ties_and_direct_output(self):
        for n in [137,4099,40001,75089]:
            scores=(torch.randint(-31,32,(4,n),device='cuda').float()/13).bfloat16()
            scores[1].fill_(-.25)
            scores[2,:8]=torch.tensor([0.,-0.,0.,-0.,1.e-38,-1.e-38,1.e30,-1.e30],device='cuda').bfloat16()
            quotas=torch.tensor([0,n//3,n//2,n],device='cuda',dtype=torch.int32)
            partials=scores[:,None,:].expand(4,2,n)
            target=torch.empty(4,(n+31)//32,device='cuda',dtype=torch.uint32)
            selector=NativeSelector(partials,quotas,output=target)
            self.assertNotEqual(selector.backend,'generic')
            got=selector(partials,quotas,output=target)
            self.assertEqual(got.data_ptr(),target.data_ptr())
            bits=unpack(got,n)
            for row in range(4):
                expected=torch.zeros(n,device='cuda',dtype=torch.bool)
                expected[torch.argsort(scores[row].float(),descending=True,stable=True)[:int(quotas[row])]]=True
                self.assertTrue(torch.equal(bits[row],expected),(n,row))
        with self.assertRaises(ValueError):
            NativeSelector(torch.zeros(4,2,137,device='cuda',dtype=torch.bfloat16),quotas)
