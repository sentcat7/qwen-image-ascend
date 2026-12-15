"""CPU test that the Ascend SDPA workaround matches eager torch semantics."""
import importlib.util
import pathlib
import unittest

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sdpa_patch", ROOT / "worker" / "sdpa_patch.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class SdpaPatch(unittest.TestCase):
    def test_matches_torch_for_unmasked_and_bool_mask(self):
        torch.manual_seed(0)
        q = torch.randn(1, 2, 1300, 16)
        k = torch.randn(1, 2, 1300, 16)
        v = torch.randn(1, 2, 1300, 16)
        before = torch.nn.functional.scaled_dot_product_attention
        reference = before(q, k, v)
        mask = torch.tril(torch.ones(1300, 1300, dtype=torch.bool))
        reference_mask = before(q, k, v, attn_mask=mask)
        try:
            mod.patch_chunked_sdpa()
            actual = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            actual_mask = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            self.assertTrue(torch.allclose(actual, reference, atol=1e-4, rtol=1e-4))
            self.assertTrue(torch.allclose(actual_mask, reference_mask, atol=1e-4, rtol=1e-4))
        finally:
            torch.nn.functional.scaled_dot_product_attention = before


if __name__ == "__main__":
    unittest.main()
