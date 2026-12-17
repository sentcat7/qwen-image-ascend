"""CPU tests comparing the chunked SDPA implementation with native semantics."""
import importlib.util
import pathlib
import unittest

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sdpa_patch", ROOT / "worker" / "sdpa_patch.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
F = torch.nn.functional


class SdpaPatch(unittest.TestCase):
    def assert_close(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-4, rtol=1e-4))

    def test_unmasked_and_bool_mask(self):
        torch.manual_seed(0)
        q = torch.randn(1, 2, 1300, 16)
        k = torch.randn(1, 2, 1300, 16)
        v = torch.randn(1, 2, 1300, 16)
        mask = torch.tril(torch.ones(1300, 1300, dtype=torch.bool))
        self.assert_close(mod.chunked_sdpa(q, k, v), F.scaled_dot_product_attention(q, k, v))
        self.assert_close(mod.chunked_sdpa(q, k, v, attn_mask=mask),
                          F.scaled_dot_product_attention(q, k, v, attn_mask=mask))

    def test_all_masked_rows_are_zero(self):
        torch.manual_seed(1)
        q = torch.randn(1, 2, 2, 4)
        k = torch.randn(1, 2, 2, 4)
        v = torch.randn(1, 2, 2, 4)
        bool_mask = torch.zeros(2, 2, dtype=torch.bool)
        actual = mod.chunked_sdpa(q, k, v, attn_mask=bool_mask)
        expected = F.scaled_dot_product_attention(q, k, v, attn_mask=bool_mask)
        self.assertTrue(torch.isfinite(actual).all())
        self.assert_close(actual, expected)
        self.assertEqual(float(actual.abs().max()), 0.0)

        float_mask = torch.full((2, 2), float("-inf"))
        actual = mod.chunked_sdpa(q, k, v, attn_mask=float_mask)
        expected = F.scaled_dot_product_attention(q, k, v, attn_mask=float_mask)
        self.assertTrue(torch.isfinite(actual).all())
        self.assert_close(actual, expected)

    def test_causal_combined_with_mask(self):
        torch.manual_seed(2)
        q = torch.randn(1, 2, 4, 8)
        k = torch.randn(1, 2, 4, 8)
        v = torch.randn(1, 2, 4, 8)
        mask = torch.tensor([[True, True, False, False], [True, False, False, False],
                             [True, True, True, False], [True, True, True, True]])
        self.assert_close(
            mod.chunked_sdpa(q, k, v, attn_mask=mask, is_causal=True),
            F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=True),
        )

    def test_gqa_and_head_mismatch(self):
        torch.manual_seed(3)
        q = torch.randn(1, 4, 5, 8)
        k = torch.randn(1, 2, 5, 8)
        v = torch.randn(1, 2, 5, 8)
        expected = F.scaled_dot_product_attention(
            q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1)
        )
        actual = mod.chunked_sdpa(q, k, v, enable_gqa=True)
        self.assert_close(actual, expected)
        with self.assertRaises(RuntimeError):
            mod.chunked_sdpa(q, k, v, enable_gqa=False)

    def test_value_last_dim_can_differ(self):
        torch.manual_seed(4)
        q = torch.randn(1, 2, 3, 8)
        k = torch.randn(1, 2, 3, 8)
        v = torch.randn(1, 2, 3, 4)
        self.assert_close(mod.chunked_sdpa(q, k, v),
                          F.scaled_dot_product_attention(q, k, v))

    def test_fp16_scores_do_not_overflow_early(self):
        q = torch.full((1, 1, 2, 64), 32.0, dtype=torch.float16)
        k = torch.full((1, 1,2, 64), 32.0, dtype=torch.float16)
        v = torch.ones(1, 1, 2, 64, dtype=torch.float16)
        actual = mod.chunked_sdpa(q, k, v)
        self.assertTrue(torch.isfinite(actual).all())
        self.assert_close(actual, torch.ones_like(actual))

    def test_cpu_dispatch_keeps_native_behavior(self):
        q = torch.randn(1, 2, 8, 4)
        k = torch.randn(1, 2, 8, 4)
        v = torch.randn(1, 2, 8, 4)
        before = F.scaled_dot_product_attention
        reference = before(q, k, v)
        try:
            mod.patch_chunked_sdpa()
            self.assertTrue(torch.allclose(F.scaled_dot_product_attention(q, k, v), reference))
        finally:
            F.scaled_dot_product_attention = before


if __name__ == "__main__":
    unittest.main()
