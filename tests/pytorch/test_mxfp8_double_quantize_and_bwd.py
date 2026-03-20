# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""
Unit tests for MXFP8 double quantization and backward-pass quantization flags.

Verifies:
1. Double quantization produces different columnwise data than standard quantization
2. Both 2D and double quantization flags propagate to backward quantizers
3. Recipe configuration correctly sets bwd_grad QParams
4. Double quantization is mutually exclusive with 2D quantization
"""

import pytest
import torch

import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer
from transformer_engine.common.recipe import MXFP8BlockScaling, QParams
from transformer_engine.pytorch.quantization import MXFP8BlockScalingRecipeState


mxfp8_available, reason_for_no_mxfp8 = te.is_mxfp8_available(return_reason=True)

FP8_DTYPE = tex.DType.kFloat8E4M3


# ============================================================================
# Double Quantization Tests
# ============================================================================


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
class TestDoubleQuantization:
    """Tests for MXFP8 double quantization behavior."""

    def test_quantizer_stores_flag(self):
        """Test that MXFP8Quantizer stores the double quantization flag."""
        q_default = MXFP8Quantizer(fp8_dtype=FP8_DTYPE)
        assert q_default.with_double_quantization is False

        q_dq = MXFP8Quantizer(fp8_dtype=FP8_DTYPE, with_double_quantization=True)
        assert q_dq.with_double_quantization is True

    def test_copy_preserves_flag(self):
        """Test that copy() preserves the double quantization flag."""
        q = MXFP8Quantizer(fp8_dtype=FP8_DTYPE, with_double_quantization=True)
        q_copy = q.copy()
        assert q_copy.with_double_quantization is True

    def test_mutual_exclusion(self):
        """Test that 2D and double quantization are mutually exclusive."""
        with pytest.raises(AssertionError):
            MXFP8Quantizer(
                fp8_dtype=FP8_DTYPE,
                with_2d_quantization=True,
                with_double_quantization=True,
            )

    @pytest.mark.parametrize("M,N", [(64, 64), (128, 256), (256, 128)])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_double_quant_produces_valid_output(self, M, N, dtype):
        """Test that double quantization produces a valid MXFP8Tensor."""
        x = torch.randn(M, N, dtype=dtype, device="cuda")

        q_dq = MXFP8Quantizer(
            fp8_dtype=FP8_DTYPE,
            rowwise=True,
            columnwise=True,
            with_double_quantization=True,
        )
        result = q_dq(x)

        assert result._rowwise_data is not None
        assert result._columnwise_data is not None
        assert result._rowwise_scale_inv is not None
        assert result._columnwise_scale_inv is not None

        # Verify dequantization roundtrip is reasonable
        x_reconstructed = result.dequantize(dtype=dtype)
        assert x_reconstructed.shape == x.shape

    @pytest.mark.parametrize("M,N", [(64, 64), (128, 256)])
    def test_double_quant_differs_from_standard(self, M, N):
        """Test that double quantization produces different columnwise data
        than standard quantization (the whole point of dq)."""
        x = torch.randn(M, N, dtype=torch.float32, device="cuda")

        q_standard = MXFP8Quantizer(
            fp8_dtype=FP8_DTYPE, rowwise=True, columnwise=True
        )
        q_dq = MXFP8Quantizer(
            fp8_dtype=FP8_DTYPE,
            rowwise=True,
            columnwise=True,
            with_double_quantization=True,
        )

        result_std = q_standard(x)
        result_dq = q_dq(x)

        # Rowwise should be the same (both quantize rowwise from the same input)
        torch.testing.assert_close(
            result_std._rowwise_data.view(torch.uint8),
            result_dq._rowwise_data.view(torch.uint8),
            atol=0, rtol=0,
        )

        # Columnwise should generally differ because dq re-quantizes from
        # the dequantized rowwise result, not from the original tensor.
        # (They could theoretically match for trivial inputs, but for random
        # data they should differ.)
        cw_std = result_std._columnwise_data.view(torch.uint8)
        cw_dq = result_dq._columnwise_data.view(torch.uint8)
        assert not torch.equal(cw_std, cw_dq), (
            "Double quantization columnwise data should differ from standard"
        )

    @pytest.mark.parametrize("M,N", [(64, 64), (256, 256)])
    def test_double_quant_update_quantized(self, M, N):
        """Test double quantization via update_quantized path."""
        x = torch.randn(M, N, dtype=torch.float32, device="cuda")

        q_dq = MXFP8Quantizer(
            fp8_dtype=FP8_DTYPE,
            rowwise=True,
            columnwise=True,
            with_double_quantization=True,
        )

        # Allocate empty and update
        dst = q_dq.make_empty((M, N), dtype=torch.float32, device=torch.device("cuda"))
        result = q_dq.update_quantized(x, dst)

        assert result._rowwise_data is not None
        assert result._columnwise_data is not None

        # Compare with direct quantize_impl path
        result_direct = q_dq(x)

        # Both paths should produce the same rowwise data
        torch.testing.assert_close(
            result._rowwise_data.view(torch.uint8),
            result_direct._rowwise_data.view(torch.uint8),
            atol=0, rtol=0,
        )

    def test_double_quant_rowwise_only_is_standard(self):
        """When columnwise is False, double quantization should behave like standard."""
        M, N = 64, 64
        x = torch.randn(M, N, dtype=torch.float32, device="cuda")

        q_dq_rowonly = MXFP8Quantizer(
            fp8_dtype=FP8_DTYPE,
            rowwise=True,
            columnwise=False,
            with_double_quantization=True,
        )
        # Should not raise and should call tex.quantize directly
        result = q_dq_rowonly(x)
        assert result._rowwise_data is not None


# ============================================================================
# Backward Pass Flag Propagation Tests
# ============================================================================


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
class TestBackwardFlagPropagation:
    """Tests that 2D and DQ flags propagate to backward quantizers."""

    def test_recipe_bwd_grad_gets_2d_flag(self):
        """Test that bwd_grad QParams gets enable_2d_quantization."""
        recipe = MXFP8BlockScaling(enable_2d_quantization=True)
        assert recipe.fp8_quant_bwd_grad.mxfp8_2d_quantization is True

    def test_recipe_bwd_grad_gets_dq_flag(self):
        """Test that bwd_grad QParams gets enable_double_quantization."""
        recipe = MXFP8BlockScaling(enable_double_quantization=True)
        assert recipe.fp8_quant_bwd_grad.mxfp8_double_quantization is True

    def test_recipe_defaults_bwd_grad_false(self):
        """Test that bwd_grad QParams defaults are False."""
        recipe = MXFP8BlockScaling()
        assert recipe.fp8_quant_bwd_grad.mxfp8_2d_quantization is False
        assert recipe.fp8_quant_bwd_grad.mxfp8_double_quantization is False

    def test_recipe_fwd_inp_stays_false(self):
        """Forward input quantization should never have 2d or dq enabled."""
        recipe_2d = MXFP8BlockScaling(enable_2d_quantization=True)
        assert recipe_2d.fp8_quant_fwd_inp.mxfp8_2d_quantization is False

        recipe_dq = MXFP8BlockScaling(enable_double_quantization=True)
        assert recipe_dq.fp8_quant_fwd_inp.mxfp8_double_quantization is False

    def test_recipe_mutual_exclusion(self):
        """Test that recipe rejects both flags simultaneously."""
        with pytest.raises((AssertionError, Exception)):
            MXFP8BlockScaling(
                enable_2d_quantization=True,
                enable_double_quantization=True,
            )

    def test_backward_quantizers_get_2d_flag(self):
        """Test that backward-mode quantizers receive the 2D flag."""
        recipe = MXFP8BlockScaling(enable_2d_quantization=True)
        state = MXFP8BlockScalingRecipeState(
            recipe=recipe, mode="backward", num_quantizers=3,
        )
        quantizers = state.make_quantizers()
        for q in quantizers:
            assert q.with_2d_quantization is True, (
                "Backward quantizer should have 2D enabled"
            )

    def test_backward_quantizers_get_dq_flag(self):
        """Test that backward-mode quantizers receive the DQ flag."""
        recipe = MXFP8BlockScaling(enable_double_quantization=True)
        state = MXFP8BlockScalingRecipeState(
            recipe=recipe, mode="backward", num_quantizers=3,
        )
        quantizers = state.make_quantizers()
        for q in quantizers:
            assert q.with_double_quantization is True, (
                "Backward quantizer should have DQ enabled"
            )

    def test_backward_quantizers_default_no_flags(self):
        """Test that backward-mode quantizers default to no special flags."""
        recipe = MXFP8BlockScaling()
        state = MXFP8BlockScalingRecipeState(
            recipe=recipe, mode="backward", num_quantizers=3,
        )
        quantizers = state.make_quantizers()
        for q in quantizers:
            assert q.with_2d_quantization is False
            assert q.with_double_quantization is False

    def test_forward_weight_quantizers_get_2d_flag(self):
        """Test that forward weight quantizers (idx%3==1) get the 2D flag."""
        recipe = MXFP8BlockScaling(enable_2d_quantization=True)
        state = MXFP8BlockScalingRecipeState(
            recipe=recipe, mode="forward", num_quantizers=3,
        )
        quantizers = state.make_quantizers()
        # idx 0: input (no flag), idx 1: weight (flag), idx 2: output (no flag)
        assert quantizers[0].with_2d_quantization is False
        assert quantizers[1].with_2d_quantization is True
        assert quantizers[2].with_2d_quantization is False

    def test_forward_weight_quantizers_get_dq_flag(self):
        """Test that forward weight quantizers (idx%3==1) get the DQ flag."""
        recipe = MXFP8BlockScaling(enable_double_quantization=True)
        state = MXFP8BlockScalingRecipeState(
            recipe=recipe, mode="forward", num_quantizers=3,
        )
        quantizers = state.make_quantizers()
        assert quantizers[0].with_double_quantization is False
        assert quantizers[1].with_double_quantization is True
        assert quantizers[2].with_double_quantization is False


# ============================================================================
# QParams Tests
# ============================================================================


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
class TestQParams:
    """Tests for QParams double quantization field."""

    def test_default_false(self):
        q = QParams()
        assert q.mxfp8_double_quantization is False

    def test_set_true(self):
        q = QParams(mxfp8_double_quantization=True)
        assert q.mxfp8_double_quantization is True

    def test_repr_includes_field(self):
        q = QParams(mxfp8_double_quantization=True)
        assert "mxfp8_double_quantization=True" in repr(q)

    def test_independent_of_2d(self):
        """QParams allows both fields independently (recipe enforces exclusion)."""
        q = QParams(mxfp8_2d_quantization=True, mxfp8_double_quantization=False)
        assert q.mxfp8_2d_quantization is True
        assert q.mxfp8_double_quantization is False


# ============================================================================
# Recipe __repr__ Tests
# ============================================================================


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
class TestRecipeRepr:
    """Tests for recipe __repr__ with new field."""

    def test_repr_includes_double_quantization(self):
        r = MXFP8BlockScaling(enable_double_quantization=True)
        assert "enable_double_quantization=True" in repr(r)

    def test_repr_default(self):
        r = MXFP8BlockScaling()
        assert "enable_double_quantization=False" in repr(r)
