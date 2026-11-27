# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Eligibility tests for the A2 (910B3) MegaMoe gate.

The gate must admit the whole PCP family (not one exact ``(1, 1, 8)`` deployment)
while still rejecting layouts that are structurally different. Two cases in the
matrix carry the same ``ep_size`` as the validated shape but a different data
layout (TP-based and DP-based EP); they are the reason the gate is expressed as
relations and not as an EP rank count.

Runs without an NPU: the predicate only inspects config objects.
"""

from types import SimpleNamespace

import pytest

from vllm_ascend.ascend_config import (
    _A2_MEGA_MOE_MAX_EP_SIZE,
    _A2_MEGA_MOE_MODEL_ARCHES,
    AscendConfig,
)


def _vllm_config(
    *,
    tp=1,
    dp=1,
    pcp=8,
    pp=1,
    dcp=1,
    expert_parallel=True,
    use_ubatching=False,
    expert_placement_strategy="linear",
    enable_eplb=False,
    kv_role="kv_producer",
    enforce_eager=True,
    use_v2_model_runner=True,
    dtype="torch.bfloat16",
    hidden_size=5120,
    moe_intermediate_size=2304,
    num_experts_per_tok=6,
    num_experts=384,
    model_quant_type="W4A8_DYNAMIC",
    lora_config=None,
):
    parallel = SimpleNamespace(
        enable_expert_parallel=expert_parallel,
        tensor_parallel_size=tp,
        data_parallel_size=dp,
        pipeline_parallel_size=pp,
        decode_context_parallel_size=dcp,
        prefill_context_parallel_size=pcp,
        use_ubatching=use_ubatching,
        expert_placement_strategy=expert_placement_strategy,
        enable_eplb=enable_eplb,
    )
    # Mirrors vllm's ParallelConfig.world_size_across_dp (tp * pcp * dcp * pp * dp).
    parallel.world_size_across_dp = tp * pcp * dcp * pp * dp
    hf_text_config = SimpleNamespace(
        hidden_size=hidden_size,
        moe_intermediate_size=moe_intermediate_size,
        num_experts_per_tok=num_experts_per_tok,
    )
    model_config = SimpleNamespace(
        enforce_eager=enforce_eager,
        dtype=dtype,
        hf_text_config=hf_text_config,
        hf_quant_config=None if model_quant_type is None else {"model_quant_type": model_quant_type},
        get_num_experts=lambda: num_experts,
    )
    return SimpleNamespace(
        parallel_config=parallel,
        model_config=model_config,
        kv_transfer_config=None if kv_role is None else SimpleNamespace(kv_role=kv_role),
        use_v2_model_runner=use_v2_model_runner,
        lora_config=lora_config,
    )


GATE = AscendConfig._is_a2_megamoe_supported_by_config


class TestA2MegaMoeEligibility:
    def test_validated_shape_is_accepted(self):
        assert GATE(_vllm_config(), list(_A2_MEGA_MOE_MODEL_ARCHES)) is True

    @pytest.mark.parametrize("pcp", [2, 4, 8, 16, 32, 64])
    def test_any_pcp_size_in_range_is_accepted(self, pcp):
        """The gate is a relation on the PCP axis, not a fixed card count."""
        assert GATE(_vllm_config(pcp=pcp), list(_A2_MEGA_MOE_MODEL_ARCHES)) is True

    def test_out_of_range_pcp_is_rejected(self):
        assert GATE(_vllm_config(pcp=1), list(_A2_MEGA_MOE_MODEL_ARCHES)) is False
        assert (
            GATE(_vllm_config(pcp=_A2_MEGA_MOE_MAX_EP_SIZE + 1, num_experts=400), list(_A2_MEGA_MOE_MODEL_ARCHES))
            is False
        )

    @pytest.mark.parametrize(
        "kwargs,why",
        [
            ({"tp": 8, "pcp": 1}, "EP spans TP, tokens are not PCP-sharded"),
            ({"dp": 8, "pcp": 1}, "EP spans DP, independent request streams"),
            ({"tp": 2, "pcp": 4}, "ep_size equals 8 but mixes TP and PCP"),
            ({"dp": 2, "pcp": 4}, "ep_size equals 8 but mixes DP and PCP"),
        ],
    )
    def test_same_ep_size_different_layout_is_rejected(self, kwargs, why):
        """vLLM computes ep_size = tp * dp * pcp, so the rank count alone cannot
        distinguish these from the validated PCP-only layout."""
        assert GATE(_vllm_config(**kwargs), list(_A2_MEGA_MOE_MODEL_ARCHES)) is False, why

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"pp": 2},
            {"dcp": 2},
            {"expert_parallel": False},
            {"use_ubatching": True},
            {"expert_placement_strategy": "round_robin"},
            {"enable_eplb": True},
            {"kv_role": "kv_consumer"},
            {"kv_role": None},
            {"enforce_eager": False},
            {"use_v2_model_runner": False},
            {"dtype": "torch.float16"},
            {"lora_config": SimpleNamespace()},
            {"model_quant_type": "W8A8_DYNAMIC"},
            {"model_quant_type": None},
            {"hidden_size": 5000},
            {"hidden_size": 512},
            {"moe_intermediate_size": 300},
            {"num_experts_per_tok": 0},
            {"num_experts": 6},
            {"pcp": 5, "num_experts": 384},
        ],
    )
    def test_correctness_gates_stay_closed(self, kwargs):
        assert GATE(_vllm_config(**kwargs), list(_A2_MEGA_MOE_MODEL_ARCHES)) is False

    def test_other_architecture_is_rejected(self):
        assert GATE(_vllm_config(), ["DeepseekV32ForCausalLM"]) is False

    def test_dimensions_are_ranges_not_one_tuple(self):
        """A sibling DeepSeek-V4.1 variant inside the operator bounds passes."""
        assert (
            GATE(
                _vllm_config(hidden_size=7168, moe_intermediate_size=2048, num_experts_per_tok=8, num_experts=768),
                list(_A2_MEGA_MOE_MODEL_ARCHES),
            )
            is True
        )

    def test_missing_text_field_downgrades_instead_of_raising(self):
        cfg = _vllm_config()
        del cfg.model_config.hf_text_config.moe_intermediate_size
        assert GATE(cfg, list(_A2_MEGA_MOE_MODEL_ARCHES)) is False

    def test_missing_hf_text_config_downgrades_instead_of_raising(self):
        cfg = _vllm_config()
        cfg.model_config.hf_text_config = None
        assert GATE(cfg, list(_A2_MEGA_MOE_MODEL_ARCHES)) is False

    def test_ep_size_self_check_downgrades_if_vllm_formula_changes(self):
        """world_size_across_dp is assumed to equal pcp once TP/DP/PP are pinned;
        if vLLM changes that derivation the gate must fall back, not guess."""
        cfg = _vllm_config(pcp=8)
        cfg.parallel_config.world_size_across_dp = 16
        assert GATE(cfg, list(_A2_MEGA_MOE_MODEL_ARCHES)) is False


class TestA2RoutedExpertQuantResolution:
    """The quant clause reads the routed-expert recipe from the ModelSlim
    per-parameter description; a mixed checkpoint (W4A8 experts, W8A8 attention,
    FLOAT dense, differing draft experts) must resolve to the expert type."""

    @staticmethod
    def _cfg_with_description(desc):
        cfg = _vllm_config()
        cfg.quant_config = SimpleNamespace(quant_description=desc)
        # HF dict declares nothing; only the per-parameter map decides.
        cfg.model_config.hf_quant_config = None
        cfg.model_config.hf_config = SimpleNamespace(quantization_config={"quant_method": "ascend"})
        return cfg

    def test_routed_w4a8_with_heterogeneous_rest_passes(self):
        desc = {f"layers.{li}.ffn.experts.{ei}.w1.weight": "W4A8_DYNAMIC" for li in range(2) for ei in range(2)}
        desc.update(
            {
                "layers.0.ffn.experts.0.w1.scale_bias": "W4A8_DYNAMIC",
                "layers.0.ffn.experts.0.w1.weight_scale": "W4A8_DYNAMIC",
                "layers.0.attn.wq_b.weight": "W8A8_DYNAMIC",
                "embed.weight": "FLOAT",
                # draft experts legitimately differ; the anchor must ignore them
                "dspark.layers.0.ffn.experts.0.w1.weight": "W8A8_DYNAMIC",
                "blk.shared_expert.w1.weight": "W8A8_DYNAMIC",
            }
        )
        assert GATE(self._cfg_with_description(desc), list(_A2_MEGA_MOE_MODEL_ARCHES)) is True

    def test_mixed_routed_experts_downgrade(self):
        desc = {
            "layers.0.ffn.experts.0.w1.weight": "W4A8_DYNAMIC",
            "layers.0.ffn.experts.1.w1.weight": "W8A8_DYNAMIC",
        }
        assert GATE(self._cfg_with_description(desc), list(_A2_MEGA_MOE_MODEL_ARCHES)) is False

    def test_scale_bias_disagreeing_with_weight_downgrades(self):
        desc = {
            "layers.0.ffn.experts.0.w1.weight": "W4A8_DYNAMIC",
            "layers.0.ffn.experts.0.w1.scale_bias": "W8A8_DYNAMIC",
        }
        assert GATE(self._cfg_with_description(desc), list(_A2_MEGA_MOE_MODEL_ARCHES)) is False

    def test_no_quant_info_downgrades(self):
        cfg = _vllm_config()
        cfg.model_config.hf_quant_config = None
        cfg.model_config.hf_config = None
        assert GATE(cfg, list(_A2_MEGA_MOE_MODEL_ARCHES)) is False

    def test_hf_dict_model_quant_type_still_works(self):
        """Checkpoints that declare the recipe in the HF quantization_config keep
        working through the fallback (no quant_description present)."""
        cfg = _vllm_config()
        cfg.model_config.hf_quant_config = {"model_quant_type": "W4A8_DYNAMIC"}
        assert GATE(cfg, list(_A2_MEGA_MOE_MODEL_ARCHES)) is True
