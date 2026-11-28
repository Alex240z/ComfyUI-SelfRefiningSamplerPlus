import json
import sys
from pathlib import Path

import torch

# Ensure ComfyUI root and custom node package are importable
NODE_DIR = Path(__file__).resolve().parent.parent
COMFY_ROOT = NODE_DIR.parent.parent
sys.path.insert(0, str(COMFY_ROOT))
sys.path.insert(0, str(NODE_DIR.parent))

import comfy.model_sampling
import comfy.samplers as comfy_samplers
from comfy.k_diffusion.sampling import to_d

# Import our sampler directly
sys.path.insert(0, str(NODE_DIR))
import sampler as srp


class _MockModelSampling(comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST):
    pass


class _MockModelPatcher:
    def __init__(self, ms):
        self._ms = ms

    def get_model_object(self, name):
        if name == "model_sampling":
            return self._ms
        return None


class _MockInnerModel:
    def __init__(self):
        self.model_sampling = _MockModelSampling()
        self.inner_model = self
        self.model_patcher = _MockModelPatcher(self.model_sampling)


class _MockFlowModel:
    """Simple deterministic linear denoiser: predicts clean target x0 = target * (1 - 0.1*sigma) + 0.1*x."""

    def __init__(self, target):
        self.target = target
        self.inner_model = _MockInnerModel()
        self.calls = 0
        self.seen_sigmas = []

    def __call__(self, x, sigma, **kwargs):
        self.calls += 1
        s = float(sigma[0]) if sigma.ndim > 0 else float(sigma)
        self.seen_sigmas.append(s)
        return self.target * (1.0 - 0.1 * s) + 0.1 * x


def test_curve_evaluation():
    pts_linear = json.dumps([[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]])
    vals_lin = srp.evaluate_schedule(pts_linear, 5, scale=4, as_int=True)
    assert vals_lin == [0, 2, 4, 2, 0], f"Unexpected linear schedule: {vals_lin}"

    vals_float = srp.evaluate_schedule(pts_linear, 5, scale=1.5, as_int=False)
    assert [round(v, 4) for v in vals_float] == [0.0, 0.75, 1.5, 0.75, 0.0], f"Unexpected float schedule: {vals_float}"


def test_variance_preserving_perturbation():
    torch.manual_seed(0)
    sigma = torch.tensor(0.6)
    x0 = torch.randn(1, 4, 16, 16)
    eps_cur = torch.randn_like(x0)
    x_cur = (1.0 - sigma) * x0 + sigma * eps_cur
    noise = torch.randn_like(x0)

    # strength=0 -> exact identity
    out0 = srp._perturb_tensor(x_cur, x0, sigma, noise, 0.0, is_const=True)
    assert torch.allclose(out0, x_cur, atol=1e-6)

    # strength=1 -> exact paper perturb
    out1 = srp._perturb_tensor(x_cur, x0, sigma, noise, 1.0, is_const=True)
    expected1 = (1.0 - sigma) * x0 + sigma * noise
    assert torch.allclose(out1, expected1, atol=1e-6)

    # strength=0.5 -> implied noise has std ~ 1.0
    big_x0 = torch.zeros(1, 4, 64, 64)
    big_eps = torch.randn_like(big_x0)
    big_x = (1.0 - sigma) * big_x0 + sigma * big_eps
    big_noise = torch.randn_like(big_x0)
    out_half = srp._perturb_tensor(big_x, big_x0, sigma, big_noise, 0.5, is_const=True)
    implied_eps = (out_half - (1.0 - sigma) * big_x0) / sigma
    assert 0.95 < float(implied_eps.std()) < 1.05, f"Variance not preserved: std={implied_eps.std()}"


def test_zero_perturb_matches_euler_baseline():
    torch.manual_seed(123)
    target = torch.randn(1, 4, 8, 8)
    x0 = torch.randn(1, 4, 8, 8)
    sigmas = torch.linspace(1.0, 0.0, 7)

    m1 = _MockFlowModel(target)
    out_srp = srp.sample_selfrefine_plus(
        m1,
        x0.clone(),
        sigmas,
        substeps_curve=json.dumps([[0.0, 1.0], [1.0, 1.0]]),
        max_substeps=3,
        perturb_curve=json.dumps([[0.0, 0.0], [1.0, 0.0]]),
        perturb_strength_scale=1.0,
        seed=42,
        disable=True,
    )

    m2 = _MockFlowModel(target)
    euler = comfy_samplers.ksampler("euler")
    out_euler = euler.sampler_function(m2, x0.clone(), sigmas, disable=True)

    assert m1.calls == m2.calls == 6, f"Expected 6 NFEs, got {m1.calls} vs {m2.calls}"
    assert torch.allclose(out_srp, out_euler, atol=1e-5)


def test_cached_first_eval_and_multiple_base_samplers():
    torch.manual_seed(7)
    target = torch.randn(1, 4, 8, 8)
    x0 = torch.randn(1, 4, 8, 8)
    sigmas = torch.linspace(1.0, 0.0, 9)  # 8 steps

    # Refine only steps 2 and 3 (1 substep each -> 2 NFEs on step 2, 2 NFEs on step 3)
    sub_curve = json.dumps([[0.0, 0.0], [0.24, 0.0], [0.28, 1.0], [0.43, 1.0], [0.48, 0.0], [1.0, 0.0]])
    pert_curve = json.dumps([[0.0, 1.0], [1.0, 1.0]])

    # 1) Default None (Euler) vs explicit ksampler("euler") should match closely and have identical NFEs!
    m_default = _MockFlowModel(target)
    out_default = srp.sample_selfrefine_plus(
        m_default, x0.clone(), sigmas,
        substeps_curve=sub_curve, max_substeps=1,
        perturb_curve=pert_curve, seed=99, disable=True,
    )

    m_euler = _MockFlowModel(target)
    out_euler = srp.sample_selfrefine_plus(
        m_euler, x0.clone(), sigmas,
        substeps_curve=sub_curve, max_substeps=1,
        perturb_curve=pert_curve, base_sampler=comfy_samplers.ksampler("euler"),
        seed=99, disable=True,
    )
    assert m_default.calls == m_euler.calls, f"Cache miss! default={m_default.calls}, euler={m_euler.calls}"
    assert torch.allclose(out_default, out_euler, atol=1e-5)

    # 2) Test diverse base samplers: higher-order, ancestral, multistep, SDE
    for name in ["heun", "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "res_multistep", "er_sde"]:
        m = _MockFlowModel(target)
        base = comfy_samplers.ksampler(name)
        out = srp.sample_selfrefine_plus(
            m, x0.clone(), sigmas,
            substeps_curve=sub_curve, max_substeps=2,
            perturb_curve=json.dumps([[0.0, 1.0], [1.0, 0.3]]),
            base_sampler=base,
            extra_args={"seed": 42},
            seed=99,
            disable=True,
        )
        assert out.shape == x0.shape
        assert torch.isfinite(out).all(), f"Non-finite output for base sampler {name}"
        print(f"  [PASS] base_sampler={name:16s} | NFEs={m.calls:2d} | mean_abs_err={(out - target).abs().mean():.4f}")


def test_final_step_refinement_with_sde():
    """Ensure refining even the very last step (sigma_next == 0) does not crash SDE BrownianTree samplers."""
    torch.manual_seed(11)
    target = torch.randn(1, 4, 8, 8)
    x0 = torch.randn(1, 4, 8, 8)
    sigmas = torch.linspace(1.0, 0.0, 5)
    m = _MockFlowModel(target)
    out = srp.sample_selfrefine_plus(
        m, x0.clone(), sigmas,
        substeps_curve=json.dumps([[0.0, 1.0], [1.0, 1.0]]),
        max_substeps=1,
        perturb_curve=json.dumps([[0.0, 0.8], [1.0, 0.8]]),
        base_sampler=comfy_samplers.ksampler("dpmpp_2m_sde"),
        extra_args={"seed": 123},
        seed=5,
        disable=True,
    )
    assert torch.isfinite(out).all()


def test_perturb_strength_gt_one_sigma_boost():
    """Verify perturb_strength > 1.0 uses Restart-style sigma boost cleanly without NaNs or out-of-range sigmas."""
    torch.manual_seed(21)
    target = torch.randn(1, 4, 8, 8)
    x0 = torch.randn(1, 4, 8, 8)
    sigmas = torch.linspace(1.0, 0.0, 7)

    m = _MockFlowModel(target)
    out = srp.sample_selfrefine_plus(
        m,
        x0.clone(),
        sigmas,
        substeps_curve=json.dumps([[0.0, 1.0], [1.0, 1.0]]),
        max_substeps=1,
        perturb_curve=json.dumps([[0.0, 1.0], [1.0, 1.0]]),
        perturb_strength_scale=1.5,
        base_sampler=comfy_samplers.ksampler("dpmpp_2m_sde"),
        extra_args={"seed": 42},
        seed=13,
        disable=True,
    )
    assert torch.isfinite(out).all()
    assert all(0.0 <= s <= 1.0 + 1e-6 for s in m.seen_sigmas), f"Sigma exceeded bounds: {m.seen_sigmas}"
    # Verify boosted sigma was actually used (e.g. step 3 has sigma=0.5 -> boosted to 0.75)
    assert any(abs(s - 0.75) < 1e-4 for s in m.seen_sigmas), f"Expected boosted sigma 0.75 in {m.seen_sigmas}"


if __name__ == "__main__":
    test_curve_evaluation()
    print("[PASS] test_curve_evaluation")
    test_variance_preserving_perturbation()
    print("[PASS] test_variance_preserving_perturbation")
    test_zero_perturb_matches_euler_baseline()
    print("[PASS] test_zero_perturb_matches_euler_baseline")
    test_cached_first_eval_and_multiple_base_samplers()
    print("[PASS] test_cached_first_eval_and_multiple_base_samplers")
    test_final_step_refinement_with_sde()
    print("[PASS] test_final_step_refinement_with_sde")
    test_perturb_strength_gt_one_sigma_boost()
    print("[PASS] test_perturb_strength_gt_one_sigma_boost")
    print("ALL TESTS PASSED!")
