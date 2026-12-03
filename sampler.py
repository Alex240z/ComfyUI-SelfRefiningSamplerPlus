import json
import math
import torch
from tqdm.auto import tqdm

import comfy.model_sampling
from comfy.nested_tensor import NestedTensor


DEFAULT_SUBSTEPS_CURVE = json.dumps([
    [0.0, 0.0],
    [0.08, 0.0],
    [0.10, 1.0],
    [0.28, 1.0],
    [0.32, 0.34],
    [0.70, 0.34],
    [0.74, 0.0],
    [1.0, 0.0],
])

DEFAULT_PERTURB_CURVE = json.dumps([
    [0.0, 1.0],
    [1.0, 1.0],
])


def parse_curve_points(curve_str, default_val=1.0):
    """Parse a JSON list of [x, y] control points, sorted by x and clamped to [0, 1]."""
    if not curve_str or not isinstance(curve_str, str):
        return [(0.0, default_val), (1.0, default_val)]
    try:
        raw = json.loads(curve_str)
    except (json.JSONDecodeError, TypeError):
        return [(0.0, default_val), (1.0, default_val)]

    pts = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                x = max(0.0, min(1.0, float(item[0])))
                y = max(0.0, min(1.0, float(item[1])))
                pts.append((x, y))

    if not pts:
        return [(0.0, default_val), (1.0, default_val)]

    pts.sort(key=lambda p: p[0])
    # Deduplicate identical x coordinates by keeping the last point at that x
    dedup = []
    for x, y in pts:
        if dedup and math.isclose(dedup[-1][0], x, abs_tol=1e-6):
            dedup[-1] = (x, y)
        else:
            dedup.append((x, y))
    return dedup


def evaluate_curve(pts, t):
    """Evaluate a piecewise-linear curve at normalized position t in [0, 1]."""
    if len(pts) == 1:
        return pts[0][1]
    if t <= pts[0][0]:
        return pts[0][1]
    if t >= pts[-1][0]:
        return pts[-1][1]

    idx = len(pts) - 2
    for i in range(len(pts) - 1):
        if pts[i][0] <= t < pts[i + 1][0]:
            idx = i
            break

    x0, y0 = pts[idx]
    x1, y1 = pts[idx + 1]
    dx = max(1e-9, x1 - x0)
    u = (t - x0) / dx
    return y0 + u * (y1 - y0)


def evaluate_schedule(curve_str, total_steps, scale=1.0, as_int=False, default_val=1.0):
    """Sample a normalized [0, 1] curve across total_steps denoising steps and scale by `scale`."""
    if total_steps <= 0:
        return []
    pts = parse_curve_points(curve_str, default_val=default_val)
    denom = max(1, total_steps - 1)
    values = []
    for i in range(total_steps):
        t = i / denom if total_steps > 1 else 0.0
        y = evaluate_curve(pts, t) * scale
        if as_int:
            values.append(max(0, int(round(y))))
        else:
            values.append(max(0.0, float(y)))
    return values


def _is_nested(value):
    return isinstance(value, NestedTensor) or (
        hasattr(value, "is_nested") and hasattr(value, "tensors")
    )


def _get_model_sampling(model):
    cur = model
    for _ in range(5):
        ms = getattr(cur, "model_sampling", None)
        if ms is not None:
            return ms
        cur = getattr(cur, "inner_model", None)
        if cur is None:
            break
    return None


def _is_const_flow_matching(model, sigma):
    """Detect whether the underlying ComfyUI model uses CONST (flow matching) noise scaling."""
    ms = _get_model_sampling(model)
    if ms is not None:
        return isinstance(ms, comfy.model_sampling.CONST)
    # Fallback heuristic: flow-matching sigmas live in [0, 1]
    return float(sigma) <= 1.0 + 1e-4


def _get_sigma_max(model, is_const):
    ms = _get_model_sampling(model)
    if ms is not None and hasattr(ms, "sigma_max"):
        return float(ms.sigma_max)
    return 1.0 if is_const else 14.6146


def _randn_like(x, generator):
    if _is_nested(x):
        return NestedTensor([
            torch.randn(t.shape, device="cpu", generator=generator).to(t)
            for t in x.tensors
        ])
    return torch.randn(x.shape, device="cpu", generator=generator).to(x)


def _lerp_state(a, b, weight):
    """Fused linear interpolation a + weight * (b - a), supporting NestedTensor."""
    if _is_nested(a):
        return NestedTensor([
            torch.lerp(ta, tb, weight)
            for ta, tb in zip(a.tensors, b.tensors)
        ])
    return torch.lerp(a, b, weight)


def _perturb_tensor(x_cur, denoised, sigma, noise, strength, is_const, sigma_eff=None):
    """Perturbation operator supporting both partial (0..1) and sigma-boosted (>1) strengths.

    - strength == 0.0: identity (x_cur).
    - 0 < strength < 1: variance-preserving noise mixing at fixed sigma:
        eps_mix = sqrt(1 - p^2) * eps_cur + p * noise
    - strength == 1.0: exact paper Perturb at sigma:
        (1 - sigma) * denoised + sigma * noise (CONST) or denoised + sigma * noise (EPS/EDM).
    - strength > 1.0: Restart-style sigma boost to sigma_eff = min(sigma_max, sigma * strength)
        with full fresh unit-variance noise at sigma_eff.
    """
    target_sigma_f = float(sigma_eff if sigma_eff is not None else sigma)
    if strength >= 1.0 - 1e-6:
        if is_const:
            return torch.lerp(denoised, noise, target_sigma_f)
        return torch.add(denoised, noise, alpha=target_sigma_f)

    sigma_f = float(sigma)
    if strength <= 1e-6 or sigma_f <= 1e-8:
        return x_cur

    keep = math.sqrt(max(0.0, 1.0 - strength * strength))
    if is_const:
        # Algebraically equivalent to (1 - s) * denoised + s * (keep * eps_cur + strength * noise)
        # without dividing/multiplying by sigma or allocating intermediate eps tensors.
        out = x_cur.mul(keep)
        out.add_(denoised, alpha=(1.0 - keep) * (1.0 - sigma_f))
        out.add_(noise, alpha=sigma_f * strength)
        return out
    out = torch.lerp(denoised, x_cur, keep)
    out.add_(noise, alpha=sigma_f * strength)
    return out


def _perturb_state(x_cur, denoised, sigma, generator, strength, is_const, sigma_eff=None):
    noise = _randn_like(x_cur, generator)
    if _is_nested(x_cur):
        return NestedTensor([
            _perturb_tensor(xc, dn, sigma, ns, strength, is_const, sigma_eff=sigma_eff)
            for xc, dn, ns in zip(x_cur.tensors, denoised.tensors, noise.tensors)
        ])
    return _perturb_tensor(x_cur, denoised, sigma, noise, strength, is_const, sigma_eff=sigma_eff)


def _reproject_to_sigma(x_boost, denoised, sigma_eff, sigma):
    """Deterministically project a boosted-sigma state back to sigma along the ODE line."""
    return _lerp_state(denoised, x_boost, float(sigma) / float(sigma_eff))


class _CachedFirstEvalModel:
    """Wraps a ComfyUI k-diffusion model wrapper to reuse one already-computed denoised prediction.

    When advancing sigma_i -> sigma_{i+1} with an external base_sampler right after P&P refinement,
    the base_sampler's first model call at (x_refined, sigma_i) hits this cache and avoids a wasted NFE.
    All attribute lookups (e.g. inner_model, model_sampling, model_patcher) are transparently forwarded.
    """

    def __init__(self, model, cached_x, cached_sigma, cached_denoised):
        self._model = model
        self._cached_x = cached_x
        self._cached_sigma = float(cached_sigma)
        self._cached_denoised = cached_denoised
        self._used = False

    def __getattr__(self, name):
        return getattr(self._model, name)

    def __call__(self, x, sigma, **kwargs):
        if not self._used and x is self._cached_x:
            sigma_val = float(sigma[0]) if sigma.ndim > 0 else float(sigma)
            if math.isclose(sigma_val, self._cached_sigma, rel_tol=1e-5, abs_tol=1e-7):
                self._used = True
                return self._cached_denoised
        self._used = True
        return self._model(x, sigma, **kwargs)


def _run_base_sampler_segment(base_sampler, model, x, sigmas_slice, step_offset, extra_args, callback, seed_offset):
    """Run an external KSAMPLER on a contiguous slice of sigmas, remapping callback step indices."""
    seg_extra_args = dict(extra_args)
    if "seed" in seg_extra_args and seg_extra_args["seed"] is not None:
        seg_extra_args["seed"] = int(seg_extra_args["seed"]) + seed_offset

    def seg_callback(info):
        if callback is not None:
            remapped = dict(info)
            remapped["i"] = info["i"] + step_offset
            callback(remapped)

    return base_sampler.sampler_function(
        model,
        x,
        sigmas_slice.clone(),
        extra_args=seg_extra_args,
        callback=seg_callback,
        disable=True,
        **base_sampler.extra_options,
    )


def _compute_uncertainty(diff, metric):
    if metric == "l2_norm":
        return torch.linalg.vector_norm(diff, ord=2, dim=1).div_(diff.shape[1])
    # Paper Eq. (10): channel-averaged L1 norm (in-place abs on temporary diff tensor)
    return diff.abs_().mean(dim=1)


def _channel_std(tensor):
    """Per-channel standard deviation over all non-(batch, channel) dims in float32."""
    if _is_nested(tensor):
        return [_channel_std(t) for t in tensor.tensors]
    if tensor.ndim <= 2:
        return None
    dims = tuple(range(2, tensor.ndim))
    return tensor.float().std(dim=dims, keepdim=True, unbiased=False)


def _match_channel_std(tensor, ref_std, clamp_min=0.5, clamp_max=2.0):
    """Rescale per-channel deviations around each channel's mean to match `ref_std`."""
    if ref_std is None:
        return tensor
    if _is_nested(tensor):
        return NestedTensor([
            _match_channel_std(t, r, clamp_min=clamp_min, clamp_max=clamp_max)
            for t, r in zip(tensor.tensors, ref_std)
        ])
    if tensor.ndim <= 2:
        return tensor
    dims = tuple(range(2, tensor.ndim))
    t_f = tensor.float()
    mean = t_f.mean(dim=dims, keepdim=True)
    centered = t_f - mean
    cur_std = centered.pow(2).mean(dim=dims, keepdim=True).sqrt()
    scale = (ref_std / cur_std.clamp_min(1e-6)).clamp(clamp_min, clamp_max)
    scale = torch.where(cur_std > 1e-6, scale, torch.ones_like(scale))
    return (mean + centered * scale).to(dtype=tensor.dtype)


def sample_selfrefine_plus(
    model,
    x,
    sigmas,
    substeps_curve=DEFAULT_SUBSTEPS_CURVE,
    max_substeps=3,
    perturb_curve=DEFAULT_PERTURB_CURVE,
    perturb_strength_scale=1.0,
    uncertainty_metric="l1_mean",
    certain_percentage=0.999,
    uncertainty_threshold=0.25,
    base_sampler=None,
    extra_args=None,
    callback=None,
    disable=None,
    verbose=False,
    video_shape=None,
    seed=None,
    variance_preservation="off",
):
    extra_args = {} if extra_args is None else extra_args
    total_steps = len(sigmas) - 1
    if total_steps <= 0:
        return x

    if base_sampler is not None and not hasattr(base_sampler, "sampler_function"):
        raise ValueError(
            "Connected sampler does not expose 'sampler_function' (expected a KSAMPLER-compatible sampler)."
        )

    substeps_plan = evaluate_schedule(
        substeps_curve,
        total_steps,
        scale=max_substeps,
        as_int=True,
        default_val=0.0,
    )
    perturb_plan = evaluate_schedule(
        perturb_curve,
        total_steps,
        scale=perturb_strength_scale,
        as_int=False,
        default_val=1.0,
    )

    # Hoist sigmas to Python floats once to avoid per-step GPU->CPU syncs
    sigmas_cpu = sigmas.detach().to("cpu", dtype=torch.float64).tolist()

    if verbose:
        tqdm.write(f"[SelfRefine+] total_steps={total_steps}, base_sampler={getattr(getattr(base_sampler, 'sampler_function', None), '__name__', 'euler')}")
        for idx in range(total_steps):
            if substeps_plan[idx] > 0 and perturb_plan[idx] > 1e-6:
                tqdm.write(f"  step {idx:2d} (sigma={sigmas_cpu[idx]:.4f}): substeps={substeps_plan[idx]}, perturb={perturb_plan[idx]:.3f}")

    sigma_in = x.new_ones([x.shape[0]])
    is_const = _is_const_flow_matching(model, sigmas_cpu[0])
    sigma_max = _get_sigma_max(model, is_const)

    if seed is not None:
        generator = torch.Generator(torch.device("cpu")).manual_seed(int(seed))
    else:
        generator = torch.Generator(torch.device("cpu"))

    pbar = tqdm(total=total_steps, disable=disable, desc="SelfRefine+")

    try:
        i = 0
        while i < total_steps:
            num_substeps = substeps_plan[i]
            p_strength = perturb_plan[i]
            sigma_f = sigmas_cpu[i]
            use_refine = num_substeps > 0 and p_strength > 1e-6 and sigma_f > 1e-8

            # Fast path for contiguous unrefined spans when using an external base_sampler:
            # Running the whole unrefined span in one call preserves multistep history
            # (e.g., dpmpp_2m, dpmpp_2m_sde, res_multistep, deis, ipndm, sa_solver).
            if not use_refine and base_sampler is not None:
                span_end = i + 1
                while span_end < total_steps:
                    if substeps_plan[span_end] > 0 and perturb_plan[span_end] > 1e-6 and sigmas_cpu[span_end] > 1e-8:
                        break
                    span_end += 1

                pbar.set_description(f"SelfRefine+ (base {i}-{span_end - 1}/{total_steps})")
                x = _run_base_sampler_segment(
                    base_sampler,
                    model,
                    x,
                    sigmas[i : span_end + 1],
                    step_offset=i,
                    extra_args=extra_args,
                    callback=callback,
                    seed_offset=i * 1009,
                )
                pbar.update(span_end - i)
                i = span_end
                continue

            sigma, sigma_next = sigmas[i], sigmas[i + 1]
            sigma_next_f = sigmas_cpu[i + 1]

            if not use_refine:
                # Default Euler step (no refinement)
                pbar.set_description("SelfRefine+")
                denoised = model(x, sigma * sigma_in, **extra_args)
                if callback is not None:
                    callback({"x": x, "i": i, "sigma": sigma, "sigma_hat": sigma, "denoised": denoised})
                if sigma_next_f == 0.0 or sigma_f <= 1e-8:
                    x = denoised
                else:
                    x = _lerp_state(denoised, x, sigma_next_f / sigma_f)
                pbar.update(1)
                i += 1
                continue

            # --- Predict-and-Perturb (P&P) Refinement at sigma (or boosted sigma_eff when p > 1) ---
            m = num_substeps + 1
            prev_certain_mask = None
            prev_denoised_video = None
            prev_denoised_full = None
            prev_x_in_video = None
            prev_x_in_full = None
            is_certain = False
            nested = _is_nested(x)

            vp_match_denoised = variance_preservation in ("match_denoised", "match_both")
            vp_match_latent = variance_preservation in ("match_latent", "match_both")
            ref_x_std = _channel_std(x) if vp_match_latent else None
            ref_denoised_std = None

            # When p_strength > 1.0, boost noise level to sigma_eff (Restart-style) while staying <= sigma_max
            if p_strength > 1.0 + 1e-6:
                cap = min(sigma_max, 0.999) if is_const else sigma_max
                sigma_eff_f = max(sigma_f, min(cap, sigma_f * p_strength))
                sigma_eff = sigma.new_tensor(sigma_eff_f)
            else:
                sigma_eff_f = sigma_f
                sigma_eff = sigma
            use_sigma_boost = sigma_eff_f > sigma_f + 1e-6

            for ii in range(m):
                pbar.set_description(f"SelfRefine+ {i}/{total_steps} (sub {ii + 1}/{m}, p={p_strength:.2f})")
                if is_certain:
                    break

                if ii == 0:
                    x_model_in = x
                    eval_sigma = sigma
                    eval_sigma_f = sigma_f
                else:
                    eval_sigma = sigma_eff if use_sigma_boost else sigma
                    eval_sigma_f = sigma_eff_f if use_sigma_boost else sigma_f
                    x_model_in = _perturb_state(
                        prev_x_in_full,
                        prev_denoised_full,
                        sigma_f,
                        generator,
                        p_strength,
                        is_const,
                        sigma_eff=eval_sigma_f,
                    )
                    if vp_match_latent and not use_sigma_boost:
                        x_model_in = _match_channel_std(x_model_in, ref_x_std)

                denoised = model(x_model_in, eval_sigma * sigma_in, **extra_args)

                if vp_match_denoised:
                    if ii == 0:
                        ref_denoised_std = _channel_std(denoised)
                    else:
                        denoised = _match_channel_std(denoised, ref_denoised_std)

                # If we perturbed to a boosted sigma_eff > sigma, re-project back to sigma
                # so x_in lives at exact noise level sigma for masking and base_sampler stepping.
                if ii > 0 and use_sigma_boost:
                    x_in = _reproject_to_sigma(x_model_in, denoised, eval_sigma_f, sigma_f)
                    if vp_match_latent:
                        x_in = _match_channel_std(x_in, ref_x_std)
                else:
                    x_in = x_model_in

                if callback is not None:
                    callback({"x": x_in, "i": i, "sigma": sigma, "sigma_hat": eval_sigma, "denoised": denoised})

                # Separate video/audio if flat 3D joint latent (KJNodes LTX2 compatibility)
                use_video_split = (not nested) and (x_in.ndim == 3) and (video_shape is not None)
                if use_video_split:
                    cut = math.prod(video_shape[1:])
                    denoised_video = denoised[:, :, :cut].reshape([denoised.shape[0]] + list(video_shape)[1:])
                    x_in_video = x_in[:, :, :cut].reshape([x_in.shape[0]] + list(video_shape)[1:])
                else:
                    denoised_video = denoised
                    x_in_video = x_in

                if (not nested) and prev_denoised_video is not None and uncertainty_threshold > 0.0:
                    diff = denoised_video - prev_denoised_video
                    uncertainty = _compute_uncertainty(diff, uncertainty_metric)
                    certain_mask = uncertainty < uncertainty_threshold

                    if prev_certain_mask is not None:
                        certain_mask |= prev_certain_mask

                    # Only sync certain_ratio to CPU when early-exit can still trigger or verbose logging is enabled
                    if ii + 1 < m or verbose:
                        certain_ratio = certain_mask.count_nonzero().item() / max(1, certain_mask.numel())
                        if verbose:
                            tqdm.write(
                                f"  step {i} sub {ii + 1}/{m}: unc=[{uncertainty.min().item():.4f}, {uncertainty.max().item():.4f}], "
                                f"certain={certain_ratio:.4f}"
                            )
                        if certain_ratio > certain_percentage:
                            is_certain = True

                    mask_unsq = certain_mask.unsqueeze(1)
                    x_in_video = torch.where(mask_unsq, prev_x_in_video, x_in_video)
                    denoised_video = torch.where(mask_unsq, prev_denoised_video, denoised_video)

                    if use_video_split:
                        x_in_full = x_in.clone()
                        x_in_full[:, :, :cut] = x_in_video.reshape([x_in_video.shape[0], x_in.shape[1], -1])
                        denoised_full = denoised.clone()
                        denoised_full[:, :, :cut] = denoised_video.reshape([denoised_video.shape[0], denoised.shape[1], -1])
                    else:
                        x_in_full = x_in_video
                        denoised_full = denoised_video

                    prev_certain_mask = certain_mask
                    prev_denoised_video = denoised_video
                    prev_denoised_full = denoised_full
                    prev_x_in_video = x_in_video
                    prev_x_in_full = x_in_full
                else:
                    prev_denoised_video = denoised_video
                    prev_denoised_full = denoised
                    prev_x_in_video = x_in_video
                    prev_x_in_full = x_in

            # --- Advance sigma_i -> sigma_{i+1} from refined (prev_x_in_full, prev_denoised_full) ---
            if sigma_next_f == 0.0 or sigma_f <= 1e-8:
                x = prev_denoised_full
            elif base_sampler is None:
                x = _lerp_state(prev_denoised_full, prev_x_in_full, sigma_next_f / sigma_f)
            else:
                cached_model = _CachedFirstEvalModel(model, prev_x_in_full, sigma_f, prev_denoised_full)
                # Callback already fired during P&P for step i; avoid duplicate preview spam
                x = _run_base_sampler_segment(
                    base_sampler,
                    cached_model,
                    prev_x_in_full,
                    sigmas[i : i + 2],
                    step_offset=i,
                    extra_args=extra_args,
                    callback=None,
                    seed_offset=i * 1009,
                )

            pbar.update(1)
            i += 1
    finally:
        pbar.close()

    return x
