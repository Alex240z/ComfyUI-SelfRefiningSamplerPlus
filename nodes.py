from comfy_api.latest import io
from comfy.samplers import KSAMPLER

from .sampler import (
    DEFAULT_PERTURB_CURVE,
    DEFAULT_SUBSTEPS_CURVE,
    sample_selfrefine_plus,
)


class SamplerSelfRefinePlus(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SamplerSelfRefinePlus",
            display_name="Self-Refining Sampler+",
            category="sampling/custom_sampling/samplers",
            description=(
                "Enhanced Self-Refining Video/Image Sampler (arXiv:2601.18577) with interactive 2D "
                "curve editors for per-step P&P substeps and perturbation strength, plus optional base sampler."
            ),
            inputs=[
                io.Int.Input(
                    "steps",
                    default=20,
                    min=1,
                    max=1000,
                    step=1,
                    tooltip="Step count used for the curve editors' X-axis grid and step preview (runtime adapts to actual sigmas length).",
                ),
                io.Int.Input(
                    "max_substeps",
                    default=3,
                    min=0,
                    max=20,
                    step=1,
                    tooltip="Maximum P&P refinement substeps per step (curve Y=0..1 is a ratio of max_substeps).",
                ),
                io.String.Input(
                    "substeps_curve",
                    default=DEFAULT_SUBSTEPS_CURVE,
                    multiline=False,
                    tooltip="JSON control points [[x, y], ...] where y in [0, 1] is the ratio of max_substeps.",
                ),
                io.Float.Input(
                    "perturb_strength_scale",
                    default=1.0,
                    min=0.0,
                    max=3.0,
                    step=0.05,
                    round=False,
                    tooltip=(
                        "Maximum perturbation strength (curve Y=0..1 is scaled by this value). "
                        "0..1 = variance-preserving noise mixing at fixed sigma; "
                        ">1.0 = Restart-style sigma boost (denoises from sigma * strength, clamped to sigma_max)."
                    ),
                ),
                io.String.Input(
                    "perturb_curve",
                    default=DEFAULT_PERTURB_CURVE,
                    multiline=False,
                    tooltip="JSON control points [[x, y], ...] where y in [0, 1] is scaled by perturb_strength_scale.",
                ),
                io.Combo.Input(
                    "uncertainty_metric",
                    options=["l1_mean", "l2_norm"],
                    default="l1_mean",
                    tooltip="Uncertainty map metric: l1_mean (Paper Eq. 10) or l2_norm (KJNodes style).",
                ),
                io.Float.Input(
                    "uncertainty_threshold",
                    default=0.25,
                    min=0.0,
                    max=2.0,
                    step=0.01,
                    round=False,
                    tooltip="Threshold below which a spatio-temporal region is considered certain and preserved. Set 0 to disable masking.",
                ),
                io.Float.Input(
                    "certain_percentage",
                    default=0.999,
                    min=0.0,
                    max=1.0,
                    step=0.001,
                    round=False,
                    tooltip="Early-exit threshold: stop further P&P substeps once this fraction of regions is certain.",
                ),
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    step=1,
                    tooltip="Random seed for P&P perturbation noise.",
                ),
                io.Boolean.Input(
                    "verbose",
                    default=False,
                    tooltip="Log per-step schedule and uncertainty statistics to the console.",
                ),
                io.Combo.Input(
                    "variance_preservation",
                    options=["off", "match_denoised", "match_latent", "match_both"],
                    default="off",
                    tooltip=(
                        "Prevent contrast/saturation washout across P&P substeps by matching per-channel std "
                        "to substep 0: off (original), match_denoised (restore denoised contrast), "
                        "match_latent (keep re-noised latent on sigma's variance shell), or match_both."
                    ),
                ),
                io.Sampler.Input(
                    "sampler",
                    optional=True,
                    tooltip=(
                        "Optional base sampler for stepping sigma_i -> sigma_{i+1} (defaults to Euler). "
                        "Unrefined contiguous spans run as a single call to preserve multistep history."
                    ),
                ),
                io.Latent.Input(
                    "latent",
                    optional=True,
                    tooltip="Optional latent input to get video shape for flat 3D joint audio/video latents (e.g. LTX2).",
                ),
            ],
            outputs=[io.Sampler.Output()],
        )

    @classmethod
    def execute(
        cls,
        steps,
        max_substeps,
        substeps_curve,
        perturb_strength_scale,
        perturb_curve,
        uncertainty_metric,
        uncertainty_threshold,
        certain_percentage,
        seed,
        verbose,
        variance_preservation="off",
        sampler=None,
        latent=None,
    ) -> io.NodeOutput:
        video_shape = None
        if latent is not None and "samples" in latent and hasattr(latent["samples"], "shape"):
            video_shape = latent["samples"].shape

        out_sampler = KSAMPLER(
            sample_selfrefine_plus,
            {
                "substeps_curve": substeps_curve,
                "max_substeps": int(max_substeps),
                "perturb_curve": perturb_curve,
                "perturb_strength_scale": float(perturb_strength_scale),
                "uncertainty_metric": uncertainty_metric,
                "certain_percentage": float(certain_percentage),
                "uncertainty_threshold": float(uncertainty_threshold),
                "base_sampler": sampler,
                "verbose": bool(verbose),
                "video_shape": video_shape,
                "seed": int(seed),
                "variance_preservation": variance_preservation,
            },
        )
        return io.NodeOutput(out_sampler)
