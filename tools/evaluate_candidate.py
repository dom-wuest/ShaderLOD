"""Re-evaluate a single trained candidate (MLP / LUT / SR) after the fact.

The optimization pipeline evaluates each candidate once, inside its trial, via
:func:`pipeline.evaluation_stage.run_evaluation`. This tool replays that exact
evaluation on an already-trained candidate so you can:

  * check generalization by evaluating on a *different* trajectory
    (``--trajectory``),
  * re-measure after a manual edit to a candidate's SR shader, or with swapped
    weights / LUT (``--inference-shader`` / ``--weights`` / ``--lut``),
  * re-measure with a different eval config (``--metric``, ``--width`` /
    ``--height``, ``--startup-frames``, ``--warmup-per-step``,
    ``--measurement-frames``, and the ``--reference-*`` timing knobs).

The reference render time is always measured fresh (never reused from the
run's ``reference_eval_report.json``): CLI overrides can change the
trajectory/resolution/reference shader, and a stored measurement stems from a
different GPU session. The fresh measurement is written to
``reference_eval_report.json`` in the output directory.

This tool collects no dataset, so it uses a single evaluation resolution for
both timing and correctness (keeping render time and the error metric
comparable). Override it with ``--width`` / ``--height``; the default is the
run's own evaluation resolution.

By default it loads the run's reference shader, the candidate's persisted
inference shader + artifacts, the run's evaluation trajectory, and the run's
evaluation config, then writes a fresh ``eval_report.json`` (plus reference /
inference / error-map images) to ``<run-dir>/analysis/<trial-id>/``. The original
run directory is never mutated.

It also archives the SPIR-V of both shaders in ``<output>/spirv/`` — dumped by
the very compile that was measured, not re-compiled afterwards (see
:mod:`common.SpirvCapture`). Pass ``--no-spirv`` to skip it.

It reuses the replay stack: :func:`visualization.run_context.load_run_render_context`
resolves backend / trial dir / shader paths, and
:func:`visualization.surrogates.load_surrogate` builds the per-backend
``attach_inference`` closure that ``run_evaluation`` needs.

W&B is run in ``disabled`` mode — ``run_evaluation`` requires a non-None run, but
nothing is uploaded. All numbers land in ``eval_report.json``.

Usage:
    uv run tools/evaluate_candidate.py RUN_DIR TRIAL_ID [options]

Examples:
    uv run tools/evaluate_candidate.py output/runs/AbC_..._922d trial_pysr_0000
    uv run tools/evaluate_candidate.py output/runs/AbC_..._569f 69vctc41 \
        --trajectory output/runs/OtherRun/trajectory.json
    uv run tools/evaluate_candidate.py output/runs/AbC_..._922d trial_pysr_0000 \
        --inference-shader /tmp/my_edited_candidate.slang
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any, Callable

import wandb

from adapter.BufferLUTAttachment import BufferLUTAttachment
from adapter.NeuralAttachment import NeuralAttachment
from common.SpirvCapture import CompilationReportCapture, SpirvCapture
from lut_buffer import FillableBufferLUT
from pipeline.config import (
    EvaluationConfig,
    RenderConfig,
    _build_evaluation,
    _build_render,
)
from pipeline.evaluation_stage import (
    measure_reference_performance,
    run_evaluation,
)
from pipeline.runtime import build_device
from renderer.Renderer import FragmentRenderer
from rtxns.NeuralModules import InferenceModule
from training_loop.trajectory import EvaluationTrajectory
from visualization.run_context import load_run_render_context
from visualization.surrogates import load_surrogate


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Re-evaluate a single trained candidate against the reference.",
    )
    p.add_argument("run_dir", type=Path, help="Path to the run directory.")
    p.add_argument(
        "trial_id",
        type=str,
        help="Trial id as named under sweep/trials/ (e.g. '69vctc41', "
        "'trial_pysr_0000').",
    )
    p.add_argument(
        "--trajectory",
        type=Path,
        default=None,
        help="Alternate trajectory.json ({'uniforms': [...]}). "
        "Default: the run's own trajectory.json.",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory. Default: <run-dir>/analysis/<trial-id>.",
    )
    # Evaluation-config overrides (default: the run's resolved evaluation config).
    p.add_argument(
        "--metric",
        choices=[
            "mse_gpu",
            "mse_cpu",
            "rmse_gpu",
            "rmse_cpu",
            "mrse_gpu",
            "mrse_cpu",
            "flip_gpu",
            "flip_cpu",
        ],
        default=None,
    )
    p.add_argument(
        "--width",
        type=int,
        default=None,
        help="Evaluation resolution width (timing + correctness). "
        "Default: the run's own evaluation resolution.",
    )
    p.add_argument(
        "--height",
        type=int,
        default=None,
        help="Evaluation resolution height (timing + correctness). "
        "Default: the run's own evaluation resolution.",
    )
    p.add_argument(
        "--startup-frames",
        type=int,
        default=None,
        help="Candidate-side frames rendered before the first step (clock ramp).",
    )
    p.add_argument(
        "--warmup-per-step",
        type=int,
        default=None,
        help="Candidate-side warmup renders per step (the reference pass has "
        "its own --reference-* knobs).",
    )
    p.add_argument(
        "--measurement-frames",
        type=int,
        default=None,
        help="Candidate-side timed renders per step.",
    )
    # Reference-pass overrides. The tool always measures a fresh reference (a
    # stored one is invalid under trajectory/resolution/shader overrides and
    # was taken in a different GPU session anyway).
    p.add_argument("--reference-startup-frames", type=int, default=None)
    p.add_argument("--reference-warmup-per-step", type=int, default=None)
    p.add_argument("--reference-measurement-frames", type=int, default=None)
    p.add_argument("--image-trajectory-point", type=float, default=None)
    p.add_argument(
        "--no-save-images",
        action="store_true",
        help="Skip writing reference/inference images.",
    )
    p.add_argument(
        "--no-spirv",
        action="store_true",
        help="Skip archiving the executed SPIR-V (written to <output>/spirv/).",
    )
    # Shader / artifact overrides (for manual edits and what-if analysis).
    p.add_argument(
        "--inference-shader",
        type=Path,
        default=None,
        help="Hand-edited candidate .slang to evaluate (any backend).",
    )
    p.add_argument(
        "--reference-shader",
        type=Path,
        default=None,
        help="Override the reference shader (default: run's canonical shader).",
    )
    p.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Alternate MLP weights.json to attach.",
    )
    p.add_argument(
        "--lut",
        type=Path,
        default=None,
        help="Alternate LUT lut.npz to attach.",
    )
    return p.parse_args(argv)


def _load_trajectory(path: Path) -> EvaluationTrajectory:
    payload = json.loads(path.read_text(encoding="utf-8"))
    uniforms = payload.get("uniforms")
    if not isinstance(uniforms, list) or not uniforms:
        raise ValueError(f"Trajectory file {path} has no non-empty 'uniforms' list.")
    return EvaluationTrajectory(uniforms=[dict(u) for u in uniforms])


def _read_lut_sampling(trial_dir: Path) -> str:
    hparams_path = trial_dir / "hparams.json"
    if hparams_path.is_file():
        hparams = json.loads(hparams_path.read_text(encoding="utf-8"))
        return str(hparams.get("sampling", "linear")).strip().lower()
    return "linear"


def _build_attach_inference(
    *,
    backend: str,
    device: Any,
    trial_dir: Path,
    weights_override: Path | None,
    lut_override: Path | None,
) -> Callable[[FragmentRenderer], None]:
    """Build the per-backend ``attach_inference`` closure.

    Mirrors :mod:`visualization.surrogates`; the explicit ``--weights`` / ``--lut``
    overrides load the artifact from an arbitrary path instead of the trial dir.
    """
    if weights_override is not None:
        module_dict = json.loads(weights_override.read_text(encoding="utf-8"))
        inference_module = InferenceModule(device, module_dict)

        def _attach_mlp(renderer: FragmentRenderer) -> None:
            renderer.attach(NeuralAttachment(inference_module, buffer_name="weights"))

        return _attach_mlp

    if lut_override is not None:
        fillable, mapping = FillableBufferLUT.load(device, lut_override)
        if mapping is None:
            raise ValueError(
                f"LUT artifact {lut_override} is missing the persisted Mapping."
            )
        linear = _read_lut_sampling(trial_dir) == "linear"
        ro_lut = fillable.to_lerp_buffer_lut() if linear else fillable.to_buffer_lut()

        def _attach_lut(renderer: FragmentRenderer) -> None:
            renderer.attach(BufferLUTAttachment(ro_lut, mapping))

        return _attach_lut

    # No artifact override: defer to the registered loader for this backend.
    surrogate = load_surrogate(backend, device=device, trial_dir=trial_dir)
    return surrogate.attach


def _apply_eval_overrides(
    eval_config: EvaluationConfig, args: argparse.Namespace
) -> EvaluationConfig:
    changes: dict[str, Any] = {}
    if args.metric is not None:
        changes["metric"] = args.metric
    if args.startup_frames is not None:
        changes["startup_frames"] = int(args.startup_frames)
    if args.warmup_per_step is not None:
        changes["warmup_per_step"] = int(args.warmup_per_step)
    if args.measurement_frames is not None:
        changes["measurement_frames"] = int(args.measurement_frames)
    if args.image_trajectory_point is not None:
        changes["image_trajectory_point"] = float(args.image_trajectory_point)
    if args.no_save_images:
        changes["save_reference_image"] = False
        changes["save_inference_image"] = False

    ref_changes: dict[str, Any] = {}
    if args.reference_startup_frames is not None:
        ref_changes["startup_frames"] = int(args.reference_startup_frames)
    if args.reference_warmup_per_step is not None:
        ref_changes["warmup_per_step"] = int(args.reference_warmup_per_step)
    if args.reference_measurement_frames is not None:
        ref_changes["measurement_frames"] = int(args.reference_measurement_frames)
    if ref_changes:
        changes["reference"] = dataclasses.replace(eval_config.reference, **ref_changes)
    return dataclasses.replace(eval_config, **changes)


def _print_comparison(
    original_path: Path, new_report: dict[str, Any], *, eval_target_changed: bool
) -> None:
    if not original_path.is_file():
        print(f"\n(no original eval_report.json at {original_path} to compare against)")
        return
    orig = json.loads(original_path.read_text(encoding="utf-8"))

    def _fmt(v: Any) -> str:
        return f"{v:.6g}" if isinstance(v, (int, float)) else str(v)

    fields = [
        "metric_name",
        "error_mean",
        "error_std",
        "reference_time_ms_mean",
        "inference_time_ms_mean",
        "speedup_ratio",
    ]
    print("\n  field                      original          re-eval")
    print("  " + "-" * 56)
    for f in fields:
        print(f"  {f:<24} {_fmt(orig.get(f)):>14}   {_fmt(new_report.get(f)):>14}")

    if eval_target_changed:
        print(
            "\n  NOTE: the evaluation target changed (trajectory / metric / "
            "resolution\n        / reference). The 'original' column is not a"
            "\n        like-for-like baseline."
        )
        return
    oe, ne = orig.get("error_mean"), new_report.get("error_mean")
    if isinstance(oe, (int, float)) and isinstance(ne, (int, float)) and oe != 0:
        print(f"\n  error_mean relative delta: {(ne - oe) / abs(oe):+.3%}")


def _print_spirv_summary(manifest: dict[str, Any], output_dir: Path) -> None:
    print(f"\nArchived SPIR-V in {output_dir}")
    for program in manifest.get("programs", []):
        kernels = ", ".join(
            f"{k['stage']} {k['bytes']}B"
            + ("" if k["blob_matches_report"] else " (UNVERIFIED size)")
            for k in program["kernels"]
        )
        note = "" if program["recompile_identical"] else "  [recompile DIFFERED]"
        print(f"  {program['name']:<10} {kernels}{note}")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    run_dir: Path = args.run_dir
    if not run_dir.is_dir():
        print(f"ERROR: run dir not found: {run_dir}", file=sys.stderr)
        return 2

    # Resolve backend / trial dir / shader paths via the replay stack. We ignore
    # its render-size and trajectory outputs; for faithful parity we take
    # render/eval from resolved_config and the trajectory verbatim from disk.
    ctx = load_run_render_context(run_dir, trial_id=args.trial_id)

    resolved_config = json.loads(
        (run_dir / "resolved_config.json").read_text(encoding="utf-8")
    )
    # Single evaluation resolution for both timing and correctness (no dataset
    # is collected here). Default to the run's own evaluation resolution
    # (correctness_resolution if set, else the render size); --width/--height
    # override it. We route the chosen size through ``render`` and clear
    # correctness_resolution so run_evaluation evaluates at exactly this size.
    cfg_render = _build_render(resolved_config.get("render", {}))
    cfg_eval = _build_evaluation(resolved_config.get("evaluation", {}))
    default_w, default_h = cfg_eval.correctness_resolution or (
        cfg_render.width,
        cfg_render.height,
    )
    eval_w = int(args.width) if args.width is not None else default_w
    eval_h = int(args.height) if args.height is not None else default_h
    render = RenderConfig(width=eval_w, height=eval_h)

    eval_config = dataclasses.replace(
        _apply_eval_overrides(cfg_eval, args), correctness_resolution=None
    )

    trajectory_path = args.trajectory or (run_dir / "trajectory.json")
    if not trajectory_path.is_file():
        print(f"ERROR: trajectory file not found: {trajectory_path}", file=sys.stderr)
        return 2
    trajectory = _load_trajectory(trajectory_path)

    canonical = args.reference_shader or ctx.canonical_shader_path
    inference = args.inference_shader or ctx.inference_shader_path
    for label, path in (("reference", canonical), ("inference", inference)):
        if not Path(path).is_file():
            print(f"ERROR: {label} shader not found: {path}", file=sys.stderr)
            return 2

    output_dir = args.output or (run_dir / "analysis" / ctx.trial_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    # The compilation reports must be captured from the moment the device
    # exists — they are logged as the shaders compile, and their `cacheSize`
    # is what proves the dumped SPIR-V is the blob that was executed.
    spirv_capture: SpirvCapture | None = None
    if not args.no_spirv:
        reports = CompilationReportCapture.install()
        device = build_device(
            include_paths=[ctx.shader_dir], enable_compilation_reports=True
        )
        spirv_capture = SpirvCapture(output_dir / "spirv", reports=reports)
    else:
        device = build_device(include_paths=[ctx.shader_dir])

    attach_inference = _build_attach_inference(
        backend=ctx.backend,
        device=device,
        trial_dir=ctx.trial_dir,
        weights_override=args.weights,
        lut_override=args.lut,
    )

    print(f"Re-evaluating {ctx.backend} candidate '{ctx.trial_id}'")
    print(f"  reference : {canonical}")
    print(f"  inference : {inference}")
    print(f"  trajectory: {trajectory_path} ({len(trajectory)} steps)")
    print(
        f"  metric    : {eval_config.metric}  "
        f"resolution={render.width}x{render.height} (timing+correctness)  "
        f"startup={eval_config.startup_frames}  "
        f"warmup={eval_config.warmup_per_step}  "
        f"frames={eval_config.measurement_frames}"
    )
    print(
        f"  ref pass  : startup={eval_config.reference.startup_frames}  "
        f"warmup={eval_config.reference.warmup_per_step}  "
        f"frames={eval_config.reference.measurement_frames}  (measured fresh)"
    )
    print(f"  output    : {output_dir}")

    # Always measure a fresh reference: a stored one is invalid under the
    # trajectory/resolution/shader overrides above and stems from a different
    # GPU session anyway. Same code path as the pipeline.
    reference_performance = measure_reference_performance(
        device=device,
        shader_config=ctx.shader_config,
        canonical_shader_path=Path(canonical),
        render=render,
        eval_config=eval_config,
        trajectory=trajectory,
        output_path=output_dir / "reference_eval_report.json",
        spirv_capture=spirv_capture,
    )

    run = wandb.init(mode="disabled", project="candidate-eval", reinit=True)
    try:
        result = run_evaluation(
            device=device,
            shader_config=ctx.shader_config,
            canonical_shader_path=Path(canonical),
            inference_shader_path=Path(inference),
            render=render,
            eval_config=eval_config,
            trajectory=trajectory,
            attach_inference=attach_inference,
            output_dir=output_dir,
            wandb_run=run,
            eval_run_name=ctx.trial_id,
            reference_performance=reference_performance,
            spirv_capture=spirv_capture,
        )
    finally:
        run.finish()

    if spirv_capture is not None:
        manifest = spirv_capture.finalize(
            device=device,
            context={
                "tool": "tools/evaluate_candidate.py",
                "run_dir": str(run_dir),
                "trial_id": ctx.trial_id,
                "backend": ctx.backend,
                "resolution": [render.width, render.height],
                "metric": eval_config.metric,
            },
        )
        _print_spirv_summary(manifest, spirv_capture.output_dir)

    print(
        f"\nDone. {result.metric_name}={result.error_mean:.6g}  "
        f"speedup={result.speedup_ratio:.3f}x"
    )
    print(f"Wrote {output_dir / 'eval_report.json'}")
    run_metric = cfg_eval.metric
    eval_target_changed = bool(
        args.trajectory
        or (eval_w, eval_h) != (default_w, default_h)
        or args.reference_shader
        or (args.metric is not None and args.metric != run_metric)
    )
    _print_comparison(
        ctx.trial_dir / "eval_report.json",
        dataclasses.asdict(result),
        eval_target_changed=eval_target_changed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
