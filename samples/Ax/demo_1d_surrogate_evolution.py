"""Ax demo: visualize how the GP surrogate evolves during 1D BO.

Same Forrester objective as demo_1d_single_objective.py. After selected trial
counts we snapshot the surrogate by calling client.predict() over a dense
grid in x, then plot:
  - the true function (grey dotted)
  - the surrogate posterior mean (solid blue)
  - the +/- 2 SEM uncertainty band (light blue)
  - the noisy observations so far (black dots with error bars)
  - the analytical global optimum (grey star)

Mirrors the explainer figure on the Ax website.

Run:  uv run python samples/Ax/demo_1d_surrogate_evolution.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ax.api.client import Client
from ax.api.configs import RangeParameterConfig


OUT_DIR = Path(__file__).parent / "out"
OUT_DIR.mkdir(exist_ok=True)

SNAPSHOTS = [6, 10, 15]  # trial counts at which to snapshot the surrogate
NUM_TRIALS = max(SNAPSHOTS)
GRID_POINTS = 200

# Small synthetic observation noise so the error bars are visible and so
# the GP has something nontrivial to fit (matches the spirit of the Ax figure).
NOISE_STD = 0.3
RNG = np.random.default_rng(42)


def forrester(x: float) -> float:
    return float((6.0 * x - 2.0) ** 2 * np.sin(12.0 * x - 4.0))


def noisy_forrester(x: float) -> float:
    return forrester(x) + float(RNG.normal(0.0, NOISE_STD))


def snapshot_surrogate(
    client: Client, xs_grid: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Query the surrogate over xs_grid. Returns (mean, sem) or None if the
    model isn't ready yet (e.g. still in the Sobol exploration phase)."""
    points = [{"x": float(x)} for x in xs_grid]
    try:
        preds = client.predict(points=points)
    except Exception as e:
        print(f"  predict() not available yet: {type(e).__name__}: {e}")
        return None
    means = np.array([p["f"][0] for p in preds])
    sems = np.array([p["f"][1] for p in preds])
    return means, sems


def main() -> None:
    client = Client()
    client.configure_experiment(
        parameters=[
            RangeParameterConfig(name="x", parameter_type="float", bounds=(0.0, 1.0))
        ],
    )
    client.configure_optimization(objective="-f")

    xs_grid = np.linspace(0.0, 1.0, GRID_POINTS)
    true_curve = np.array([forrester(float(x)) for x in xs_grid])

    observations: list[tuple[float, float]] = []  # (x, noisy_f) per trial in order
    snapshots: dict[int, dict] = {}

    for _ in range(NUM_TRIALS):
        trials = client.get_next_trials(max_trials=1)
        for trial_index, params in trials.items():
            x = float(params["x"])
            f_obs = noisy_forrester(x)
            # Pass observation noise so the GP knows the data is noisy.
            client.complete_trial(
                trial_index=trial_index,
                raw_data={"f": (f_obs, NOISE_STD)},
            )
            observations.append((x, f_obs))

        trials_done = len(observations)
        if trials_done in SNAPSHOTS:
            print(f"Snapshotting surrogate after trial {trials_done}...")
            result = snapshot_surrogate(client, xs_grid)
            if result is not None:
                means, sems = result
                snapshots[trials_done] = {
                    "means": means,
                    "sems": sems,
                    "obs": list(observations),  # copy
                }

    if not snapshots:
        print("No snapshots captured. Try increasing SNAPSHOTS to start later.")
        return

    # Plot grid of snapshots
    n = len(snapshots)
    ncols = 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(12, 4 * nrows), sharex=True, sharey=True
    )
    axes = np.atleast_1d(axes).flatten()

    argmax_idx = int(np.argmax(true_curve))  # display as star (true_curve is f)
    argmin_idx = int(np.argmin(true_curve))  # the actual optimum we minimize
    star_x = xs_grid[argmin_idx]
    star_y = true_curve[argmin_idx]

    for ax, (n_trials, snap) in zip(axes, sorted(snapshots.items())):
        means = snap["means"]
        sems = snap["sems"]
        obs = np.array(snap["obs"])

        # True function (grey dotted)
        ax.plot(xs_grid, true_curve, color="grey", ls=":", lw=2.0, label="True model")
        # Surrogate uncertainty band (mean +/- 2 SEM)
        ax.fill_between(
            xs_grid,
            means - 2.0 * sems,
            means + 2.0 * sems,
            color="steelblue",
            alpha=0.2,
        )
        # Surrogate mean (solid blue)
        ax.plot(xs_grid, means, color="steelblue", lw=2.0, label="Surrogate model")
        # Observations with error bars
        ax.errorbar(
            obs[:, 0],
            obs[:, 1],
            yerr=NOISE_STD,
            fmt="o",
            color="black",
            markersize=5,
            capsize=3,
            lw=1,
            label="Noisy observation",
        )
        # Star at the true global min (Ax figure shows global *optimum*; for our
        # minimization-of-Forrester problem the optimum is the global minimum).
        ax.plot(
            [star_x],
            [star_y],
            marker="*",
            color="grey",
            markersize=18,
            markeredgecolor="black",
            label="Global Optimum",
        )

        ax.set_title(f"After {n_trials} trials")
        ax.set_xlabel("x")
        ax.set_ylabel("f(x)")
        ax.set_xlim(0.0, 1.0)
        ax.axhline(0.0, color="lightgrey", lw=0.5)

    # Hide any unused subplots
    for ax in axes[len(snapshots) :]:
        ax.set_visible(False)

    # Single legend on the first subplot
    axes[0].legend(loc="upper left", fontsize=9, framealpha=0.95)

    fig.suptitle(
        "Ax / BoTorch GP surrogate evolution on the Forrester function", fontsize=13
    )
    out_path = OUT_DIR / "demo_1d_surrogate_evolution.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()
