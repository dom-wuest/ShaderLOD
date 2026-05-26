"""Ax demo: 1D single-objective Bayesian optimization on the Forrester function.

Forrester: f(x) = (6x - 2)^2 * sin(12x - 4), x in [0, 1].
Global min approx -6.0207 at x approx 0.7572.

Run:  uv run python samples/Ax/demo_1d_single_objective.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ax.api.client import Client
from ax.api.configs import RangeParameterConfig


OUT_DIR = Path(__file__).parent / "out"
OUT_DIR.mkdir(exist_ok=True)

NUM_TRIALS = 20


def forrester(x: float) -> float:
    return float((6.0 * x - 2.0) ** 2 * np.sin(12.0 * x - 4.0))


def main() -> None:
    client = Client()
    client.configure_experiment(
        parameters=[
            RangeParameterConfig(name="x", parameter_type="float", bounds=(0.0, 1.0))
        ],
    )
    # Prepend "-" to minimize. Without the sign Ax would maximize.
    client.configure_optimization(objective="-f")

    history = []  # (x, f) per trial, in trial order
    for _ in range(NUM_TRIALS):
        trials = client.get_next_trials(max_trials=1)
        for trial_index, params in trials.items():
            x = float(params["x"])
            f = forrester(x)
            client.complete_trial(trial_index=trial_index, raw_data={"f": f})
            history.append((x, f))

    best_params, prediction, _, _ = client.get_best_parameterization()
    best_x = float(best_params["x"])
    print(
        f"Best x = {best_x:.4f}  f(x) = {forrester(best_x):.4f}  (true min: x*=0.7572, f*=-6.0207)"
    )
    print(f"Model prediction at best: {prediction}")

    # Plot
    xs = np.linspace(0.0, 1.0, 400)
    ys = np.array([forrester(float(x)) for x in xs])
    sampled_x = np.array([p[0] for p in history])
    sampled_y = np.array([p[1] for p in history])
    order = np.arange(len(history))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, ys, "k-", lw=1.5, label="Forrester f(x)")
    sc = ax.scatter(
        sampled_x, sampled_y, c=order, cmap="viridis", s=40, zorder=3, label="trials"
    )
    ax.axvline(best_x, color="red", ls="--", lw=1, label=f"best x = {best_x:.3f}")
    ax.axvline(0.7572, color="grey", ls=":", lw=1, label="true x*")
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.set_title("Ax 1D single-objective (Forrester)")
    ax.legend(loc="upper left")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("trial index")
    out_path = OUT_DIR / "demo_1d.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()
