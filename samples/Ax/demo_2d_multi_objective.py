"""Ax demo: 2D multi-objective Bayesian optimization (Pareto frontier).

Two competing objectives on (x1, x2) in [0, 1]^2, modelled on ZDT1:
    f1(x) = x1
    f2(x) = g(x) * (1 - sqrt(x1 / g(x)))   where g(x) = 1 + 9 * x2

Both minimized. Analytical Pareto front: f2 = 1 - sqrt(f1) for x2 = 0.

This is the pattern you want for your real workflow: f1 = "error",
f2 = something inversely correlated with "speedup" (i.e. f2 = -speedup).
Ax returns the predicted Pareto frontier instead of a single scalar.

Run:  uv run python samples/Ax/demo_2d_multi_objective.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ax.api.client import Client
from ax.api.configs import RangeParameterConfig


OUT_DIR = Path(__file__).parent / "out"
OUT_DIR.mkdir(exist_ok=True)

NUM_TRIALS = 40


def zdt1(x1: float, x2: float) -> tuple[float, float]:
    g = 1.0 + 9.0 * x2
    f1 = x1
    f2 = g * (1.0 - np.sqrt(x1 / g))
    return float(f1), float(f2)


def main() -> None:
    client = Client()
    client.configure_experiment(
        parameters=[
            RangeParameterConfig(name="x1", parameter_type="float", bounds=(0.0, 1.0)),
            RangeParameterConfig(name="x2", parameter_type="float", bounds=(0.0, 1.0)),
        ],
    )
    # Comma-separated objectives = multi-objective. Both minimized via "-".
    client.configure_optimization(objective="-f1, -f2")

    history = []  # (x1, x2, f1, f2)
    for _ in range(NUM_TRIALS):
        trials = client.get_next_trials(max_trials=1)
        for trial_index, params in trials.items():
            x1, x2 = float(params["x1"]), float(params["x2"])
            f1, f2 = zdt1(x1, x2)
            client.complete_trial(
                trial_index=trial_index, raw_data={"f1": f1, "f2": f2}
            )
            history.append((x1, x2, f1, f2))

    # use_model_predictions=False returns only observed (not surrogate-predicted)
    # Pareto points. Cleaner for visualization; predictions can include marginal
    # points where the surrogate is uncertain.
    frontier = client.get_pareto_frontier(use_model_predictions=False)
    print(f"Pareto frontier has {len(frontier)} points:")
    for params, metrics, _, _ in frontier[:10]:
        print(
            f"  x1={params['x1']:.3f}, x2={params['x2']:.3f}  ->  "
            f"f1={metrics['f1']}, f2={metrics['f2']}"
        )
    if len(frontier) > 10:
        print(f"  ... ({len(frontier) - 10} more)")

    # Plot in objective space
    arr = np.array(history)
    f1_all, f2_all = arr[:, 2], arr[:, 3]
    # Frontier metrics may be (mean, sem) tuples from model predictions; take mean.
    front_f1 = []
    front_f2 = []
    for _, metrics, _, _ in frontier:
        m1 = metrics["f1"]
        m2 = metrics["f2"]
        front_f1.append(m1[0] if isinstance(m1, tuple) else m1)
        front_f2.append(m2[0] if isinstance(m2, tuple) else m2)
    front_f1 = np.array(front_f1)
    front_f2 = np.array(front_f2)
    order = np.argsort(front_f1)

    # Analytical front
    a_f1 = np.linspace(0.0, 1.0, 200)
    a_f2 = 1.0 - np.sqrt(a_f1)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(f1_all, f2_all, c="lightgrey", s=30, label="sampled trials")
    ax.plot(a_f1, a_f2, "k--", lw=1.5, label="analytical Pareto front")
    ax.scatter(
        front_f1,
        front_f2,
        c="red",
        s=70,
        edgecolors="black",
        zorder=3,
        label="Ax Pareto frontier",
    )
    ax.plot(front_f1[order], front_f2[order], "r-", lw=1, alpha=0.5)
    ax.set_xlabel("f1 (e.g. error)")
    ax.set_ylabel("f2 (e.g. -speedup)")
    ax.set_title("Ax 2D multi-objective (ZDT1)")
    ax.legend()
    out_path = OUT_DIR / "demo_2d_multi_objective.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()
