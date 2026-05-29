"""Ax demo: 2D multi-objective Bayesian optimization with an outcome constraint.

Same ZDT1-style setup as demo_2d_multi_objective.py, but with an extra
"quality" metric q(x) and an outcome constraint q >= 0.5. Demonstrates the
exact pattern you need for your real workflow:

    objective   : minimize error, maximize speedup   (multi-objective)
    constraint  : quality must stay above a floor    (outcome constraint)

Here we use:
    f1(x) = x1                                       (minimize)
    f2(x) = g(x) * (1 - sqrt(x1 / g(x)))             (minimize)
    q(x)  = 1 - x1 - (x2 - 0.2)^2                    (must be >= 0.5)

The quality constraint reduces to roughly x1 <= 0.5 along the optimal
x2 ~ 0 strip, so the feasible Pareto front is the unconstrained ZDT1 front
truncated to f1 <= 0.5.

Run:  uv run python samples/Ax/demo_2d_multi_objective_constrained.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ax.api.client import Client
from ax.api.configs import RangeParameterConfig
from ax.service.utils.best_point import is_row_feasible


OUT_DIR = Path(__file__).parent / "out"
OUT_DIR.mkdir(exist_ok=True)

NUM_TRIALS = 50
QUALITY_FLOOR = 0.5


def evaluate(x1: float, x2: float) -> dict[str, float]:
    g = 1.0 + 9.0 * x2
    f1 = x1
    f2 = g * (1.0 - np.sqrt(x1 / g))
    q = 1.0 - x1 - (x2 - 0.2) ** 2
    return {"f1": float(f1), "f2": float(f2), "q": float(q)}


def main() -> None:
    client = Client()
    client.configure_experiment(
        parameters=[
            RangeParameterConfig(name="x1", parameter_type="float", bounds=(0.0, 1.0)),
            RangeParameterConfig(name="x2", parameter_type="float", bounds=(0.0, 1.0)),
        ],
    )
    client.configure_optimization(
        objective="-f1, -f2",
        outcome_constraints=[f"q >= {QUALITY_FLOOR}"],
    )

    history = []  # (x1, x2, f1, f2, q)
    for _ in range(NUM_TRIALS):
        trials = client.get_next_trials(max_trials=1)
        for trial_index, params in trials.items():
            x1, x2 = float(params["x1"]), float(params["x2"])
            r = evaluate(x1, x2)
            client.complete_trial(trial_index=trial_index, raw_data=r)
            history.append((x1, x2, r["f1"], r["f2"], r["q"]))

    # Observed-only frontier; see comment in demo_2d_multi_objective.py.
    frontier = client.get_pareto_frontier(use_model_predictions=False)
    print(f"Constrained Pareto frontier has {len(frontier)} points.")
    for params, metrics, _, _ in frontier[:10]:
        q_val = metrics["q"]
        q_mean = q_val[0] if isinstance(q_val, tuple) else q_val
        print(
            f"  x1={params['x1']:.3f}, x2={params['x2']:.3f}  "
            f"f1={metrics['f1']}, f2={metrics['f2']}, q={q_mean:.3f}"
        )

    arr = np.array(history)
    data_df = client._experiment.lookup_data().df
    oc = client._experiment.optimization_config
    assert oc, "Missing optimization_config"
    feas_per_trial = (
        data_df.assign(_f=is_row_feasible(data_df, oc))
        .groupby("trial_index")["_f"]
        .all()
        .sort_index()
    )
    feasible = feas_per_trial.to_numpy()

    front_f1, front_f2 = [], []
    for _, metrics, _, _ in frontier:
        m1, m2 = metrics["f1"], metrics["f2"]
        front_f1.append(m1[0] if isinstance(m1, tuple) else m1)
        front_f2.append(m2[0] if isinstance(m2, tuple) else m2)
    front_f1 = np.array(front_f1)
    front_f2 = np.array(front_f2)
    order = np.argsort(front_f1)

    # Unconstrained analytical front for reference
    a_f1 = np.linspace(0.0, 1.0, 200)
    a_f2 = 1.0 - np.sqrt(a_f1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Left: parameter space, color = quality, marker = feasibility
    sc = ax1.scatter(
        arr[:, 0],
        arr[:, 1],
        c=arr[:, 4],
        cmap="RdYlGn",
        s=50,
        edgecolors="black",
        vmin=0.0,
        vmax=1.0,
    )
    fig.colorbar(sc, ax=ax1, label="quality q")
    # Mark infeasible with an X
    inf = ~feasible
    ax1.scatter(
        arr[inf, 0],
        arr[inf, 1],
        marker="x",
        c="black",
        s=80,
        label="infeasible (q < floor)",
    )
    # Quality boundary q(x1, x2) = floor  =>  x1 = 1 - floor - (x2 - 0.2)^2
    x2_curve = np.linspace(0.0, 1.0, 200)
    x1_curve = (1.0 - QUALITY_FLOOR) - (x2_curve - 0.2) ** 2
    mask = (x1_curve >= 0.0) & (x1_curve <= 1.0)
    ax1.plot(
        x1_curve[mask], x2_curve[mask], "k--", lw=1.5, label=f"q = {QUALITY_FLOOR}"
    )
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_xlabel("x1")
    ax1.set_ylabel("x2")
    ax1.set_title("Parameter space (color = q, dashed = constraint boundary)")
    ax1.legend(loc="upper right", fontsize=8)

    # Right: objective space
    ax2.scatter(
        arr[inf, 2], arr[inf, 3], c="lightgrey", s=30, label="infeasible trials"
    )
    ax2.scatter(
        arr[feasible, 2], arr[feasible, 3], c="steelblue", s=40, label="feasible trials"
    )
    ax2.plot(a_f1, a_f2, "k--", lw=1.5, label="unconstrained Pareto (ref)")
    ax2.scatter(
        front_f1,
        front_f2,
        c="red",
        s=80,
        edgecolors="black",
        zorder=3,
        label="Ax constrained frontier",
    )
    ax2.plot(front_f1[order], front_f2[order], "r-", lw=1, alpha=0.5)
    ax2.set_xlabel("f1 (e.g. error)")
    ax2.set_ylabel("f2 (e.g. -speedup)")
    ax2.set_title(f"Objective space (constraint: q >= {QUALITY_FLOOR})")
    ax2.legend(fontsize=8)

    out_path = OUT_DIR / "demo_2d_multi_objective_constrained.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()
