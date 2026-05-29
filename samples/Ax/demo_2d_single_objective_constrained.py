"""Ax demo: 2D single-objective Bayesian optimization with constraints.

Branin function on x1 in [-5, 10], x2 in [0, 15].
Three global minima with f approx 0.397887:
    (-pi, 12.275), (pi, 2.275), (9.42478, 2.475)

Constraints:
  - Parameter constraint: x1 + x2 <= 10
        Cuts off the (9.42, 2.48) optimum (sum 11.9). Handed to Ax via
        configure_experiment, so infeasible candidates are never sampled.
  - Outcome constraint:    budget <= 100, where budget = x1^2 + x2^2
        Cuts off the (-pi, 12.275) optimum (budget 160.5). Modelled by a
        second metric Ax learns from observed values, so the optimizer
        steers the search toward feasible parameters over time.

Only the (pi, 2.275) optimum remains feasible.

Run:  uv run python samples/Ax/demo_2d_single_objective_constrained.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from ax.api.client import Client
from ax.api.configs import RangeParameterConfig
from ax.service.utils.best_point import is_row_feasible


OUT_DIR = Path(__file__).parent / "out"
OUT_DIR.mkdir(exist_ok=True)

NUM_TRIALS = 40
SUM_LIMIT = 10.0
BUDGET_LIMIT = 100.0


def branin(x1: float, x2: float) -> float:
    a = 1.0
    b = 5.1 / (4.0 * np.pi**2)
    c = 5.0 / np.pi
    r = 6.0
    s = 10.0
    t = 1.0 / (8.0 * np.pi)
    return float(a * (x2 - b * x1**2 + c * x1 - r) ** 2 + s * (1 - t) * np.cos(x1) + s)


def budget(x1: float, x2: float) -> float:
    return float(x1**2 + x2**2)


def main() -> None:
    client = Client()
    client.configure_experiment(
        parameters=[
            RangeParameterConfig(
                name="x1", parameter_type="float", bounds=(-5.0, 10.0)
            ),
            RangeParameterConfig(name="x2", parameter_type="float", bounds=(0.0, 15.0)),
        ],
        parameter_constraints=[f"x1 + x2 <= {SUM_LIMIT}"],
    )
    client.configure_optimization(
        objective="-f",
        outcome_constraints=[f"budget <= {BUDGET_LIMIT}"],
    )

    history = []  # (x1, x2, f, budget) per trial
    for _ in range(NUM_TRIALS):
        trials = client.get_next_trials(max_trials=1)
        for trial_index, params in trials.items():
            x1, x2 = float(params["x1"]), float(params["x2"])
            f_val = branin(x1, x2)
            b_val = budget(x1, x2)
            client.complete_trial(
                trial_index=trial_index, raw_data={"f": f_val, "budget": b_val}
            )
            history.append((x1, x2, f_val, b_val))

    best_params, prediction, _, _ = client.get_best_parameterization()
    bx1, bx2 = float(best_params["x1"]), float(best_params["x2"])
    print(
        f"Best feasible (x1, x2) = ({bx1:.3f}, {bx2:.3f})  "
        f"f = {branin(bx1, bx2):.4f}  budget = {budget(bx1, bx2):.2f}"
    )
    print("Expected target: (pi, 2.275) approx (3.142, 2.275), f approx 0.398")
    print(f"Model prediction: {prediction}")

    # Plot
    gx = np.linspace(-5.0, 10.0, 200)
    gy = np.linspace(0.0, 15.0, 200)
    GX, GY = np.meshgrid(gx, gy)
    GZ = np.vectorize(branin)(GX, GY)

    arr = np.array(history)
    # Parameter constraints are enforced at generation, so only the outcome
    # constraint (budget <= BUDGET_LIMIT) can flag a trial as infeasible.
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

    fig, ax = plt.subplots(figsize=(8, 7))
    cs = ax.contourf(GX, GY, np.log1p(GZ), levels=25, cmap="viridis", alpha=0.85)
    fig.colorbar(cs, ax=ax, label="log(1 + f)")

    # Parameter constraint line: x1 + x2 = SUM_LIMIT
    line_x = np.array([-5.0, 10.0])
    line_y = SUM_LIMIT - line_x
    ax.plot(line_x, line_y, "w--", lw=1.5, label=f"x1 + x2 = {SUM_LIMIT}")
    ax.fill_between(line_x, line_y, 15.0, color="white", alpha=0.25)

    # Outcome constraint circle: x1^2 + x2^2 = BUDGET_LIMIT
    circle = Circle(
        (0, 0),
        np.sqrt(BUDGET_LIMIT),
        fill=False,
        color="red",
        lw=1.5,
        ls="--",
        label=f"budget = {BUDGET_LIMIT}",
    )
    ax.add_patch(circle)

    ax.scatter(
        arr[feasible, 0],
        arr[feasible, 1],
        c="white",
        edgecolors="black",
        s=40,
        zorder=3,
        label="feasible trials",
    )
    ax.scatter(
        arr[~feasible, 0],
        arr[~feasible, 1],
        c="grey",
        edgecolors="black",
        marker="x",
        s=40,
        zorder=3,
        label="infeasible trials",
    )

    # Known minima
    minima = np.array([(-np.pi, 12.275), (np.pi, 2.275), (9.42478, 2.475)])
    ax.scatter(
        minima[:, 0],
        minima[:, 1],
        marker="P",
        c="orange",
        s=120,
        edgecolors="black",
        zorder=4,
        label="Branin minima",
    )
    ax.scatter(
        [bx1],
        [bx2],
        marker="*",
        c="red",
        s=250,
        edgecolors="black",
        zorder=5,
        label="best found",
    )

    ax.set_xlim(-5, 10)
    ax.set_ylim(0, 15)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title("Ax 2D + parameter & outcome constraints (Branin)")
    ax.legend(loc="upper right", fontsize=8)
    out_path = OUT_DIR / "demo_2d_constrained.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()
