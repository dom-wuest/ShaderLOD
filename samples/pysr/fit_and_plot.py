"""PySR sample 1: fit a symbolic expression to artificial data and plot it.

Creates a 1D synthetic dataset (a known closed-form function plus a little
Gaussian noise), runs PySR's symbolic regression on it, and visualises:
  - the true generating function (grey dotted)
  - the noisy training samples (black dots)
  - the best discovered expression evaluated on a dense grid (solid blue)

It also prints the full Pareto front (the hall-of-fame of expressions trading
accuracy against complexity) so you can see that *one* PySR run yields *many*
candidate expressions, not just one. That property is what the second sample
(feedback_loop.py) builds an outer evaluation loop around.

This mirrors how the pipeline would feed PySR: the dataset arrays in
``DatasetPayload`` are ``(n, fan_in + fan_out)`` float rows; here ``X`` is the
``fan_in`` input columns and ``y`` the ``fan_out`` output column(s).

Run:  uv run python samples/pysr/fit_and_plot.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from pysr import PySRRegressor


OUT_DIR = Path(__file__).parent / "out"
OUT_DIR.mkdir(exist_ok=True)

N_SAMPLES = 100
NOISE_STD = 0.15
DOMAIN = (-8.0, 8.0)
GRID_POINTS = 400
RNG = np.random.default_rng(0)


def target_fn(x: np.ndarray) -> np.ndarray:
    """The hidden function PySR has to rediscover from samples alone."""
    return x * np.sin(x)


def make_dataset() -> tuple[np.ndarray, np.ndarray]:
    """Return X of shape (n, 1) and y of shape (n,) with additive noise."""
    x = RNG.uniform(DOMAIN[0], DOMAIN[1], size=N_SAMPLES)
    y = target_fn(x) + RNG.normal(0.0, NOISE_STD, size=N_SAMPLES)
    return x.reshape(-1, 1), y


def build_model() -> PySRRegressor:
    return PySRRegressor(
        niterations=40,
        binary_operators=["+", "-", "*"],
        unary_operators=["sin", "cos"],
        maxsize=20,
        # Reproducible: serial + fixed seed makes the search deterministic.
        parallelism="serial",
        deterministic=True,
        random_state=0,
        # Keep the sample self-contained — scratch files in a temp dir.
        temp_equation_file=True,
        progress=False,
        verbosity=0,
    )


def main() -> None:
    X, y = make_dataset()

    model = build_model()
    print("Fitting PySR (this takes ~30-60s after Julia precompilation)...")
    model.fit(X, y)

    # The Pareto front: every row is one expression. `score` is the marginal
    # accuracy gain per unit complexity; PySR's default model_selection="best"
    # picks a knee point on this front.
    front = model.equations_
    print("\nPareto front (hall of fame):")
    print(front[["complexity", "loss", "score", "equation"]].to_string(index=False))

    best = model.get_best()
    print(f"\nSelected expression : {model.sympy()}")
    print(f"  complexity={best['complexity']}  loss={best['loss']:.3e}")

    # Dense curves for plotting.
    xs = np.linspace(DOMAIN[0], DOMAIN[1], GRID_POINTS).reshape(-1, 1)
    true_curve = target_fn(xs.ravel())
    pred_curve = model.predict(xs)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(
        xs.ravel(),
        true_curve,
        color="grey",
        ls=":",
        lw=2.0,
        label="True f(x) = x·sin(x)",
    )
    ax.scatter(
        X.ravel(), y, s=18, color="black", alpha=0.55, label="Noisy samples", zorder=3
    )
    ax.plot(
        xs.ravel(),
        pred_curve,
        color="steelblue",
        lw=2.2,
        label=f"PySR: {model.sympy()}",
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("PySR symbolic regression on a 1D synthetic function")
    ax.legend(loc="upper center", fontsize=9, framealpha=0.95)
    ax.grid(alpha=0.2)

    out_path = OUT_DIR / "fit_and_plot.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"\nSaved plot to {out_path}")


if __name__ == "__main__":
    main()
