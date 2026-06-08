"""PySR sample 2: an *outer-loop* feedback mechanism around the search.

Background
----------
PySR's search is a closed loop: a multi-population genetic algorithm proposes
expression trees, and an inner BFGS step optimises the numeric constants of
each candidate against a *cached* data-fit loss. You cannot cheaply inject a
per-candidate external signal (e.g. "render this expression as a shader and
measure speedup") into that inner loop — the loss runs in Julia, is evaluated
on millions of candidates, and is cached so it cannot change mid-search
(see PySR discussion #303). See README.md for the full argument.

What you *can* do — and what this sample demonstrates — is an outer loop that
mirrors the MLP HPO loop in the pipeline:

  1. fit() once. PySR returns a whole Pareto FRONT of expressions trading
     data-fit accuracy against complexity (not a single model).
  2. Externally evaluate each front expression. In the real pipeline this is
     `run_evaluation()` rendering the shader -> (speedup, error). Here we have
     no GPU, so we stand in a deterministic GPU-cost PROXY: a per-operator cost
     model turns each expression into an estimated render cost -> speedup.
  3. Feed the result back into the NEXT round: warm_start=True continues the
     evolution from the saved Julia state, and we recalibrate
     `complexity_of_operators` from the measured per-op costs plus raise
     `parsimony`, steering the search toward expressions that are not just
     accurate but cheap to render.

We then plot the accuracy-vs-speedup scatter for round 1 vs round 2 and show
the front shifting toward the cheap/fast region.

Run:  uv run python samples/pysr/feedback_loop.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy
from pysr import PySRRegressor


OUT_DIR = Path(__file__).parent / "out"
OUT_DIR.mkdir(exist_ok=True)

N_SAMPLES = 200
NOISE_STD = 0.05
DOMAIN = (-3.0, 3.0)
RNG = np.random.default_rng(0)

# ---------------------------------------------------------------------------
# GPU-cost proxy. Stands in for `run_evaluation()` rendering the shader.
# These weights are a stylised "cost per operation": transcendentals are far
# more expensive on a GPU than add/mul. In the real pipeline these numbers
# would be *measured* from per-op micro-benchmarks or from the render timings
# of evaluated candidates.
# ---------------------------------------------------------------------------
OP_COST = {
    "add": 1.0,
    "mul": 1.0,
    "sub": 1.0,
    "div": 6.0,
    "pow": 8.0,
    "sin": 12.0,
    "cos": 12.0,
    "exp": 10.0,
    "log": 10.0,
    "const": 0.5,
    "var": 0.5,
}


def target_fn(x: np.ndarray) -> np.ndarray:
    """Hidden function. Recoverable with sin, but a cheap polynomial-ish
    approximation also fits well over this domain — so accuracy and render
    cost genuinely trade off, which is what makes the feedback loop interesting."""
    return np.sin(x) + 0.3 * x * x


def make_dataset() -> tuple[np.ndarray, np.ndarray]:
    x = RNG.uniform(DOMAIN[0], DOMAIN[1], size=N_SAMPLES)
    y = target_fn(x) + RNG.normal(0.0, NOISE_STD, size=N_SAMPLES)
    return x.reshape(-1, 1), y


def expr_render_cost(expr: sympy.Expr) -> float:
    """Sum per-operator costs over the sympy expression tree.

    This is the proxy for "how expensive is the shader that evaluates this
    expression". A real evaluation renders the shader and times it instead.
    """
    cost = 0.0
    for node in sympy.preorder_traversal(expr):
        if isinstance(node, sympy.Symbol):
            cost += OP_COST["var"]
        elif node.is_Number:
            cost += OP_COST["const"]
        elif isinstance(node, sympy.Add):
            cost += OP_COST["add"] * (len(node.args) - 1)
        elif isinstance(node, sympy.Mul):
            cost += OP_COST["mul"] * (len(node.args) - 1)
        elif isinstance(node, sympy.Pow):
            cost += OP_COST["pow"]
        elif isinstance(node, sympy.sin):
            cost += OP_COST["sin"]
        elif isinstance(node, sympy.cos):
            cost += OP_COST["cos"]
        elif isinstance(node, (sympy.exp, sympy.log)):
            cost += OP_COST["exp"]
    return max(cost, 1e-6)


# Cost of rendering the *original* function defines the speedup baseline.
_X_SYM = sympy.Symbol("x0")
REFERENCE_COST = expr_render_cost(sympy.sin(_X_SYM) + sympy.Float(0.3) * _X_SYM**2)


@dataclass
class Evaluated:
    complexity: int
    loss: float  # data-fit error (MSE), the "error" metric
    speedup: float  # reference_cost / candidate_cost, the "speedup" metric
    equation: str
    expr: sympy.Expr


def evaluate_front(model: PySRRegressor) -> list[Evaluated]:
    """Render-evaluate every expression on the Pareto front (proxy)."""
    out: list[Evaluated] = []
    front = model.equations_
    for i, row in front.iterrows():
        expr = model.sympy(index=i)
        cost = expr_render_cost(expr)
        out.append(
            Evaluated(
                complexity=int(row["complexity"]),
                loss=float(row["loss"]),
                speedup=REFERENCE_COST / cost,
                equation=str(row["equation"]),
                expr=expr,
            )
        )
    return out


def pareto_mask(evals: list[Evaluated]) -> list[bool]:
    """Pareto-optimal in (low error, high speedup)."""
    mask = []
    for a in evals:
        dominated = any(
            (b.loss <= a.loss and b.speedup >= a.speedup)
            and (b.loss < a.loss or b.speedup > a.speedup)
            for b in evals
        )
        mask.append(not dominated)
    return mask


def base_model() -> PySRRegressor:
    return PySRRegressor(
        niterations=30,
        binary_operators=["+", "-", "*"],
        unary_operators=["sin", "cos"],
        maxsize=22,
        parallelism="serial",
        deterministic=True,
        random_state=0,
        temp_equation_file=True,
        progress=False,
        verbosity=0,
    )


def print_front(label: str, evals: list[Evaluated]) -> None:
    print(f"\n{label}")
    print(f"  {'cplx':>4}  {'error(MSE)':>11}  {'speedup':>8}  equation")
    for e in sorted(evals, key=lambda e: e.complexity):
        print(f"  {e.complexity:>4}  {e.loss:>11.3e}  {e.speedup:>7.2f}x  {e.equation}")


def main() -> None:
    X, y = make_dataset()

    # ----- Round 1: baseline search -------------------------------------
    print("Round 1: baseline PySR fit...")
    model = base_model()
    model.fit(X, y)
    round1 = evaluate_front(model)
    print_front("Round 1 front (externally evaluated):", round1)

    # ----- Feedback: recalibrate from the measured per-op costs ----------
    # The external eval told us transcendentals are what make candidates slow.
    # Encode that knowledge as PySR complexity weights so the next round's
    # built-in accuracy-vs-complexity search approximates accuracy-vs-speedup,
    # and raise parsimony to push harder toward cheap expressions.
    complexity_of_operators = {
        "sin": 4,
        "cos": 4,
        "+": 1,
        "-": 1,
        "*": 1,
    }
    print(
        "\nFeedback -> round 2: warm_start, "
        f"complexity_of_operators={complexity_of_operators}, parsimony 0.0 -> 0.02"
    )

    # ----- Round 2: continue evolution under the new cost model ----------
    model.warm_start = True
    model.set_params(
        complexity_of_operators=complexity_of_operators,
        parsimony=0.02,
        niterations=30,
    )
    model.fit(X, y)
    round2 = evaluate_front(model)
    print_front("Round 2 front (externally evaluated):", round2)

    # ----- Summary metric: best error achievable at >= 1x speedup --------
    def best_error_at_speedup(evals: list[Evaluated], min_speedup: float) -> float:
        feasible = [e.loss for e in evals if e.speedup >= min_speedup]
        return min(feasible) if feasible else float("nan")

    print("\nBest error at >=1.0x speedup:")
    print(f"  round 1: {best_error_at_speedup(round1, 1.0):.3e}")
    print(f"  round 2: {best_error_at_speedup(round2, 1.0):.3e}")

    # ----- Plot ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 6))
    for evals, color, lbl in (
        (round1, "tab:red", "Round 1 (baseline)"),
        (round2, "tab:blue", "Round 2 (after feedback)"),
    ):
        mask = pareto_mask(evals)
        sp = np.array([e.speedup for e in evals])
        er = np.array([max(e.loss, 1e-12) for e in evals])
        ax.scatter(sp, er, s=30, color=color, alpha=0.4, label=f"{lbl} — all")
        ax.scatter(
            sp[mask],
            er[mask],
            s=90,
            facecolors="none",
            edgecolors=color,
            linewidths=2.0,
            label=f"{lbl} — Pareto",
        )

    ax.axvline(1.0, color="grey", ls=":", lw=1.0, label="reference speedup (1x)")
    ax.set_yscale("log")
    ax.set_xlabel("speedup  (reference_cost / candidate_cost)  —  higher is better")
    ax.set_ylabel("error (MSE, log scale)  —  lower is better")
    ax.set_title("PySR Pareto front before/after outer-loop feedback")
    ax.legend(fontsize=8, framealpha=0.95)
    ax.grid(alpha=0.2)

    out_path = OUT_DIR / "feedback_loop.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"\nSaved plot to {out_path}")


if __name__ == "__main__":
    main()
