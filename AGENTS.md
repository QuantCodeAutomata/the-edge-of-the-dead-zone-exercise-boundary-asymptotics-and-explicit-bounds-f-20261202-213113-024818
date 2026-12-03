# Repository guide for coding agents and contributors

This repository replicates Peter Lee, "The Edge of the Dead Zone:
Exercise-Boundary Asymptotics and Explicit Bounds for American Puts with Cash
Dividends" (working paper, 1 December 2026): the American put in the Bachelier
model with cash dividends, its closed-form perpetual case, the
early-exercise-premium/Volterra integral equation for the exact boundary and
price, the square-root logarithmic asymptotics at the edge of a dead zone, the
explicit line-rule price bounds (one dividend and several dividends linked
through dead zones), and the local-volatility test of the edge-singularity
universality.

## Layout

- `src/` — flat modules: model primitives (`bachelier.py`), the perpetual
  closed form (`perpetual.py`), the integral-equation solver
  (`integral_equation.py`), edge asymptotics (`edge_asymptotics.py`), the
  straight-line bound construction (`price_bounds.py`), the local-volatility
  PDE solver (`local_vol_pde.py`), and `config.py` holding every experiment
  parameter as a module-level variable with a comment on its meaning, unit and
  paper source.
- `exp/` — one script per experiment (`exp1.py` … `exp6.py`), run as
  `python -m exp.<name>` from the repository root; each script only calls the
  `src/` functions as written.
- `tests/` — pytest tests for `src/` and `exp/`, run as `python -m pytest`.
- `results/` — aggregate metrics (`.json`) and static plots (`.png`) written
  by the last run of each experiment, plus `RESULTS.md` comparing them with
  the paper.
- `data/` — contains only an empty `__init__.py`: every experiment uses model
  parameters stated in the paper (strike, volatility, rate, dividend dates and
  amounts), so no market data loader or synthetic-data generator is needed.

## Conventions

- All experiment parameters live in `src/config.py` as module-level
  UPPER_CASE variables, grouped by experiment, each with a comment on its
  meaning, unit and the paper section/equation it comes from (or "not
  specified in the paper"). No classes or parameter dicts.
- `exp/*.py` scripts call the `src/` functions with the argument names and
  return a dict of results they already expose; they do not invent extra
  keyword arguments.
- Numerical primitives (the normal loss function, the first-passage/Gaussian
  building blocks, the Volterra fixed-point solver, the line-rule value and
  certified-continuation routines, the local-volatility PDE solver) live once
  in `src/` and are shared by every experiment script that needs them.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

No API keys are needed: the repository uses no external data source.

## Tests

```bash
python -m pytest
python -m pytest -m "not market_data"   # equivalent here: no test is marked market_data
```

Tests marked `slow` run a full numerical solve (boundary convergence, the
independent Crank–Nicolson/PDE cross-checks); the rest complete in a few
seconds.

## Experiments

```bash
python -m exp.exp1   # perpetual American put (Section 4, Theorem 5)
python -m exp.exp2   # reference price via the Volterra integral equation (Section 5, Theorem 7)
python -m exp.exp3   # exercise-boundary asymptotics at the edge of a dead zone (Section 9)
python -m exp.exp4   # explicit price bounds, one dividend (Section 7, Theorems 9/11/12)
python -m exp.exp5   # explicit price bounds, quarterly dividends (Section 8, Theorem 13)
python -m exp.exp6   # local-volatility test of the edge-singularity universality (Section 10, Conjecture 20)
```

Each script can also be run with a `--full` flag where the executed
configuration in `results/RESULTS.md` was reduced from the paper's full grid
(see that file for which experiments this applies to and why).

Rerunning an experiment command overwrites its files in `results/`. The
numbers and verdicts in `results/RESULTS.md` are not regenerated
automatically: after a rerun, check them against the newly written files and
update the Markdown table by hand.

`reproduce.sh` at the repository root runs the test suite followed by every
experiment script, in the same form as above.
