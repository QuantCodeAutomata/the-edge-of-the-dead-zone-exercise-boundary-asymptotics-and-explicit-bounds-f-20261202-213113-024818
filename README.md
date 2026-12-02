# The Edge of the Dead Zone: Exercise-Boundary Asymptotics and Explicit Bounds for American Puts with Cash Dividends

Replication of: Peter Lee, "The Edge of the Dead Zone: Exercise-Boundary
Asymptotics and Explicit Bounds for American Puts with Cash Dividends"
(working paper, 1 December 2026).

The paper studies the American put in the Bachelier model (constant positive
interest rate, known cash dividends paid in full, normal stock dynamics). It
derives (i) the closed-form perpetual American put and its exercise boundary,
(ii) an early-exercise-premium / Volterra integral equation for the exact
exercise boundary and price with cash dividends, (iii) the square-root
logarithmic asymptotics of the boundary at the edge of a "dead zone" (the
interval before a dividend in which the put is never exercised), (iv) explicit
lower and upper price bounds from straight-line exercise rules in variance
time, for one dividend and for several dividends linked through dead zones,
and (v) numerical evidence that the edge singularity's coefficient is set by
the local volatility deep in the money.

All experiments use only model parameters stated in the paper (strike,
volatility, rate, dividend dates and amounts); no market data is used anywhere
in this repository.

## Layout

```
src/            model primitives, boundary solvers, bound constructions (flat modules)
exp/            one script per experiment, run as python -m exp.<name>
tests/          pytest unit/property tests for src/ and exp/
results/        aggregate metrics (.json) and static plots (.png) from the last run
data/           empty __init__.py only (no market or synthetic data is needed)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Tests

```bash
python -m pytest
```

Tests marked `slow` run a full numerical solve (boundary convergence, the
independent PDE cross-check); the rest run in a few seconds. There is no
`market_data` marker test: every experiment is a pure model computation.

## Running the experiments

```bash
python -m exp.exp1   # perpetual American put (Section 4, Theorem 5)
python -m exp.exp2   # reference price via the Volterra integral equation (Section 5, Theorem 7)
python -m exp.exp3   # exercise-boundary asymptotics at the edge of a dead zone (Section 9)
python -m exp.exp4   # explicit price bounds, one dividend (Section 7, Theorems 9/11/12)
python -m exp.exp5   # explicit price bounds, quarterly dividends (Section 8, Theorem 13)
python -m exp.exp6   # local-volatility test of the edge-singularity universality (Section 10, Conjecture 20)
```

Each script writes its aggregate metrics and plots directly to `results/`,
overwriting the previous run's files. See `results/RESULTS.md` for the
comparison against the paper's reported values, including every deviation
from the paper's exact configuration and the reduced settings used where the
paper's own node/grid counts were not run to completion.

Or run everything (tests then all experiments):

```bash
./reproduce.sh
```

## Conventions

All experiment parameters live in `src/config.py` as module-level
`UPPER_CASE` variables, grouped by experiment, each with a one-line comment
giving its meaning, unit and source (a paper section, or "not specified in
the paper"). Where a run reduces a paper node/grid count to fit the
replication's time budget, both the paper value and the executed value are
kept as adjacent variables (`..._PAPER` / `..._RUN`).
