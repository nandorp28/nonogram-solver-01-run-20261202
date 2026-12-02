[![nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/nandorp28/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/nandorp28/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

# Nonogram solver

A deterministic nonogram solver in a single `main.ts` (Node 22, no dependencies). It answers all 10 instances of a set in one run, well inside the 60-second wall.

## How it works

- **Exact line solving.** Each row and column is solved exactly by forward/backward dynamic programming over its block placements: a cell is forced only when every placement consistent with the known cells agrees on it. Propagation runs to a fixed point over dirty lines only.
- **Loopy belief propagation.** The puzzle is a factor graph (cells are binary variables, rows/columns are factors). Weighted placement DP computes each factor's messages; damped, cavity-corrected BP sweeps give per-cell marginals. On the random planted puzzles these marginals are highly accurate (the most confident cells are essentially always right).
- **Deterministic backtracking portfolio.** When propagation stalls, the solver branches on a cell chosen by one of three deterministic orderings — first unknown cell of the most constrained line, most extreme BP cell inside that line, or globally most extreme BP cell — always trying the BP majority value first. The three orderings solve different hard instances, so they are tried in turn, each with a fixed node budget.
- **Deterministic budgets only.** No clock, no randomness, no environment reads: every work budget is a function of puzzle size, so two runs write byte-identical outputs. Any puzzle that exhausts its budget still gets a format-valid grid (unknowns as empty), so every instance is always answered.

## Run

```sh
node main.ts
```

Reads `MAKEFUN_INPUT_DIR` (default `/input`) and writes `MAKEFUN_OUTPUT_DIR` (default `/output`), one `solution.txt` per instance (`#` filled, `.` empty, one line per row).

## Local results (practice set)

9/10 instances solved on the kit practice set; fresh generator-drawn sets score 9–10/10. The house baseline (line-guess) solves 2/10 on the same practice set.
