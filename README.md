# Nonogram Solver

![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)
![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/zzz-zzz0910/nonogram-solver-01/rank.svg)
![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/zzz-zzz0910/nonogram-solver-01/reward.svg)

Built for make.fun's [Build the best nonogram solver, 2 December 2026](https://make.fun/bounty/nonogram-solver-01-run-20261202) bounty ($150 in USDC).

A single `main.ts` (Node 22, no dependencies) that answers all 10 puzzles of a set in one run: exact line solving by forward/backward DP over block placements, propagated to a fixed point; probing (try each unknown cell both ways) plus backtracking search for small/medium puzzles; damped belief propagation (weighted line-DP marginals) guiding a placement-branching search for the large 60–70 puzzles. Deterministic: every budget is counted in work, never in wall-clock time.

Practice score: **600,000 / 1,000,000** (solves i001–i006; the 60–70 puzzles resist every exact search tried). House baseline line-guess 1.0.0 scores 200,000 on the same practice set. Runs in ~14 s of the 60 s wall budget, two executions byte-identical.

See [IMPROVEMENT.md](IMPROVEMENT.md) for scores, runtime, determinism, and method.
