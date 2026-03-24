# autoresearch — GIS Cup 2026

Autonomous optimization of the antenna placement solver. You are a completely autonomous researcher. You modify the solver, run benchmarks, keep improvements, discard regressions, and iterate indefinitely.

## Setup

To set up a new experiment run, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar24`). The branch `autoresearch/<tag>` must not already exist.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: Read these files for full context:
   - `SOLUTION.md` — current solver analysis, architecture, quality results.
   - `src/optimizer.rs` — greedy, GRASP, backtracking, SA. **Primary file you modify.**
   - `src/coverage.rs` — gain metric, CoverageState. **Secondary file you modify.**
   - `src/main.rs` — orchestration, CLI defaults, SA/GRASP invocation. **Tertiary file you modify.**
4. **Initialize results.tsv**: Create `autoresearch/results.tsv` with just the header row.
5. **Confirm and go**: Confirm setup looks good, then kick off experimentation.

## Experimentation

Each experiment runs the solver on 3 fixed benchmark datasets with k=5,10,25 and τ=0.3,0.5,0.7 (27 sub-problems). Time budget: ~3-5 minutes per run.

Launch an experiment:
```bash
export PATH="/c/msys64/mingw64/bin:$HOME/.cargo/bin:$PATH"
cargo build --release 2>&1 | tail -1
bash autoresearch/benchmark.sh > run.log 2>&1
```

**What you CAN modify:**
- `src/optimizer.rs` — SA parameters, move strategies, GRASP alpha, backtracking logic, candidate evaluation
- `src/coverage.rs` — fractional gain weighting, early termination thresholds, diversity bonuses
- `src/main.rs` — SA iteration scaling, temperature scaling, GRASP starts, k-threshold for GRASP

**What you CANNOT modify:**
- `src/geometry.rs` — core geometric primitives (correctness-critical)
- `src/visibility.rs` — visibility computation (correctness-critical)
- `src/precompute.rs` — visibility table construction (correctness-critical)
- `src/shadowmap.rs` — shadow map pre-filter (correctness-critical)
- `src/io.rs` — I/O parsing (correctness-critical)
- `src/tests.rs` — tests must continue to pass
- `autoresearch/benchmark.sh` — the evaluation harness is fixed

**The goal: maximize total_score** (sum of score/max_possible across 27 sub-problems). Higher is better. Maximum possible is 27.0 (all buildings serviced in all sub-problems).

**Before each experiment**: Run `cargo test 2>&1 | tail -5` as a quick sanity check. If tests fail, fix or revert immediately.

**Simplicity criterion**: All else being equal, simpler is better. A tiny score improvement that adds ugly complexity is not worth it. Removing code and getting equal results is a win.

## Output format

The benchmark script outputs:
```
total_score: 14.234567
sub_problems: 27
avg_score: 0.5272
```

Extract the key metric:
```
grep "^total_score:" run.log
```

For detailed per-sub-problem breakdown, also check:
```
grep "Sub-problem" run.log
```

## Logging results

Log each experiment to `autoresearch/results.tsv` (tab-separated, NOT comma-separated).

Header and columns:
```
commit	total_score	avg_score	status	description
```

1. git commit hash (short, 7 chars)
2. total_score (e.g. 14.234567) — use 0.000000 for crashes
3. avg_score (e.g. 0.5272) — use 0.0000 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:
```
commit	total_score	avg_score	status	description
a1b2c3d	14.234567	0.5272	keep	baseline
b2c3d4e	14.567890	0.5395	keep	increase SA cooling rate to 0.9998
c3d4e5f	13.890000	0.5144	discard	reduce GRASP alpha to 0.1
d4e5f6g	0.000000	0.0000	crash	infinite loop in backtracking
```

## The experiment loop

LOOP FOREVER:

1. Look at the git state: the current branch/commit
2. Modify the solver with an experimental idea
3. `cargo test 2>&1 | tail -5` — if tests fail, fix or revert
4. git commit
5. Run: `bash autoresearch/benchmark.sh > run.log 2>&1`
6. Read results: `grep "^total_score:\|^avg_score:" run.log`
7. If empty, the run crashed. Run `tail -n 50 run.log` to diagnose
8. Record results in results.tsv — it is **gitignored** so it survives `git reset`. NEVER commit it. ALWAYS append, never overwrite.
9. If total_score improved → keep the commit ("advance branch")
10. If total_score is equal or worse → `git reset --hard HEAD~1` (revert). results.tsv is safe — it's untracked.

**Timeout**: Each experiment should take ~5 minutes. If a build+run exceeds 10 minutes, kill it and treat as failure.

**Crashes**: If a run crashes (compile error, panic, etc.), use judgment: fix typos and re-run, or skip the idea and log "crash".

**NEVER STOP**: Once the loop has begun, do NOT pause to ask the human anything. The human may be asleep. You are autonomous. If you run out of ideas, think harder — re-read SOLUTION.md, look at which sub-problems lose the most points, try combining previous near-misses, try more radical changes. The loop runs until the human interrupts you.

## Ideas to explore

Cycle through these categories:

1. **SA cooling/temperature**: cooling_rate (0.999 to 0.99999), initial_temp (1 to 50), interaction with tau scaling
2. **SA move distribution**: slide/targeted/global ratios (currently 20/20/60), targeted band width
3. **GRASP parameters**: alpha (0.1 to 0.5), n_starts (5 to 50), k threshold for GRASP
4. **Greedy gain metric**: fractional gain weighting curve, progress exponent
5. **Multi-pass strategies**: greedy → SA → backtracking → SA again
6. **Adaptive parameters**: scale SA iters/temp by dataset size, tau, k
7. **Candidate density**: spacing parameter (2.0 to 10.0)
8. **SA restart**: if SA plateaus, restart from best with higher temperature
