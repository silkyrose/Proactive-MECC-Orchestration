# Frozen experiment protocol v4

Status: frozen for formal reruns after the structural and learner smoke checks
described below. Each formal-run manifest records the repository commit.

## Purpose

This protocol separates three questions:

1. Does forecast/Monte-Carlo provisioning improve its own capacity objective?
2. Under an equal mean edge-capacity budget, how do provisioning and reactive
   cloud fallback affect execution?
3. Can MADDPG and MAPPO instantiate the same categorical interface without
   claiming a universal solver winner?

## Time alignment

- `lambda.csv` supplies the released raw macro demand.
- A causal six-sample rolling mean defines the provisioning timescale.
- Ridge AR(24) is fitted strictly before the final 288 target periods.
- The target periods are split 144/144 for training input and held-out
  evaluation.
- Forecast at period `t` may use observed macro demand only through `t-1`.
- The actual target-period macro demand scales each origin agent's five
  trace-derived workflow multiplicities while preserving their relative mix.
- Aggregate workflow rows remain split 0--7,999 for training and 8,000--9,999
  for held-out execution.

## Equal-budget intervention

The downstream matrix is:

| Provisioning mode | Fallback enabled | Fallback disabled |
|---|---:|---:|
| pure / fixed capacity | yes | yes |
| forecast / deterministic capacity | yes | yes |
| full / Forecast+MC capacity | yes | yes |

Fixed, deterministic-forecast, and Forecast+MC schedules share the same
144-period mean edge-capacity budget and hard ceiling. The raw MC newsvendor
capacity is retained separately for provisioning-layer analysis.

## Learning and numerical preconditioning

- Ten seeds: 11, 23, 37, 41, 53, 67, 79, 83, 97, 109.
- 8,000 episodes, 25 steps per episode, 200,000 interactions.
- Hidden width 64; common raw team reward and physical metrics.
- The learner reward divisor is numerical preconditioning, not a change to
  the environment objective or reported reward.
- The frozen default divisor is 10 for MADDPG and MAPPO because current raw
  rewards are already normalized; MAPPO additionally standardizes advantages,
  uses Huber value loss, and clips global gradient norm at 0.5.
- A different solver-specific divisor is permitted only if a training-only
  finite-loss smoke check fails. Any such change must be predeclared, applied
  to every arm using that solver, and recorded in the manifest.

## Statistical units and outcomes

Each seed contributes one mean over 144 frozen-policy held-out periods.
Reported uncertainty uses the ten seed-level means.

Primary execution outcomes:

- latency;
- `D1`;
- deadline-miss ratio;
- tardiness;
- raw environment reward.

Mechanism outcomes:

- feasibility-correction / fallback ratio;
- executed cloud-assignment ratio;
- cloud-workload ratio;
- post-correction overload frequency;
- mean edge capacity and capacity cost.

Paired seed-level differences are primary for controlled interventions.
Training curves and held-out statistics must be produced by the same runs.

## Scheduler boundary

The aggregate MARL matrix fixes the scheduler interface at SUP. SUP, Fairness,
Min-Min, and Min-Max remain a separate reconstructed-DAG experiment. A
`scheduler=Random` label is not treated as a causal aggregate-MARL scheduler
intervention.

## Pre-run validation

The seed-11 structural matrix passed all fail-fast checks: the six arms shared
the same period demand; executed origin workload equaled that demand; both
capacity schedules matched the fixed mean over each 144-period segment;
fallback-disabled arms made zero corrections; and fallback-enabled arms
activated correction and removed post-correction edge overload in the smoke
sample. The 100-episode learner smoke test produced 84 finite MADDPG loss
updates and 6 finite MAPPO loss updates with the common reward divisor of 10.
Consequently, no MAPPO-specific reward divisor is introduced.
