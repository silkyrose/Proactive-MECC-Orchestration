# Proactive-Reactive MECC Orchestration

Reproducibility package for the revised manuscript “Dynamic multi-workflow offloading and scheduling with resource provisioning under soft deadlines in an uncertain edge-cloud environment.”

The contribution reproduced here is a solver-decoupled orchestration framework: Forecast–MC provisioning and the SUP scheduling interface remain fixed while MADDPG or MAPPO can instantiate the common categorical offloading interface. MADDPG is the default implementation, not the framework itself.

## Retained scope

The end-to-end experiment is a theory-inspired lightweight simulator, not a discrete-event M/M/1 or M/M/n queue. It combines:

- a deterministic ridge AR(24) forecast and finite-candidate Monte Carlo provisioning layer;
- six categorical decision actors (five edge controllers and one finite-cloud controller);
- five six-class workflow-destination heads per actor;
- an explicit piecewise load-to-capacity latency surrogate;
- MADDPG and MAPPO internal solver variants under a common simulator;
- an evaluation-only random-offloading diagnostic;
- a separate DAG scheduling study with SUP, Fairness, Min-Min, and Min-Max controls.

The original four configurations are retained: MAPPO+SUP in pure mode, Pred-MADDPG+SUP with the forecast feature visible under pure-mode fixed capacity and no MC, MADDPG+SUP in full mode, and MAPPO+SUP in full mode. These are controlled internal variants; they are not labeled SOTA or upper bounds and are not claimed to reproduce complete published edge-orchestration systems.

## Authoritative inputs

The exact end-to-end MARL inputs are committed under data/processed:

- MAjobinput.csv: 10,000 aggregate workflow records, SHA-256 B44CF865AF452C3C0F31F2DF94CEE5D2039B644AD4CA70880B9906E18F6D6667;
- lambda.csv: released demand series for ridge forecasting, SHA-256 614FACD3E2066DB59F84996A86FE8B7FD783B9BB60D16A30D76FE19767691A66;
- seeds.txt: 11, 23, 37, 41, 53, 67, 79, 83, 97, 109.

The first 8,000 aggregate rows are training-only and rows 8,000–9,999 are evaluation-only. The raw-to-DAG preprocessor regenerates the separate scheduling metadata; it deliberately does not overwrite the authoritative legacy aggregate export. See data/README.md.

## Environment

Retained runs use 64-bit Windows, Anaconda environment mm, Python 3.8.20, TensorFlow 2.10.0 in v1 compatibility mode, NumPy 1.22.4, pandas 2.0.3, and SciPy 1.7.3. TensorFlow reports no usable GPU for the retained runs.

~~~bash
pip install -r requirements.txt
pip install -e third_party/maddpg
pip install -e third_party/multiagent-particle-envs
~~~

## One controlled run

~~~bash
python experiments/train.py --scenario simple_reference --algo MADDPG --mode full \
  --scheduler SUP --num-episodes 8000 --max-episode-len 25 --batch-size 1024 \
  --num-units 64 --gamma 0.95 --lr 0.0001 --seed 11 \
  --reward-scale 10 --edge-capacity-ceiling 1500 --cloud-capacity 6000 \
  --plots-dir results/reviewer_r3_equal_budget_10seed/maddpg_full_seed_11 --exp-name reviewer_r3_equal_budget_10w
~~~

The original core modes are pure (fixed capacity), forecast (deterministic forecast capacity), and full (Forecast+MC). PRED_MADDPG in pure mode exposes the forecast feature while retaining fixed capacity and no MC. The response-only Full+SUP (fallback off; additional control) arm is invoked as --mode full --disable-reactive-fallback; it remains the full mode with one correction flag switched off, not a new mode or scheduler. The retained aggregate-MARL configurations explicitly pass --scheduler SUP as an interface label; the aggregate surrogate does not execute task-level DAG ordering. Actual SUP, Fairness, Min-Min, and Min-Max scheduling is therefore evaluated by scheduling/benchmark_deadlines.py on the same reconstructed DAG set. The archived Random-scheduling training curve remains a historical configuration diagnostic rather than a causal scheduler comparison. For the controlled solver substitution, use --algo MAPPO with --mode full --scheduler SUP. RANDOMOFFLOAD is retained only as an evaluation diagnostic and is not presented as a strong or published-system baseline.

Every retained run writes a manifest, frozen held-out arrays, evaluation summary, wall-clock duration, and COMPLETED.json marker. Main uncertainty intervals use one held-out mean per seed. The compact 70-run evidence bundle is under `results/reviewer_r3_equal_budget_10seed/`; its aggregate JSON/CSV and the two response-only statistical panels are under `results/aggregate/`. Checkpoints are omitted from this compact bundle.

The active end-to-end driver is experiments/train.py; experiments/plot_new.py regenerates the retained four historical trajectory views. Older auxiliary scripts are preserved for provenance. In particular, experiments/SADDPG_train.py is a legacy Prophet-based prototype and is not invoked by the retained ridge-forecast protocol, release commands, or formal reruns.

## Regenerate retained figure views

~~~bash
python scripts/generate_forecast_figures.py
python scheduling/benchmark_deadlines.py
python scripts/aggregate_r3_results.py
python scripts/plot_reply_10seed.py --input results/aggregate/aggregate_results.json --output-dir results/aggregate
~~~

The first command regenerates the demand, ridge-AR(24), and provisioning views. The scheduling command provides a deterministic DAG sensitivity diagnostic. The aggregate command consumes the 70 completed run summaries (seven configurations by ten seeds) and writes JSON/CSV statistics; the plotting command creates the two response-only five-metric panels. It does not overwrite the manuscript's four retained training-trajectory figures.
## Verify

~~~bash
python scripts/verify_release.py
~~~

The full Alibaba Cluster Trace is not duplicated. Official access and schema are provided by the Alibaba Cluster Trace Program:
https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2018