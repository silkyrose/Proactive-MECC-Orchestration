# Proactive-Reactive MECC Orchestration

Reproducibility package for the manuscript **Dynamic multi-workflow offloading and scheduling with resource provisioning under soft deadlines in an uncertain edge-cloud environment**.

## What is included

- deterministic Alibaba Cluster Trace v2018 preprocessing;
- MADDPG, MAPPO, MADQN, and independent DDPG experiment drivers;
- the modified multi-agent MECC environment;
- SUP, GA, and DPSO scheduling implementations;
- processed 10,000-row workflow metadata, 100-bin arrivals, seed list, configurations, result arrays, and final comparison figures;
- original third-party license notices.

The full 2018 trace is not duplicated here. See [`data/README.md`](data/README.md) for the official-download and regeneration workflow.

## Repository layout

```text
config/                       reported simulator and training parameters
data/processed/               deterministic small reproduction inputs
experiments/                  learning and ablation drivers
results/data/                 reported serialized metric arrays
results/figures/              final comparison figures
scheduling/                   SUP, GA, and DPSO schedulers
scripts/                      preprocessing and release verification
third_party/maddpg/           MADDPG package and retained license
third_party/multiagent-.../   modified multi-agent environment and license
```

## Prepare the trace-derived inputs

```bash
python scripts/preprocess_alibaba_2018.py \
  --raw /path/to/alibaba_clusterdata_v2018/batch_task.csv \
  --output data/processed
```

The preprocessor implements the exact mapping reported in the manuscript: it selects the first 10,000 rows, removes incomplete/nonpositive and random-name non-DAG records, decodes numeric predecessor suffixes, groups by `job_name`, sums `instance_num`, and aggregates 100 equal-width arrival bins.

## Environment

The reported experiments used Python 3.8, TensorFlow 1.15, and the versions listed in `requirements.txt`. The legacy TensorFlow stack may require a compatible Python/driver environment.

```bash
pip install -r requirements.txt
pip install -e third_party/maddpg
pip install -e third_party/multiagent-particle-envs
```

## Run

```bash
python experiments/train.py --scenario simple_reference --algo MADDPG --mode full --scheduler SUP
```

Use `--algo MAPPO`, `MADQN`, or `SADDPG` for solver substitution. The ten fixed seeds are in `data/processed/seeds.txt` and `config/default.json`.

Before publishing a revision, run:

```bash
python scripts/verify_release.py
```

## Data and code availability

The raw Alibaba Cluster Trace is available from the [Alibaba Cluster Trace Program](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2018). This repository supplies the preprocessing logic, processed instance metadata, simulator, configurations, seeds, result arrays, and plotting inputs needed to reproduce the reported setup.
