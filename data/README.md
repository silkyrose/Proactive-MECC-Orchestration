# Data layers and reproduction

Two independent reproduction routes are provided. Use Method 1 for the aggregate MARL results and Method 2 for the separate task-level DAG scheduling study.

## Method 1: direct aggregate MARL reproduction (recommended)

[`data/MAjobinput.csv`](MAjobinput.csv) is the direct reproduction input for the aggregate MARL experiments. It is a byte-for-byte repository copy of the author-supplied `alibaba_clusterdata_v2018/MAjobinput.csv` file.

File properties:

- 13,011 headerless rows;
- SHA-256: `9397934A7FB40344814B1C19937C7A1096E9532D2AF54941B8CCBB6B9F977EFC`;
- columns: legacy workflow identifier, compatibility start index, compatibility end index, and aggregate instance multiplicity.

The aggregate MARL runtime deterministically reads rows 1-10,000 in committed order. The frozen slice [`data/processed/MAjobinput.csv`](processed/MAjobinput.csv) is exactly identical, row for row, to those first 10,000 rows and has SHA-256 `B44CF865AF452C3C0F31F2DF94CEE5D2039B644AD4CA70880B9906E18F6D6667`.

Only column 4 is consumed by the retained aggregate environment. Consumed rows 1-8,000 are training-only and rows 8,001-10,000 are evaluation-only. The training rows define the 99th-percentile cap (8674.11); the simulator applies the cap, multiplies by 0.25, rounds, and enforces a minimum of 1. The evaluation rows use the same training-derived transform.

Run a controlled aggregate experiment directly with the committed file:

~~~bash
python experiments/train.py --scenario simple_reference --algo MADDPG --mode full \
  --scheduler SUP --seed 11
~~~

No download or raw-trace preprocessing is required for Method 1.

## Method 2: regenerate separate raw-to-DAG scheduling inputs

Alibaba publicly distributes `batch_task.csv` in `batch_task.tar.gz`. Follow the official instructions at:
https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2018

Then run:

~~~bash
python scripts/preprocess_alibaba_2018.py \
  --raw /path/to/batch_task.csv \
  --output data/processed/regenerated_scheduling
~~~

This deterministic scheduling-layer command reads the selected raw rows, rejects malformed, missing, nonpositive, `task*`, and `MergeTask*` records, decodes numeric predecessor suffixes, and writes:

- `workflow_tasks.csv`;
- `workflow_summary.csv`;
- `scheduling_MAjobinput.csv`;
- `arrival_100bins.csv`;
- `seeds.txt`;
- `metadata.json`.

It does not overwrite `data/MAjobinput.csv` or `data/processed/MAjobinput.csv`.

## Provisioning series

`data/processed/lambda.csv` is the committed 1,980-row aggregate demand series. Ridge AR(24) produces 288 common forecast values. Periods 1-144 are exposed during training and periods 145-288 are held out. A fixed `RandomState(20260719)` Poisson stream and 2,000 samples score the finite capacity candidates. Poisson draws are not execution jobs.

## Checksums

- complete direct input `data/MAjobinput.csv`: `9397934A7FB40344814B1C19937C7A1096E9532D2AF54941B8CCBB6B9F977EFC`;
- frozen 10,000-row slice `data/processed/MAjobinput.csv`: `B44CF865AF452C3C0F31F2DF94CEE5D2039B644AD4CA70880B9906E18F6D6667`;
- demand series `data/processed/lambda.csv`: `614FACD3E2066DB59F84996A86FE8B7FD783B9BB60D16A30D76FE19767691A66`.