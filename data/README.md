# Data reproduction

The repository already contains the small processed inputs used by the paper under `data/processed/`. The complete raw trace is not duplicated because Alibaba maintains the large original distribution.

Only `batch_task.csv` is required. Download Alibaba's official `batch_task.tar.gz` (approximately 125 MiB compressed) using the release script documented at <https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2018>:

```bash
git clone --depth 1 https://github.com/alibaba/clusterdata.git
cd clusterdata/cluster-trace-v2018
bash fetchData.sh
tar -xzf data/batch_task.tar.gz
```

Alibaba publishes SHA-256 `7c4b32361bd1ec2083647a8f52a6854a03bc125ca5c202652316c499fbf978c6` for `batch_task.tar.gz`. Then run:

```bash
python scripts/preprocess_alibaba_2018.py --raw /path/to/batch_task.csv --output data/processed
```

The command deterministically reads rows 1--10,000 in released file order, applies the filters described in the manuscript, decodes numeric DAG dependencies, groups tasks by `job_name`, and writes:

- `workflow_tasks.csv`
- `workflow_summary.csv`
- `MAjobinput.csv`
- `arrival_100bins.csv`
- `seeds.txt`
- `metadata.json`

`metadata.json` records the raw-file SHA-256 digest and all output counts.
