# Data reproduction

The full Alibaba Cluster Trace v2018 is intentionally not committed because the local copy is about 9.4 GiB and contains files far above GitHub's ordinary per-file limit.

1. Download `batch_task.csv` from the official Alibaba Cluster Trace Program.
2. Run:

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
