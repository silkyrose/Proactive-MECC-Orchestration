# Ten-seed equal-budget reviewer rerun

This directory contains the compact evidence bundle for 70 completed runs: seven configurations by ten independent seeds (`11, 23, 37, 41, 53, 67, 79, 83, 97, 109`). Every run used 8,000 episodes, 25 steps per episode, 200,000 environment steps, batch size 1,024, network width 64, the same trace split and resource ceilings, and 144 frozen-policy held-out periods.

Core modes are only `pure`, `forecast`, and `full`. `maddpg_full_no_fallback_*` is not another mode; it is the full configuration with the external reactive cloud-fallback correction disabled. SUP is the common scheduler interface label.

Each run directory contains:

- `manifest.json`: portable run configuration and environment metadata;
- `evaluation_raw.npz`: five 144-period held-out arrays;
- `evaluation_summary.json`: within-run period summaries;
- `COMPLETED.json`: completion marker;
- `run.log`: training trace with workstation paths removed.

Checkpoint files are intentionally omitted from this compact evidence bundle. Across-seed statistics must treat one frozen-policy mean per seed as the statistical unit; do not treat the 144 periods as independent learning replicates. The aggregate JSON/CSV and response-only figures are in `../aggregate/`.