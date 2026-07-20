# Across-seed held-out statistics

`aggregate_results.json` and `aggregate_results.csv` report the across-seed mean, sample standard deviation, and two-sided 95% Student-t confidence interval. The statistical unit is one frozen-policy mean per independently trained seed (`n=10`); each seed mean is computed from 144 held-out periods.

`reply_original_four_10seed.*` covers the four-method framework comparison. `reply_mechanism_10seed.*` is a separate five-arm mechanism intervention; broken axes isolate the reactive-fallback-disabled outlier without omitting values or intervals. These figures complement the manuscript training trajectories and do not replace them.

Per-seed raw arrays, summaries, portable manifests, and completion markers are under `../reviewer_r3_equal_budget_10seed/`.