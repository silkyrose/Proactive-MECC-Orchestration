import argparse
import json
import math
import pickle
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

try:
    from scipy import stats as scipy_stats
except ImportError:
    scipy_stats = None


PLOT_VERSION = 'reviewer-complete-figures-v40.1'
EXPECTED_PROTOCOL = 'reviewer-complete-eft-v40'
CORE_SEEDS = [11, 23, 37, 41, 53]
SECONDARY_SEEDS = [11, 23, 37]

CASE_LABELS = {
    'sota_proposed_maddpg_full_sup':
        'Proposed MADDPG + Forecast-MC',
    'sota_mappo_pure_sup':
        'MAPPO, fixed capacity',
    'sota_pred_maddpg_pure_sup':
        'Prediction-augmented MADDPG',
    'sota_mappo_full_sup':
        'MAPPO + Forecast-MC',
    'ablation_maddpg_pure_sup':
        'MADDPG, fixed capacity',
    'ablation_maddpg_forecast_sup':
        'MADDPG, deterministic forecast only',
    'ablation_maddpg_full_sup_no_borrowing':
        'MADDPG, Forecast-MC without borrowing',
    'ablation_random_full_sup':
        'Random offloading + Forecast-MC',
    'engine_saddpg_full_sup':
        'SADDPG + Forecast-MC',
    'engine_madqn_full_sup':
        'MADQN + Forecast-MC',
    'control_maddpg_full_sup_no_fallback':
        'MADDPG + Forecast-MC, no fallback',
}

CORE_CASES = [
    'sota_proposed_maddpg_full_sup',
    'sota_mappo_pure_sup',
    'sota_pred_maddpg_pure_sup',
    'sota_mappo_full_sup',
    'ablation_maddpg_pure_sup',
    'ablation_maddpg_forecast_sup',
    'ablation_maddpg_full_sup_no_borrowing',
    'ablation_random_full_sup',
    'engine_saddpg_full_sup',
    'engine_madqn_full_sup',
]

GROUPS = {
    'baseline': {
        'filename':
            'Fig14_Learning_Baseline_Comparison',
        'description':
            'Learning-based baseline comparison',
        'curves': [
            (
                'sota_mappo_pure_sup',
                'MAPPO, fixed capacity',
                '#00A087', '--', 'o', 2),
            (
                'sota_pred_maddpg_pure_sup',
                'Prediction-augmented MADDPG',
                '#4DBBD5', '-.', 's', 3),
            (
                'sota_proposed_maddpg_full_sup',
                'Proposed MADDPG + Forecast-MC',
                '#E64B35', '-', '*', 6),
            (
                'sota_mappo_full_sup',
                'MAPPO + Forecast-MC',
                '#F39C12', ':', '^', 4),
        ],
    },
    'ablation': {
        'filename':
            'Fig15_Orthogonal_Ablation',
        'description':
            'Orthogonal component ablation',
        'curves': [
            (
                'ablation_maddpg_pure_sup',
                'No proactive capacity bound',
                '#7F8C8D', ':', 'x', 1),
            (
                'ablation_random_full_sup',
                'No learned offloading',
                '#4DBBD5', '--', 's', 2),
            (
                'control_maddpg_full_sup_no_fallback',
                'No reactive fallback',
                '#00A087', '-.', 'o', 3),
            (
                'sota_proposed_maddpg_full_sup',
                'Complete framework',
                '#E64B35', '-', '^', 6),
        ],
    },
    'engine': {
        'filename':
            'Fig16_RL_Engine_Comparison',
        'description':
            'RL engine comparison',
        'curves': [
            (
                'engine_madqn_full_sup',
                'MADQN',
                '#7F8C8D', ':', 'x', 1),
            (
                'engine_saddpg_full_sup',
                'SADDPG',
                '#4DBBD5', '--', 's', 2),
            (
                'sota_proposed_maddpg_full_sup',
                'MADDPG',
                '#E64B35', '-', '^', 6),
            (
                'sota_mappo_full_sup',
                'MAPPO',
                '#00A087', '-.', 'o', 4),
        ],
    },
    'incremental': {
        'filename':
            'Fig17_Proactive_Capacity_Validation',
        'description':
            'Incremental proactive-capacity validation',
        'curves': [
            (
                'ablation_maddpg_pure_sup',
                'Fixed capacity',
                '#7F8C8D', ':', 'x', 1),
            (
                'ablation_maddpg_forecast_sup',
                'Deterministic forecast only',
                '#E67E22', '--', 's', 3),
            (
                'ablation_maddpg_full_sup_no_borrowing',
                'Forecast-MC, no borrowing',
                '#4DBBD5', '-.', 'o', 4),
            (
                'sota_proposed_maddpg_full_sup',
                'Forecast-MC with borrowing',
                '#E64B35', '-', '^', 6),
        ],
    },
}

TRAJECTORY_METRICS = [
    (
        'latency',
        'System latency',
        'Latency (ms)',
        ['latency.pkl']),
    (
        'd1',
        r'System objective ($D_1$)',
        r'$D_1$ ($\times 10^{-6}$)',
        ['d1.pkl']),
    (
        'tardiness_penalty',
        'Soft-deadline tardiness penalty',
        'Penalty cost',
        ['tardiness.pkl']),
    (
        'team_return',
        'Team-return convergence',
        'Team return',
        [
            'team_rewards.pkl',
            'reward.pkl',
            'rewards.pkl']),
]

FINAL_METRICS = [
    ('latency', 'Latency', 'ms', 1000.0),
    ('d1', 'D1', 'x1e-6', 1e6),
    (
        'deadline_miss_ratio',
        'Deadline miss ratio',
        '%',
        100.0),
    (
        'tardiness_penalty',
        'Tardiness penalty',
        'Penalty cost',
        1.0),
    ('team_return', 'Team return', '', 1.0),
    (
        'degradation_rate',
        'Degradation rate',
        '%',
        1.0),
]

T_CRITICAL_975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776,
    5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
    9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
    13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120,
    17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
    25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048,
    29: 2.045, 30: 2.042,
}


def set_academic_style():
    try:
        plt.style.use('seaborn-v0_8-paper')
    except OSError:
        pass
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': [
            'Times New Roman',
            'Times',
            'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'axes.titlesize': 19,
        'axes.labelsize': 17,
        'xtick.labelsize': 13,
        'ytick.labelsize': 13,
        'legend.fontsize': 13,
        'axes.linewidth': 1.35,
        'lines.linewidth': 2.4,
        'lines.markersize': 7,
        'figure.dpi': 180,
        'savefig.dpi': 600,
        'axes.grid': True,
        'grid.alpha': 0.24,
        'grid.linestyle': '--',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })


def _seed_from_name(name):
    match = re.search(r'_seed_(\d+)$', name)
    return int(match.group(1)) if match else None


def _read_json(path):
    try:
        return json.loads(
            path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _run_dirs(plots_dir, case_id):
    case_dir = Path(plots_dir) / case_id
    if not case_dir.is_dir():
        return []
    return [
        item for item in sorted(
            case_dir.glob('*_seed_*'))
        if item.is_dir()
    ]


def _find_metric_file(run_dir, candidates):
    for filename in candidates:
        path = run_dir / filename
        if path.is_file():
            return path
    return None


def _load_trajectory_run(
        run_dir, candidates,
        require_complete=True):
    manifest = _read_json(
        run_dir / 'manifest.json')
    completed = _read_json(
        run_dir / 'COMPLETED.json')
    metric_path = _find_metric_file(
        run_dir, candidates)

    if manifest is None or metric_path is None:
        return None
    if (
            require_complete
            and (
                completed is None
                or completed.get('status')
                != 'completed')):
        return None
    if (
            manifest.get(
                'experiment_protocol_version')
            != EXPECTED_PROTOCOL):
        return None
    if bool(manifest.get(
            'evaluation_only', False)):
        return None

    try:
        with metric_path.open('rb') as stream:
            values = np.asarray(
                pickle.load(stream),
                dtype=np.float64)
    except (
            OSError, ValueError, TypeError,
            pickle.PickleError):
        return None

    if (
            values.ndim != 1
            or values.size == 0
            or not np.all(np.isfinite(values))):
        return None

    episodes = int(
        manifest.get(
            'num_episodes',
            values.size * 100))
    save_rate = int(
        manifest.get('save_rate', 100))
    expected_points = (
        episodes // save_rate)
    if (
            require_complete
            and values.size
            != expected_points):
        return None

    return {
        'seed': int(
            manifest.get(
                'seed',
                _seed_from_name(
                    run_dir.name) or -1)),
        'values': values,
        'episodes': episodes,
        'save_rate': save_rate,
        'metric_file':
            metric_path.name,
        'run_dir': str(run_dir),
    }


def load_case_trajectory(
        plots_dir, case_id, candidates,
        expected_seeds,
        require_complete=True,
        allow_missing=False):
    by_seed = {}
    for run_dir in _run_dirs(
            plots_dir, case_id):
        loaded = _load_trajectory_run(
            run_dir,
            candidates,
            require_complete=
                require_complete)
        if loaded is None:
            continue
        seed = loaded['seed']
        if seed in by_seed:
            raise ValueError(
                'Duplicate complete run for '
                '%s seed=%d'
                % (case_id, seed))
        by_seed[seed] = loaded

    missing = [
        seed for seed in expected_seeds
        if seed not in by_seed]
    if missing and not allow_missing:
        raise FileNotFoundError(
            'Missing complete protocol-v40 '
            'runs for %s seeds=%s'
            % (case_id, missing))

    selected = [
        by_seed[seed]
        for seed in expected_seeds
        if seed in by_seed]
    if not selected:
        raise FileNotFoundError(
            'No usable trajectories for %s'
            % case_id)

    save_rates = {
        item['save_rate']
        for item in selected}
    episodes_set = {
        item['episodes']
        for item in selected}
    lengths = {
        len(item['values'])
        for item in selected}
    if (
            len(save_rates) != 1
            or len(episodes_set) != 1
            or len(lengths) != 1):
        raise ValueError(
            'Inconsistent trajectories for %s'
            % case_id)

    matrix = np.vstack([
        item['values']
        for item in selected])
    save_rate = selected[0]['save_rate']
    x = (
        np.arange(
            matrix.shape[1])
        + 1) * save_rate
    return (
        x,
        matrix,
        [item['seed']
         for item in selected],
        selected,
    )


def _transform_trajectory(
        metric, matrix,
        metric_files):
    if metric == 'latency':
        return matrix * 1000.0
    if metric == 'd1':
        return matrix * 1e6
    if metric == 'team_return':
        legacy_only = all(
            filename == 'rewards.pkl'
            for filename in metric_files)
        if legacy_only:
            return matrix / 6.0
    return matrix


def _smooth_rows(matrix, window=10):
    return np.asarray([
        pd.Series(row).rolling(
            window=window,
            min_periods=1).mean().to_numpy()
        for row in matrix
    ], dtype=np.float64)


def _t_critical(n):
    if n <= 1:
        return 0.0
    return T_CRITICAL_975.get(
        n - 1, 1.96)


def _mean_ci(matrix):
    n = matrix.shape[0]
    mean = np.mean(matrix, axis=0)
    if n <= 1:
        return mean, np.zeros_like(mean)
    sd = np.std(
        matrix, axis=0, ddof=1)
    half = (
        _t_critical(n)
        * sd / math.sqrt(float(n)))
    return mean, half


def _stats(values):
    values = np.asarray(
        values, dtype=np.float64)
    values = values[
        np.isfinite(values)]
    n = int(values.size)
    if n == 0:
        return {
            'n': 0,
            'mean': np.nan,
            'sd': np.nan,
            'ci95_low': np.nan,
            'ci95_high': np.nan,
            'ci95_half_width': np.nan,
            'median': np.nan,
            'q1': np.nan,
            'q3': np.nan,
            'iqr': np.nan,
            'min': np.nan,
            'max': np.nan,
        }

    mean = float(np.mean(values))
    sd = (
        float(np.std(values, ddof=1))
        if n > 1 else 0.0)
    half = (
        _t_critical(n)
        * sd / math.sqrt(float(n))
        if n > 1 else 0.0)
    q1, median, q3 = np.percentile(
        values, [25, 50, 75])
    return {
        'n': n,
        'mean': mean,
        'sd': sd,
        'ci95_low': mean - half,
        'ci95_high': mean + half,
        'ci95_half_width': half,
        'median': float(median),
        'q1': float(q1),
        'q3': float(q3),
        'iqr': float(q3 - q1),
        'min': float(np.min(values)),
        'max': float(np.max(values)),
    }


def _set_inset_limits(
        axins, x, bands):
    start = max(
        0, int(len(x) * 0.65))
    axins.set_xlim(
        float(x[start]),
        float(x[-1]))
    values = []
    for mean, half in bands:
        values.extend(
            (mean[start:] - half[start:])
            .tolist())
        values.extend(
            (mean[start:] + half[start:])
            .tolist())
    values = np.asarray(
        values, dtype=np.float64)
    values = values[
        np.isfinite(values)]
    if values.size:
        low = float(np.min(values))
        high = float(np.max(values))
        span = max(
            high - low,
            max(
                abs(low),
                abs(high),
                1.0) * 0.04)
        axins.set_ylim(
            low - 0.12 * span,
            high + 0.12 * span)
    axins.tick_params(
        axis='both', labelsize=9)
    axins.xaxis.set_major_locator(
        ticker.MaxNLocator(
            integer=True, nbins=3))
    axins.yaxis.set_major_locator(
        ticker.MaxNLocator(nbins=4))
    axins.grid(
        True, alpha=0.18,
        linestyle=':')


def _expected_seeds_for_case(case_id):
    if case_id == (
            'control_maddpg_full_sup_no_fallback'):
        return SECONDARY_SEEDS
    return CORE_SEEDS


def render_group(
        plots_dir, output_dir,
        group_key, allow_incomplete,
        source_rows):
    set_academic_style()
    group = GROUPS[group_key]
    fig, axes = plt.subplots(
        2, 2,
        figsize=(14.8, 10.7))
    axes = axes.flatten()
    seed_counts = []

    for metric_index, (
            metric, title, ylabel,
            candidates) in enumerate(
                TRAJECTORY_METRICS):
        ax = axes[metric_index]
        axins = ax.inset_axes(
            [0.53, 0.49, 0.44, 0.41])
        axins.set_facecolor(
            (1, 1, 1, 0.96))
        bands = []
        common_x = None

        for curve_index, (
                case_id, label, color,
                linestyle, marker,
                zorder) in enumerate(
                    group['curves']):
            expected = (
                _expected_seeds_for_case(
                    case_id))
            x, matrix, seeds, runs = (
                load_case_trajectory(
                    plots_dir,
                    case_id,
                    candidates,
                    expected,
                    allow_missing=
                        allow_incomplete))
            metric_files = [
                item['metric_file']
                for item in runs]
            matrix = _transform_trajectory(
                metric,
                matrix,
                metric_files)
            smoothed = _smooth_rows(
                matrix, window=10)
            mean, half = _mean_ci(
                smoothed)
            common_x = x
            seed_counts.append(
                len(seeds))
            markevery = (
                curve_index * 3, 14)

            ax.plot(
                x, mean,
                label=label,
                color=color,
                linestyle=linestyle,
                marker=marker,
                markevery=markevery,
                zorder=zorder)
            ax.fill_between(
                x,
                mean - half,
                mean + half,
                color=color,
                alpha=0.13,
                linewidth=0,
                zorder=max(
                    zorder - 1, 0))
            axins.plot(
                x, mean,
                color=color,
                linestyle=linestyle,
                linewidth=1.7)
            axins.fill_between(
                x,
                mean - half,
                mean + half,
                color=color,
                alpha=0.10,
                linewidth=0)
            bands.append((mean, half))

            for seed_index, seed in enumerate(
                    seeds):
                for point_index, episode in enumerate(
                        x):
                    source_rows.append({
                        'figure_group':
                            group_key,
                        'case_id': case_id,
                        'label': label,
                        'metric': metric,
                        'seed': seed,
                        'episode':
                            int(episode),
                        'raw_value':
                            float(
                                matrix[
                                    seed_index,
                                    point_index]),
                        'smoothed_value':
                            float(
                                smoothed[
                                    seed_index,
                                    point_index]),
                    })

        _set_inset_limits(
            axins, common_x, bands)
        axins.text(
            0.5, 0.97,
            'Late episodes',
            transform=axins.transAxes,
            ha='center',
            va='top',
            fontsize=10,
            fontweight='bold')

        ax.set_title(
            title,
            fontweight='bold',
            pad=10)
        ax.set_xlabel('Episodes')
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_locator(
            ticker.MaxNLocator(
                integer=True, nbins=6))
        if metric in [
                'latency',
                'd1',
                'tardiness_penalty']:
            ax.set_ylim(bottom=0)

    handles, labels = (
        axes[0]
        .get_legend_handles_labels())
    fig.legend(
        handles,
        labels,
        loc='upper center',
        bbox_to_anchor=(0.5, 0.985),
        ncol=2,
        frameon=False,
        fontsize=13,
        columnspacing=1.2,
        handlelength=2.5)
    fig.text(
        0.5, 0.925,
        'Lines show seed means; bands show 95% t confidence intervals.',
        ha='center',
        fontsize=11.5)
    fig.tight_layout(
        rect=[0.01, 0.01, 0.99, 0.89],
        h_pad=1.4,
        w_pad=1.2)

    output_dir.mkdir(
        parents=True, exist_ok=True)
    base = output_dir / group['filename']
    fig.savefig(
        str(base) + '.pdf',
        bbox_inches='tight')
    fig.savefig(
        str(base) + '.png',
        dpi=600,
        bbox_inches='tight')
    fig.savefig(
        str(base) + '.svg',
        bbox_inches='tight')
    plt.close(fig)
    print(
        'Generated %s'
        % base)


def _load_evaluation_run(run_dir):
    manifest = _read_json(
        run_dir / 'manifest.json')
    completed = _read_json(
        run_dir / 'COMPLETED.json')
    summary = _read_json(
        run_dir
        / 'evaluation_summary.json')
    if (
            manifest is None
            or completed is None
            or summary is None
            or completed.get('status')
            != 'completed'
            or manifest.get(
                'experiment_protocol_version')
            != EXPECTED_PROTOCOL):
        return None
    return manifest, summary


def _summary_metric_payload(
        summary, metric, run_dir):
    """Return an unambiguous held-out metric payload.

    `tardiness_penalty` must be written explicitly by the evaluator.
    The legacy key `tardiness` is intentionally not accepted because it may
    represent raw tardiness time rather than reward-side penalty cost.
    """
    if metric == 'team_return':
        payload = summary.get(
            'team_return',
            summary.get('reward'))
    else:
        payload = summary.get(metric)

    if payload is None:
        if metric == 'tardiness_penalty':
            raise ValueError(
                'Missing explicit held-out tardiness_penalty in %s. '
                'Do not substitute summary["tardiness"], because that '
                'field may be raw tardiness time. Re-run held-out '
                'evaluation with the corrected evaluator.'
                % run_dir)
        return None

    required = ('mean', 'std', 'count')
    if (
            not isinstance(payload, dict)
            or any(key not in payload for key in required)):
        raise ValueError(
            'Invalid evaluation-summary payload for %s in %s; '
            'required keys are mean, std and count.'
            % (metric, run_dir))
    try:
        mean_value = float(payload['mean'])
        std_value = float(payload['std'])
        count_value = int(payload['count'])
    except (TypeError, ValueError):
        raise ValueError(
            'Non-numeric evaluation-summary payload for %s in %s'
            % (metric, run_dir))
    if (
            not np.isfinite(mean_value)
            or not np.isfinite(std_value)
            or std_value < 0.0
            or count_value <= 0):
        raise ValueError(
            'Invalid held-out statistics for %s in %s'
            % (metric, run_dir))
    return payload


def _degradation_rate(
        plots_dir, case_id, seed):
    try:
        _, matrix, seeds, _ = (
            load_case_trajectory(
                plots_dir,
                case_id,
                [
                    'team_rewards.pkl',
                    'reward.pkl',
                    'rewards.pkl'],
                [seed],
                allow_missing=False))
    except (
            FileNotFoundError,
            ValueError):
        return np.nan

    row = matrix[0]
    if np.nanmedian(row) > 1000:
        row = row / 6.0
    smoothed = (
        pd.Series(row)
        .rolling(
            window=5,
            min_periods=1)
        .mean()
        .to_numpy())
    peak = float(np.max(smoothed))
    tail_start = max(
        int(len(smoothed) * 0.8), 0)
    tail = float(np.mean(
        smoothed[tail_start:]))
    return float(
        max(
            peak - tail, 0.0)
        / max(abs(peak), 1e-12)
        * 100.0)


def collect_main_seed_metrics(
        plots_dir, allow_incomplete):
    rows = []
    for case_id in CORE_CASES:
        expected = CORE_SEEDS
        found = {}
        for run_dir in _run_dirs(
                plots_dir, case_id):
            loaded = _load_evaluation_run(
                run_dir)
            if loaded is None:
                continue
            manifest, summary = loaded
            if bool(manifest.get(
                    'evaluation_only', False)):
                continue
            seed = int(manifest['seed'])
            found[seed] = (
                run_dir,
                manifest,
                summary)

        missing = [
            seed for seed in expected
            if seed not in found]
        if missing and not allow_incomplete:
            raise FileNotFoundError(
                'Missing final evaluations '
                'for %s seeds=%s'
                % (case_id, missing))

        for seed in expected:
            if seed not in found:
                continue
            run_dir, manifest, summary = (
                found[seed])
            row = {
                'case_id': case_id,
                'label':
                    CASE_LABELS[case_id],
                'seed': int(seed),
                'protocol':
                    manifest.get(
                        'experiment_protocol_version'),
                'deadline_model':
                    manifest.get(
                        'deadline_model'),
                'deadline_factor':
                    manifest.get(
                        'deadline_factor'),
                'mc_samples':
                    manifest.get(
                        'mc_samples'),
                'disable_resource_borrowing':
                    manifest.get(
                        'disable_resource_borrowing',
                        False),
                'run_dir': str(run_dir),
            }
            for metric, _, _, scale in (
                    FINAL_METRICS):
                if metric == (
                        'degradation_rate'):
                    value = _degradation_rate(
                        plots_dir,
                        case_id,
                        seed)
                else:
                    payload = _summary_metric_payload(
                        summary, metric, run_dir)
                    value = (
                        float(payload['mean'])
                        * scale
                        if payload is not None
                        else np.nan)
                row[metric] = value
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_main_metrics(seed_frame):
    rows = []
    for case_id in CORE_CASES:
        case_rows = seed_frame[
            seed_frame['case_id']
            == case_id]
        for metric, label, unit, _ in (
                FINAL_METRICS):
            stats = _stats(
                case_rows[metric].to_numpy())
            rows.append({
                'case_id': case_id,
                'label':
                    CASE_LABELS[case_id],
                'metric': metric,
                'metric_label': label,
                'unit': unit,
                **stats,
            })
    return pd.DataFrame(rows)


def _hedges_g(a, b):
    a = np.asarray(
        a, dtype=np.float64)
    b = np.asarray(
        b, dtype=np.float64)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return np.nan
    s1 = np.var(a, ddof=1)
    s2 = np.var(b, ddof=1)
    pooled = math.sqrt(
        (
            (n1 - 1) * s1
            + (n2 - 1) * s2
        )
        / max(n1 + n2 - 2, 1))
    if pooled <= 0:
        return 0.0
    d = (
        np.mean(a) - np.mean(b)
    ) / pooled
    correction = (
        1.0
        - 3.0
        / max(
            4.0 * (n1 + n2) - 9.0,
            1.0))
    return float(d * correction)


def _holm_adjust(p_values):
    p_values = np.asarray(
        p_values, dtype=np.float64)
    adjusted = np.full(
        p_values.shape, np.nan)
    valid = np.where(
        np.isfinite(p_values))[0]
    if valid.size == 0:
        return adjusted

    ordered = valid[
        np.argsort(p_values[valid])]
    m = len(ordered)
    running = 0.0
    for rank, index in enumerate(
            ordered):
        value = min(
            (m - rank) * p_values[index],
            1.0)
        running = max(
            running, value)
        adjusted[index] = running
    return adjusted


def statistical_tests(seed_frame):
    proposed = seed_frame[
        seed_frame['case_id']
        == 'sota_proposed_maddpg_full_sup']
    rows = []

    comparison_cases = [
        case_id for case_id in CORE_CASES
        if case_id
        != 'sota_proposed_maddpg_full_sup']
    for metric, label, unit, _ in (
            FINAL_METRICS):
        for case_id in comparison_cases:
            baseline = seed_frame[
                seed_frame['case_id']
                == case_id]
            a = proposed[metric].dropna(
            ).to_numpy(dtype=float)
            b = baseline[metric].dropna(
            ).to_numpy(dtype=float)

            if (
                    scipy_stats is not None
                    and len(a) >= 2
                    and len(b) >= 2):
                result = scipy_stats.ttest_ind(
                    a, b,
                    equal_var=False)
                statistic = float(
                    result.statistic)
                p_value = float(
                    result.pvalue)
            else:
                statistic = np.nan
                p_value = np.nan

            rows.append({
                'metric': metric,
                'metric_label': label,
                'unit': unit,
                'comparison_case':
                    case_id,
                'comparison_label':
                    CASE_LABELS[case_id],
                'proposed_mean':
                    float(np.mean(a))
                    if len(a) else np.nan,
                'comparison_mean':
                    float(np.mean(b))
                    if len(b) else np.nan,
                'welch_t':
                    statistic,
                'p_value':
                    p_value,
                'hedges_g':
                    _hedges_g(a, b),
                'n_proposed':
                    len(a),
                'n_comparison':
                    len(b),
            })

    frame = pd.DataFrame(rows)
    frame['holm_p_value'] = np.nan
    for metric in frame['metric'].unique():
        mask = (
            frame['metric'] == metric)
        frame.loc[
            mask,
            'holm_p_value'] = _holm_adjust(
                frame.loc[
                    mask,
                    'p_value'].to_numpy())
    return frame


def _sensitivity_case_id(kind, value):
    if kind == 'deadline':
        token = (
            ('%.1f' % float(value))
            .replace('.', 'p'))
        return (
            'sensitivity_deadline_factor_'
            + token)
    return (
        'sensitivity_mc_samples_%d'
        % int(value))


def collect_sensitivity(
        plots_dir, kind, values,
        allow_incomplete):
    rows = []
    for value in values:
        case_id = _sensitivity_case_id(
            kind, value)
        found = {}
        for run_dir in _run_dirs(
                plots_dir, case_id):
            loaded = _load_evaluation_run(
                run_dir)
            if loaded is None:
                continue
            manifest, summary = loaded
            if not bool(manifest.get(
                    'evaluation_only', False)):
                continue
            found[int(manifest['seed'])] = (
                run_dir,
                manifest,
                summary)

        missing = [
            seed for seed in CORE_SEEDS
            if seed not in found]
        if missing and not allow_incomplete:
            raise FileNotFoundError(
                'Missing %s sensitivity '
                'case=%s seeds=%s'
                % (kind, value, missing))

        for seed in CORE_SEEDS:
            if seed not in found:
                continue
            run_dir, manifest, summary = (
                found[seed])
            row = {
                'sensitivity_type': kind,
                'setting': value,
                'case_id': case_id,
                'seed': seed,
                'run_dir': str(run_dir),
            }
            for metric, _, _, scale in (
                    FINAL_METRICS):
                if metric == (
                        'degradation_rate'):
                    continue
                payload = _summary_metric_payload(
                    summary, metric, run_dir)
                row[metric] = (
                    float(payload['mean'])
                    * scale
                    if payload is not None
                    else np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_sensitivity(frame):
    rows = []
    for (
            sensitivity_type,
            setting), group in frame.groupby(
                ['sensitivity_type', 'setting']):
        for metric in [
                'latency',
                'd1',
                'deadline_miss_ratio',
                'tardiness_penalty',
                'team_return']:
            stats = _stats(
                group[metric].to_numpy())
            rows.append({
                'sensitivity_type':
                    sensitivity_type,
                'setting': setting,
                'metric': metric,
                **stats,
            })
    return pd.DataFrame(rows)


def render_sensitivity(
        summary_frame, output_dir,
        kind):
    set_academic_style()
    if kind == 'deadline':
        title_prefix = (
            'Deadline-factor sensitivity')
        filename = (
            'Fig18_Deadline_Factor_Sensitivity')
        x_label = (
            r'Deadline factor $k$ in $D=k\times EFT$')
    else:
        title_prefix = (
            'Monte-Carlo sample-size sensitivity')
        filename = (
            'Fig19_MC_Sample_Sensitivity')
        x_label = 'MC samples'

    metrics = [
        (
            'latency',
            'Held-out latency',
            'Latency (ms)'),
        (
            'd1',
            r'Held-out $D_1$',
            r'$D_1$ ($\times 10^{-6}$)'),
        (
            'deadline_miss_ratio',
            'Deadline miss ratio',
            'Miss ratio (%)'),
        (
            'team_return',
            'Held-out team return',
            'Team return'),
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13.5, 9.5))
    for ax, (
            metric, title,
            ylabel) in zip(
                axes.flatten(), metrics):
        rows = summary_frame[
            summary_frame['metric']
            == metric].sort_values(
                'setting')
        x = rows['setting'].to_numpy(
            dtype=float)
        y = rows['mean'].to_numpy(
            dtype=float)
        low = rows['ci95_low'].to_numpy(
            dtype=float)
        high = rows['ci95_high'].to_numpy(
            dtype=float)
        ax.plot(
            x, y,
            marker='o',
            linewidth=2.5)
        ax.fill_between(
            x, low, high,
            alpha=0.16)
        ax.set_title(
            title,
            fontweight='bold')
        ax.set_xlabel(x_label)
        ax.set_ylabel(ylabel)
        if kind == 'mc':
            ax.set_xscale('log')
            ax.set_xticks(x)
            ax.get_xaxis().set_major_formatter(
                ticker.ScalarFormatter())
        if metric in [
                'latency',
                'd1',
                'deadline_miss_ratio']:
            ax.set_ylim(bottom=0)

    fig.suptitle(
        title_prefix,
        fontsize=20,
        fontweight='bold',
        y=0.995)
    fig.text(
        0.5, 0.955,
        'Points are five-seed means; bands are 95% t confidence intervals.',
        ha='center',
        fontsize=11.5)
    fig.tight_layout(
        rect=[0.02, 0.02, 0.98, 0.93])
    base = output_dir / filename
    fig.savefig(
        str(base) + '.pdf',
        bbox_inches='tight')
    fig.savefig(
        str(base) + '.png',
        dpi=600,
        bbox_inches='tight')
    fig.savefig(
        str(base) + '.svg',
        bbox_inches='tight')
    plt.close(fig)


def render_scheduler(
        plots_dir, output_dir):
    source = (
        Path(plots_dir)
        / 'scheduler_benchmark'
        / 'scheduler_summary.csv')
    if not source.is_file():
        raise FileNotFoundError(
            'Missing scheduler benchmark: %s'
            % source)
    frame = pd.read_csv(source)

    metrics = [
        (
            'makespan_seconds',
            'Makespan',
            'Seconds'),
        (
            'workflow_deadline_miss_ratio',
            'Workflow deadline miss ratio',
            'Ratio'),
        (
            'mean_positive_lateness_seconds',
            'Positive lateness',
            'Seconds'),
        (
            'machine_utilization',
            'Machine utilization',
            'Ratio'),
    ]

    set_academic_style()
    fig, axes = plt.subplots(
        2, 2,
        figsize=(13.2, 9.2))
    schedulers = ['SUP', 'HEFT', 'EDF']

    for ax, (
            metric, title,
            ylabel) in zip(
                axes.flatten(), metrics):
        rows = frame[
            frame['metric'] == metric]
        rows = rows.set_index(
            'scheduler').loc[schedulers]
        means = rows['mean'].to_numpy(
            dtype=float)
        lows = rows['ci95_low'].to_numpy(
            dtype=float)
        highs = rows['ci95_high'].to_numpy(
            dtype=float)
        errors = np.vstack([
            means - lows,
            highs - means])
        ax.bar(
            schedulers,
            means,
            yerr=errors,
            capsize=5)
        ax.set_title(
            title,
            fontweight='bold')
        ax.set_ylabel(ylabel)
        if metric != (
                'mean_positive_lateness_seconds'):
            ax.set_ylim(bottom=0)

    fig.suptitle(
        'Reconstructed-DAG scheduler comparison',
        fontsize=20,
        fontweight='bold',
        y=0.995)
    fig.text(
        0.5, 0.955,
        'Bars are five-seed means; error bars are 95% t confidence intervals.',
        ha='center',
        fontsize=11.5)
    fig.tight_layout(
        rect=[0.02, 0.02, 0.98, 0.93])
    base = (
        output_dir
        / 'Fig20_SUP_HEFT_EDF_Comparison')
    fig.savefig(
        str(base) + '.pdf',
        bbox_inches='tight')
    fig.savefig(
        str(base) + '.png',
        dpi=600,
        bbox_inches='tight')
    fig.savefig(
        str(base) + '.svg',
        bbox_inches='tight')
    plt.close(fig)


def _write_excel(
        path, tables):
    try:
        with pd.ExcelWriter(
                path,
                engine='openpyxl') as writer:
            for sheet, frame in tables.items():
                frame.to_excel(
                    writer,
                    sheet_name=sheet[:31],
                    index=False)
        return True
    except Exception as exc:
        print(
            'WARNING: XLSX export skipped: %s'
            % exc)
        return False


def _write_markdown_report(
        output_dir,
        main_summary,
        deadline_summary,
        mc_summary,
        tests):
    proposed = main_summary[
        main_summary['case_id']
        == 'sota_proposed_maddpg_full_sup']
    lines = [
        '# Reviewer-oriented statistical report',
        '',
        '- Experimental protocol: `%s`'
        % EXPECTED_PROTOCOL,
        '- Independent training seeds: `%s`'
        % CORE_SEEDS,
        '- Main figures: seed mean with 95% t confidence interval.',
        '- Tables report SD, 95% CI and IQR at the training-seed level.',
        '- Episodes and save windows are not treated as independent replicates.',
        '',
        '## Proposed method',
        '',
    ]
    for _, row in proposed.iterrows():
        lines.append(
            '- %s: %.6g ± %.6g SD; 95%% CI [%.6g, %.6g]'
            % (
                row['metric_label'],
                row['mean'],
                row['sd'],
                row['ci95_low'],
                row['ci95_high']))
    lines.extend([
        '',
        '## Sensitivity outputs',
        '',
        '- Deadline factors: %s'
        % sorted(
            deadline_summary['setting']
            .unique().tolist()),
        '- MC sample sizes: %s'
        % sorted(
            mc_summary['setting']
            .unique().tolist()),
        '- Scheduling alternatives: SUP, HEFT and EDF.',
        '',
        '## Statistical tests',
        '',
        'Welch tests compare the proposed method with each baseline. '
        'Holm-adjusted p-values and Hedges g are exported in '
        '`welch_holm_effect_sizes.csv`.',
        '',
    ])
    (
        output_dir
        / 'reviewer_statistical_report.md'
    ).write_text(
        '\n'.join(lines),
        encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Generate all reviewer figures, source data and '
            'seed-level statistical tables. Running with no '
            'arguments generates every output.'))
    parser.add_argument(
        '--plots-dir',
        default='./learning_curves/')
    parser.add_argument(
        '--output-dir',
        default=None)
    parser.add_argument(
        '--allow-incomplete',
        action='store_true',
        default=False)
    args = parser.parse_args()

    plots_dir = Path(
        args.plots_dir).resolve()
    if not plots_dir.is_dir():
        raise FileNotFoundError(
            'Results directory not found: %s'
            % plots_dir)
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else plots_dir / 'paper_figures')
    table_dir = (
        output_dir
        / 'reviewer_tables')
    output_dir.mkdir(
        parents=True, exist_ok=True)
    table_dir.mkdir(
        parents=True, exist_ok=True)

    source_rows = []
    for group_key in [
            'baseline',
            'ablation',
            'engine',
            'incremental']:
        render_group(
            plots_dir,
            output_dir,
            group_key,
            args.allow_incomplete,
            source_rows)

    source_frame = pd.DataFrame(
        source_rows)
    source_frame.to_csv(
        table_dir
        / 'figure_trajectory_source_data.csv',
        index=False)

    main_seed = collect_main_seed_metrics(
        plots_dir,
        args.allow_incomplete)
    main_summary = summarize_main_metrics(
        main_seed)
    tests = statistical_tests(
        main_seed)

    deadline_seed = collect_sensitivity(
        plots_dir,
        'deadline',
        [1.5, 2.0, 2.5, 3.0],
        args.allow_incomplete)
    deadline_summary = summarize_sensitivity(
        deadline_seed)
    mc_seed = collect_sensitivity(
        plots_dir,
        'mc',
        [100, 500, 2000, 5000],
        args.allow_incomplete)
    mc_summary = summarize_sensitivity(
        mc_seed)

    render_sensitivity(
        deadline_summary,
        output_dir,
        'deadline')
    render_sensitivity(
        mc_summary,
        output_dir,
        'mc')
    render_scheduler(
        plots_dir,
        output_dir)

    scheduler_seed_path = (
        plots_dir
        / 'scheduler_benchmark'
        / 'scheduler_seed_level.csv')
    scheduler_summary_path = (
        plots_dir
        / 'scheduler_benchmark'
        / 'scheduler_summary.csv')
    scheduler_seed = pd.read_csv(
        scheduler_seed_path)
    scheduler_summary = pd.read_csv(
        scheduler_summary_path)

    tables = {
        'main_seed_level':
            main_seed,
        'main_summary':
            main_summary,
        'deadline_seed_level':
            deadline_seed,
        'deadline_summary':
            deadline_summary,
        'mc_seed_level':
            mc_seed,
        'mc_summary':
            mc_summary,
        'scheduler_seed_level':
            scheduler_seed,
        'scheduler_summary':
            scheduler_summary,
        'welch_holm_effects':
            tests,
    }

    for name, frame in tables.items():
        frame.to_csv(
            table_dir
            / ('%s.csv' % name),
            index=False)

    _write_excel(
        table_dir
        / 'reviewer_results_tables.xlsx',
        tables)

    metadata = {
        'plot_version': PLOT_VERSION,
        'expected_protocol':
            EXPECTED_PROTOCOL,
        'core_seeds': CORE_SEEDS,
        'secondary_seeds':
            SECONDARY_SEEDS,
        'confidence_interval': (
            'two-sided 95% Student-t interval '
            'over independent training-seed means'),
        'variability_outputs': [
            'standard deviation',
            '95% confidence interval',
            'interquartile range'],
        'statistical_tests': (
            'Welch independent-sample t-test, '
            'Holm correction within each metric, '
            'Hedges g effect size'),
        'tardiness_figure_semantics': (
            'All tardiness convergence panels use the reward-side '
            'soft-deadline penalty stored in tardiness.pkl. '
            'Held-out tables use only the explicit evaluation-summary '
            'field tardiness_penalty. The ambiguous legacy field '
            'tardiness is never substituted or merged.'),
        'tardiness_training_artifact_provenance': (
            'Protocol-v40 training curves were reconstructed from the '
            'original run.log TardyPen entries and are documented under '
            'learning_curves/reproducibility.'),
        'tardiness_held_out_requirement': (
            'Every evaluation_summary.json used for tables must contain '
            'an explicit tardiness_penalty payload with mean, std and count. '
            'Raw tardiness time may be stored under a separate clearly '
            'unit-labelled field but is not used as penalty cost.'),
        'generated_figures': [
            GROUPS[key]['filename']
            for key in GROUPS
        ] + [
            'Fig18_Deadline_Factor_Sensitivity',
            'Fig19_MC_Sample_Sensitivity',
            'Fig20_SUP_HEFT_EDF_Comparison',
        ],
    }
    (
        table_dir
        / 'analysis_metadata.json'
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False),
        encoding='utf-8')

    _write_markdown_report(
        table_dir,
        main_summary,
        deadline_summary,
        mc_summary,
        tests)

    print(
        'All figures and reviewer files generated.')
    print(
        'Figures: %s' % output_dir)
    print(
        'Tables: %s' % table_dir)


if __name__ == '__main__':
    main()
