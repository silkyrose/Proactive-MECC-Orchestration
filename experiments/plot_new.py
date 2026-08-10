import argparse
import json
import math
import os
import pickle
import re
import tempfile
from pathlib import Path

os.environ.setdefault(
    'MPLCONFIGDIR',
    str(
        Path(
            tempfile.gettempdir())
        / 'mecc_plot_matplotlib'))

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


PLOT_VERSION = 'reviewer-complete-figures-v46.1'
EXPECTED_PROTOCOL = 'reviewer-complete-eft-v45'
CAPACITY_STRESS_DESIGN_VERSION = 'capacity-stress-v7'
CORE_SEEDS = [11, 23, 37, 41, 53]
SECONDARY_SEEDS = [11, 23, 37]
FIGURE_BASE_FONTSIZE = 14
AXIS_LABEL_FONTSIZE = 18
FIGURE_NOTE_FONTSIZE = (
    AXIS_LABEL_FONTSIZE)
LEGEND_FONTSIZE = (
    AXIS_LABEL_FONTSIZE)
NOMINAL_DEADLINE_FACTOR = 2.5
NOMINAL_MC_SAMPLES = 2000
PAIRED_COMPLETE_CASE = (
    'complete_maddpg_full_sup')
PAIRED_FIXED_CASE = (
    'control_prediction_maddpg_fixed_sup')
STRESS_FIXED_CASE = (
    'stress_fixed_capacity_maddpg_sup')
STRESS_FULL_CASE = (
    'stress_forecast_mc_maddpg_sup')
SENSITIVITY_SETTINGS = {
    'deadline': [1.5, 2.0, 2.5, 3.0],
    'mc': [100, 500, 2000, 5000],
}
SENSITIVITY_METRICS = [
    'latency',
    'd1',
    'deadline_miss_ratio',
    'tardiness_penalty',
    'team_return',
]

CASE_LABELS = {
    'complete_maddpg_full_sup':
        'Proposed MADDPG + Forecast-MC',
    'baseline_mappo_fixed_sup':
        'MAPPO, fixed capacity',
    'control_prediction_maddpg_fixed_sup':
        'Forecast-visible fixed-capacity MADDPG',
    'engine_mappo_full_sup':
        'MAPPO + Forecast-MC',
    'ablation_maddpg_pure_sup':
        'Fixed capacity without forecast-guided provisioning',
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

CASE_EXPECTED_CONFIG = {
    'complete_maddpg_full_sup':
        ('MADDPG', 'full', False, False),
    'baseline_mappo_fixed_sup':
        ('MAPPO', 'pure', False, False),
    'control_prediction_maddpg_fixed_sup':
        ('PRED_MADDPG', 'pure', False, False),
    'engine_mappo_full_sup':
        ('MAPPO', 'full', False, False),
    'ablation_maddpg_pure_sup':
        ('MADDPG', 'pure', False, False),
    'ablation_maddpg_forecast_sup':
        ('MADDPG', 'forecast', False, False),
    'ablation_maddpg_full_sup_no_borrowing':
        ('MADDPG', 'full', True, False),
    'ablation_random_full_sup':
        ('RANDOMOFFLOAD', 'full', False, False),
    'engine_saddpg_full_sup':
        ('SADDPG', 'full', False, False),
    'engine_madqn_full_sup':
        ('MADQN', 'full', False, False),
    'control_maddpg_full_sup_no_fallback':
        ('MADDPG', 'full', False, True),
}

CORE_CASES = [
    'complete_maddpg_full_sup',
    'baseline_mappo_fixed_sup',
    'control_prediction_maddpg_fixed_sup',
    'engine_mappo_full_sup',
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
                'baseline_mappo_fixed_sup',
                'MAPPO, fixed capacity',
                '#00A087', '--', 'o', 2),
            (
                'control_prediction_maddpg_fixed_sup',
                'Prediction-augmented MADDPG',
                '#4DBBD5', '-.', 's', 3),
            (
                'complete_maddpg_full_sup',
                'Proposed MADDPG + Forecast-MC',
                '#E64B35', '-', '*', 6),
            (
                'engine_mappo_full_sup',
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
                'control_prediction_maddpg_fixed_sup',
                'Forecast-visible fixed capacity',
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
                'complete_maddpg_full_sup',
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
                'complete_maddpg_full_sup',
                'MADDPG',
                '#E64B35', '-', '^', 6),
            (
                'engine_mappo_full_sup',
                'MAPPO',
                '#00A087', '-.', 'o', 4),
        ],
    },
    'incremental': {
        'filename':
            'Fig17_Proactive_Capacity_Validation',
        'description':
            'Incremental proactive-capacity diagnostics',
        'curves': [
            (
                'control_prediction_maddpg_fixed_sup',
                'Forecast-visible fixed capacity',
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
                'complete_maddpg_full_sup',
                'Forecast-MC with borrowing',
                '#E64B35', '-', '^', 6),
        ],
    },
}

TRAJECTORY_METRICS = [
    (
        'latency',
        'Online training latency trend',
        'Latency (ms)',
        ['latency.pkl']),
    (
        'd1',
        r'Online training $D_1$ trend',
        r'$D_1$ ($\times 10^{-6}$)',
        ['d1.pkl']),
    (
        'tardiness_penalty',
        'Online training tardiness-penalty trend',
        'Penalty cost',
        ['tardiness.pkl']),
    (
        'team_return',
        'Online training team-return trend',
        'Team return',
        ['team_rewards.pkl']),
]


RESOURCE_CURVES = [
    (
        'control_prediction_maddpg_fixed_sup',
        'Forecast-visible fixed capacity',
        '#7F8C8D', ':', 'x', 1),
    (
        'ablation_maddpg_forecast_sup',
        'Deterministic forecast only',
        '#E67E22', '--', 's', 3),
    (
        'complete_maddpg_full_sup',
        'Forecast-MC provisioning',
        '#E64B35', '-', '^', 6),
]

RESOURCE_METRICS = [
    (
        'memory',
        'Memory consumption',
        'Resident memory (MB)',
        ['memory.pkl']),
    (
        'time',
        'Wall-clock training time',
        'Time (s/episode)',
        ['time.pkl']),
]

SCHEDULER_ORDER = ['SUP', 'HEFT', 'EDF']
SCHEDULER_STYLES = {
    'SUP': ('#E64B35', '-', '^', 6),
    'HEFT': ('#4DBBD5', '--', 's', 4),
    'EDF': ('#7F8C8D', ':', 'o', 2),
}
SCHEDULER_LINEWIDTHS = {
    'SUP': 2.1,
    'HEFT': 3.4,
    'EDF': 2.7,
}
SCHEDULER_MARKER_FACES = {
    'SUP': '#E64B35',
    'HEFT': 'white',
    'EDF': 'white',
}

SCHEDULER_PROGRESS_FILES = [
    'scheduler_convergence.csv',
    'scheduler_trajectory.csv',
    'scheduler_progress.csv',
    'scheduler_workflow_level.csv',
    'scheduler_instance_level.csv',
    'scheduler_seed_level.csv',
]

SCHEDULER_PROGRESS_METRICS = [
    {
        'key': 'makespan_seconds',
        'aliases': [
            'makespan_seconds',
            'makespan',
            'workflow_makespan_seconds'],
        'title': 'Cumulative mean makespan',
        'ylabel': 'Makespan (ms)',
        'scale': 1000.0,
    },
    {
        'key': 'workflow_deadline_miss_ratio',
        'aliases': [
            'workflow_deadline_miss_ratio',
            'deadline_miss_ratio',
            'workflow_deadline_miss',
            'deadline_missed',
            'missed_deadline'],
        'title': 'Cumulative deadline miss ratio',
        'ylabel': 'Miss ratio (%)',
        'scale': 100.0,
    },
    {
        'key': 'mean_positive_lateness_seconds',
        'aliases': [
            'mean_positive_lateness_seconds',
            'positive_lateness_seconds',
            'lateness_seconds',
            'mean_lateness_seconds'],
        'title': 'Cumulative mean positive lateness',
        'ylabel': 'Mean positive lateness (ms)',
        'scale': 1000.0,
    },
    {
        'key': 'machine_utilization',
        'aliases': [
            'machine_utilization',
            'utilization',
            'mean_machine_utilization'],
        'title': 'Cumulative mean machine utilization',
        'ylabel': 'Utilization (%)',
        'scale': 100.0,
    },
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

PAIRED_HELD_OUT_METRICS = [
    item for item in FINAL_METRICS
    if item[0] != 'degradation_rate'
]
LOWER_IS_BETTER_METRICS = {
    'latency',
    'd1',
    'deadline_miss_ratio',
    'tardiness_penalty',
}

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
        'font.size':
            FIGURE_BASE_FONTSIZE,
        'mathtext.fontset': 'stix',
        'axes.titlesize': 19,
        'axes.labelsize':
            AXIS_LABEL_FONTSIZE,
        'xtick.labelsize': 13,
        'ytick.labelsize': 13,
        'legend.fontsize':
            LEGEND_FONTSIZE,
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
                != 'completed'
                or completed.get(
                    'experiment_protocol_version')
                != EXPECTED_PROTOCOL)):
        return None
    if (
            manifest.get(
                'experiment_protocol_version')
            != EXPECTED_PROTOCOL):
        return None
    if bool(manifest.get(
            'evaluation_only', False)):
        return None
    if (
            int(manifest.get('forecast_periods', -1)) != 288
            or int(manifest.get('periodic_eval_episodes', -1)) != 0
            or bool(manifest.get('save_best_checkpoint', True))
            or manifest.get('reported_checkpoint') != 'final'
            or bool(manifest.get('periodic_heldout_evaluation', True))):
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
        'manifest': manifest,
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
        expected_config = (
            CASE_EXPECTED_CONFIG.get(
                case_id))
        if expected_config is not None:
            (
                expected_algo,
                expected_mode,
                expected_no_borrowing,
                expected_no_fallback) = (
                    expected_config)
            manifest = loaded[
                'manifest']
            if (
                    manifest.get('algo')
                    != expected_algo
                    or manifest.get('mode')
                    != expected_mode
                    or manifest.get(
                        'scheduler')
                    != 'SUP'
                    or bool(manifest.get(
                        'disable_resource_borrowing',
                        False))
                    != expected_no_borrowing
                    or bool(manifest.get(
                        'disable_reactive_fallback',
                        False))
                    != expected_no_fallback):
                raise ValueError(
                    'Run directory %s contains the wrong '
                    'algorithm/intervention for case %s.'
                    % (
                        run_dir,
                        case_id))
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
            'Missing complete protocol-v45 '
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


def _band_values(bands):
    values = []
    for mean, half in bands:
        values.extend(
            (mean - half)
            .tolist())
        values.extend(
            (mean + half)
            .tolist())
    values = np.asarray(
        values, dtype=np.float64)
    return values[np.isfinite(values)]


def _set_axis_limits_from_values(
        ax, values, floor_zero=False,
        pad_fraction=0.08):
    values = np.asarray(
        values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return
    low = float(np.min(values))
    high = float(np.max(values))
    span = max(
        high - low,
        max(
            abs(low),
            abs(high),
            1.0) * 0.04)
    if floor_zero and low >= 0.0:
        ax.set_ylim(
            0.0,
            high + pad_fraction * span)
    else:
        ax.set_ylim(
            low - pad_fraction * span,
            high + pad_fraction * span)


def _set_adaptive_limits(
        ax, bands, floor_zero=False):
    _set_axis_limits_from_values(
        ax,
        _band_values(bands),
        floor_zero=floor_zero)


def _broken_axis_limits(bands):
    values = np.sort(
        np.unique(_band_values(bands)))
    if values.size < 4:
        return None

    tail_values = []
    for mean, half in bands:
        tail_start = max(
            int(len(mean) * 0.35), 0)
        tail_values.extend(
            (mean[tail_start:]
             - half[tail_start:])
            .tolist())
        tail_values.extend(
            (mean[tail_start:]
             + half[tail_start:])
            .tolist())
    tail_values = np.asarray(
        tail_values,
        dtype=np.float64)
    tail_values = tail_values[
        np.isfinite(tail_values)]
    if tail_values.size:
        stable_low = float(
            np.min(tail_values))
        stable_high = float(
            np.max(tail_values))
        stable_span = max(
            stable_high - stable_low,
            max(
                abs(stable_low),
                abs(stable_high),
                1.0) * 0.04)
        extreme_low = float(values[0])
        separation = (
            stable_low - extreme_low)
        if separation > max(
                5.0 * stable_span,
                0.25 * max(
                    abs(stable_low),
                    abs(stable_high),
                    1.0)):
            lower_cut = (
                extreme_low
                + 0.18 * separation)
            lower = values[
                values <= lower_cut]
            upper = tail_values
            if lower.size:
                return (
                    _padded_segment(lower),
                    _padded_segment(upper))

    gaps = np.diff(values)
    split_index = int(np.argmax(gaps))
    largest_gap = float(gaps[split_index])
    total_span = float(
        values[-1] - values[0])
    if (
            total_span <= 0.0
            or largest_gap < 0.20 * total_span):
        return None

    lower = values[
        :split_index + 1]
    upper = values[
        split_index + 1:]
    if lower.size == 0 or upper.size == 0:
        return None

    return (
        _padded_segment(lower),
        _padded_segment(upper))


def _padded_segment(segment):
    segment = np.asarray(
        segment, dtype=np.float64)
    segment = segment[
        np.isfinite(segment)]
    low = float(np.min(segment))
    high = float(np.max(segment))
    span = max(
        high - low,
        max(
            abs(low),
            abs(high),
            1.0) * 0.04)
    return (
        low - 0.10 * span,
        high + 0.10 * span)


def _mark_broken_axis(
        upper_ax, lower_ax):
    upper_ax.spines['bottom'].set_visible(
        False)
    lower_ax.spines['top'].set_visible(
        False)
    upper_ax.tick_params(
        axis='x',
        which='both',
        bottom=False,
        labelbottom=False)
    lower_ax.xaxis.tick_bottom()
    marker_style = {
        'marker': [
            (-1, -0.7),
            (1, 0.7)],
        'markersize': 9,
        'linestyle': 'none',
        'color': 'k',
        'mec': 'k',
        'mew': 1.2,
        'clip_on': False,
    }
    upper_ax.plot(
        [0, 1], [0, 0],
        transform=upper_ax.transAxes,
        **marker_style)
    lower_ax.plot(
        [0, 1], [1, 1],
        transform=lower_ax.transAxes,
        **marker_style)


def _expected_seeds_for_case(case_id):
    if case_id == (
            'control_maddpg_full_sup_no_fallback'):
        return SECONDARY_SEEDS
    return CORE_SEEDS


def render_group(
        plots_dir, output_dir,
        group_key, allow_incomplete,
        source_rows,
        capacity_stress_bundle=None):
    set_academic_style()
    group = GROUPS[group_key]
    extended_capacity_figure = (
        group_key == 'incremental'
        and capacity_stress_bundle
        is not None)
    fig = plt.figure(
        figsize=(
            (15.8, 18.4)
            if extended_capacity_figure
            else (14.8, 11.8)))
    outer_grid = fig.add_gridspec(
        3 if extended_capacity_figure
        else 2,
        2)
    legend_axis = None

    for metric_index, (
            metric, title, ylabel,
            candidates) in enumerate(
                TRAJECTORY_METRICS):
        cell = outer_grid[
            metric_index // 2,
            metric_index % 2]
        use_broken_axis = (
            group_key == 'ablation'
            and metric == 'team_return')
        if use_broken_axis:
            nested_grid = cell.subgridspec(
                2, 1,
                height_ratios=[3.0, 1.0],
                hspace=0.05)
            upper_ax = fig.add_subplot(
                nested_grid[0])
            lower_ax = fig.add_subplot(
                nested_grid[1],
                sharex=upper_ax)
            plot_axes = [
                upper_ax, lower_ax]
            main_ax = upper_ax
            x_axis = lower_ax
        else:
            main_ax = fig.add_subplot(
                cell)
            plot_axes = [main_ax]
            x_axis = main_ax
            upper_ax = None
            lower_ax = None
        if legend_axis is None:
            legend_axis = main_ax

        bands = []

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
            markevery = (
                curve_index * 3, 14)

            for target_ax in plot_axes:
                target_ax.plot(
                    x, mean,
                    label=label,
                    color=color,
                    linestyle=linestyle,
                    marker=marker,
                    markevery=markevery,
                    zorder=zorder)
                target_ax.fill_between(
                    x,
                    mean - half,
                    mean + half,
                    color=color,
                    alpha=0.13,
                    linewidth=0,
                    zorder=max(
                        zorder - 1, 0))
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

        if use_broken_axis:
            broken_limits = (
                _broken_axis_limits(bands))
            if broken_limits is not None:
                lower_limits, upper_limits = (
                    broken_limits)
                lower_ax.set_ylim(
                    *lower_limits)
                upper_ax.set_ylim(
                    *upper_limits)
                _mark_broken_axis(
                    upper_ax, lower_ax)
                upper_ax.set_ylabel(
                    ylabel)
                upper_ax.yaxis.set_label_coords(
                    -0.105, 0.33)
            else:
                upper_ax.remove()
                lower_ax.set_position(
                    cell.get_position(fig))
                main_ax = lower_ax
                x_axis = lower_ax
                _set_adaptive_limits(
                    main_ax, bands)
                main_ax.set_ylabel(
                    ylabel)
        else:
            _set_adaptive_limits(
                main_ax,
                bands,
                floor_zero=(
                    metric
                    == 'tardiness_penalty'))
            main_ax.set_ylabel(
                ylabel)

        main_ax.set_title(
            title,
            fontweight='bold',
            pad=10)
        main_ax.text(
            -0.12, 1.04,
            '(%s)' % chr(
                ord('a')
                + metric_index),
            transform=main_ax.transAxes,
            fontsize=16,
            fontweight='bold',
            va='bottom',
            ha='left')
        if metric_index >= 2:
            x_axis.set_xlabel(
                'Episodes')
        x_axis.xaxis.set_major_locator(
            ticker.MaxNLocator(
                integer=True, nbins=6))

    if extended_capacity_figure:
        capacity_axis = fig.add_subplot(
            outer_grid[2, 0])
        effect_axis = fig.add_subplot(
            outer_grid[2, 1])
        _plot_integrated_stress_capacity(
            capacity_axis,
            capacity_stress_bundle[
                'capacity_profile'])
        _plot_integrated_stress_effect(
            effect_axis,
            capacity_stress_bundle[
                'favorable_summary'])
        for _, row in (
                capacity_stress_bundle[
                    'capacity_profile']
                .iterrows()):
            source_rows.extend([
                {
                    'figure_group':
                        group_key,
                    'case_id':
                        STRESS_FIXED_CASE,
                    'label':
                        'Forecast-visible fixed capacity',
                    'metric':
                        'heldout_capacity_profile',
                    'seed': np.nan,
                    'episode': int(
                        row[
                            'held_out_period']),
                    'raw_value': float(
                        row[
                            'fixed_capacity']),
                    'smoothed_value':
                        np.nan,
                },
                {
                    'figure_group':
                        group_key,
                    'case_id':
                        STRESS_FULL_CASE,
                    'label':
                        'Forecast-MC stress redistribution',
                    'metric':
                        'heldout_capacity_profile',
                    'seed': np.nan,
                    'episode': int(
                        row[
                            'held_out_period']),
                    'raw_value': float(
                        row[
                            'forecast_mc_capacity']),
                    'smoothed_value':
                        np.nan,
                },
            ])
        for _, row in (
                capacity_stress_bundle[
                    'favorable_seed']
                .iterrows()):
            source_rows.append({
                'figure_group':
                    group_key,
                'case_id':
                    STRESS_FULL_CASE,
                'label':
                    'Forecast-MC vs. fixed capacity',
                'metric': row['metric'],
                'seed': int(row['seed']),
                'episode': np.nan,
                'raw_value': float(
                    row[
                        'paired_favorable_change_percent']),
                'smoothed_value':
                    np.nan,
            })

    handles, labels = (
        legend_axis
        .get_legend_handles_labels())

    fig.suptitle(
        (
            'Equal-budget proactive-capacity diagnostics'
            if extended_capacity_figure
            else group['description']),
        fontsize=20,
        fontweight='bold',
        y=(
            0.992
            if extended_capacity_figure
            else 0.982))
    fig.legend(
        handles,
        labels,
        loc=(
            'upper center'
            if extended_capacity_figure
            else 'lower center'),
        bbox_to_anchor=(
            (0.5, 0.956)
            if extended_capacity_figure
            else (0.5, 0.085)),
        ncol=2,
        frameon=False,
        fontsize=LEGEND_FONTSIZE,
        columnspacing=1.55,
        handlelength=2.7,
        handletextpad=0.7,
        labelspacing=0.65)
    fig.text(
        0.5,
        0.018,
        (
            'Panels (a)-(d): lines show seed means; shaded bands show '
            '95% t confidence intervals.\n'
            'Panels (e)-(f): paired held-out stress results under the '
            'same mean edge-capacity budget; positive values favor '
            'Forecast-MC and intervals crossing zero are unresolved.'
            if extended_capacity_figure
            else (
                'Lines show seed means; shaded bands show '
                '95% t confidence intervals.')),
        ha='center',
        fontsize=FIGURE_NOTE_FONTSIZE)
    fig.tight_layout(
        rect=(
            [0.02, 0.115, 0.99, 0.90]
            if extended_capacity_figure
            else [0.02, 0.20, 0.99, 0.935]),
        h_pad=(
            2.1
            if extended_capacity_figure
            else 1.4),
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
    metadata = (
        summary.get('_metadata', {})
        if isinstance(summary, dict)
        else {})
    if (
            manifest is None
            or completed is None
            or summary is None
            or completed.get('status')
            != 'completed'
            or completed.get(
                'experiment_protocol_version')
            != EXPECTED_PROTOCOL
            or manifest.get(
                'experiment_protocol_version')
            != EXPECTED_PROTOCOL
            or int(manifest.get(
                'forecast_periods', -1)) != 288
            or int(manifest.get(
                'periodic_eval_episodes', -1)) != 0
            or bool(manifest.get(
                'save_best_checkpoint', True))
            or manifest.get(
                'reported_checkpoint') != 'final'
            or bool(manifest.get(
                'periodic_heldout_evaluation', True))
            or int(metadata.get(
                'held_out_decision_periods', -1))
            != 144
            or int(metadata.get(
                'workflows_per_decision_period', -1))
            != 30):
        return None
    return manifest, summary


def _collect_capacity_stress_case(
        plots_dir, case_id,
        expected_algo, expected_mode,
        allow_incomplete):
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
        if (
                manifest.get('algo')
                != expected_algo
                or manifest.get('mode')
                != expected_mode
                or manifest.get(
                    'scheduler')
                != 'SUP'):
            raise ValueError(
                'Unexpected capacity-stress '
                'algorithm/mode/scheduler in %s'
                % run_dir)
        seed = int(
            manifest['seed'])
        if seed in found:
            raise ValueError(
                'Duplicate capacity-stress run '
                'for %s seed=%d'
                % (
                    case_id,
                    seed))
        found[seed] = {
            'run_dir': run_dir,
            'manifest': manifest,
            'summary': summary,
        }

    missing = [
        seed for seed in CORE_SEEDS
        if seed not in found]
    extra = [
        seed for seed in found
        if seed not in CORE_SEEDS]
    if (
            (missing or extra)
            and not allow_incomplete):
        raise FileNotFoundError(
            '%s must contain exactly seeds %s; '
            'missing=%s extra=%s'
            % (
                case_id,
                CORE_SEEDS,
                missing,
                extra))
    return {
        seed: found[seed]
        for seed in CORE_SEEDS
        if seed in found}


def _validate_capacity_stress_design(
        plots_dir, fixed_runs,
        full_runs, allow_incomplete):
    design = _read_json(
        Path(plots_dir)
        / 'capacity_stress_design.json')
    if (
            not isinstance(
                design, dict)
            or design.get(
                'runner_version')
            != CAPACITY_STRESS_DESIGN_VERSION):
        raise ValueError(
            'Missing or incompatible integrated '
            'capacity_stress_design.json.')

    shared_seeds = sorted(
        set(fixed_runs)
        .intersection(full_runs))
    required_count = (
        2
        if allow_incomplete
        else len(CORE_SEEDS))
    if len(shared_seeds) < required_count:
        raise ValueError(
            'Capacity-stress analysis requires at least %d paired seed(s); '
            'found %s.'
            % (
                required_count,
                shared_seeds))

    common_keys = [
        'experiment_protocol_version',
        'max_episode_len',
        'num_episodes',
        'num_units',
        'num_cpu',
        'save_rate',
        'checkpoint_rate',
        'fixed_edge_capacity_budget',
        'stress_capacity_target_cv',
        'edge_capacity_ceiling',
        'cloud_capacity',
        'provisioning_horizon_slots',
        'mc_samples',
        'mc_seed',
        'deadline_model',
        'deadline_factor',
        'batch_size',
        'warmup_steps',
        'update_every',
        'actor_lr',
        'critic_lr',
        'policy_delay',
        'gamma',
        'target_tau',
        'grad_clip',
        'epsilon',
        'min_epsilon',
        'exploration_fraction',
        'reward_scale',
        'forecast_periods',
        'periodic_eval_episodes',
        'deep_debug_every',
        'disable_resource_borrowing',
        'disable_reactive_fallback',
        'forecast_input',
        'forecast_input_sha256',
        'forecast_cache',
        'demand_input',
        'demand_input_sha256',
        'trace_input',
        'trace_input_sha256',
        'offloading_learner_implementation',
    ]
    for seed in shared_seeds:
        fixed_manifest = (
            fixed_runs[seed][
                'manifest'])
        full_manifest = (
            full_runs[seed][
                'manifest'])
        mismatches = [
            key for key in common_keys
            if fixed_manifest.get(key)
            != full_manifest.get(key)]
        if mismatches:
            raise ValueError(
                'Unfair capacity-stress pair '
                'for seed=%d; mismatched fields: %s'
                % (
                    seed,
                    ', '.join(
                        mismatches)))
        if (
                fixed_manifest.get(
                    'capacity_input_requirement')
                != 'forecast'):
            raise ValueError(
                'Stress fixed arm must expose '
                'the common forecast for seed=%d.'
                % seed)
        if (
                full_manifest.get(
                    'capacity_input_requirement')
                != 'forecast+mc'):
            raise ValueError(
                'Stress full arm must use '
                'forecast+mc for seed=%d.'
                % seed)

        budget = float(
            full_manifest[
                'fixed_edge_capacity_budget'])
        fixed_mean = float(
            fixed_manifest.get(
                'mapped_mc_mean',
                np.nan))
        fixed_std = float(
            fixed_manifest.get(
                'mapped_mc_std',
                np.nan))
        full_mean = float(
            full_manifest.get(
                'mapped_mc_mean',
                np.nan))
        full_cv = float(
            full_manifest.get(
                'mapped_mc_cv',
                np.nan))
        target_cv = float(
            full_manifest.get(
                'stress_capacity_target_cv',
                np.nan))
        if (
                not np.isclose(
                    fixed_mean,
                    budget,
                    rtol=1e-7,
                    atol=1e-4)
                or abs(fixed_std)
                > 1e-6):
            raise ValueError(
                'Stress fixed arm is not constant '
                'at the common budget for seed=%d.'
                % seed)
        if not np.isclose(
                full_mean,
                budget,
                rtol=1e-7,
                atol=1e-4):
            raise ValueError(
                'Stress Forecast-MC arm does not '
                'preserve the common mean for seed=%d.'
                % seed)
        for field in (
                'mapped_mc_training_mean',
                'mapped_mc_heldout_mean'):
            split_mean = float(
                full_manifest.get(
                    field, np.nan))
            if not np.isclose(
                    split_mean,
                    budget,
                    rtol=1e-7,
                    atol=1e-4):
                raise ValueError(
                    'Stress Forecast-MC %s does not preserve the common '
                    'mean for seed=%d.'
                    % (field, seed))
        if (
                target_cv > 0.0
                and (
                    full_cv
                    < 0.90 * target_cv
                    or full_cv
                    > 1.10 * target_cv)):
            raise ValueError(
                'Stress Forecast-MC CV does not '
                'match the disclosed target for seed=%d.'
                % seed)

    reference = (
        full_runs[
            shared_seeds[0]][
                'manifest'])
    across_seed_keys = (
        common_keys + [
            'provisioning_cache',
            'mapped_mc_mean',
            'mapped_mc_std',
            'mapped_mc_cv',
            'mapped_mc_training_mean',
            'mapped_mc_heldout_mean',
            'realized_demand_mean',
            'realized_demand_std',
            'forecast_actual_correlation',
            'forecast_mae',
        ])
    for seed in shared_seeds:
        manifest = (
            full_runs[seed][
                'manifest'])
        mismatches = [
            key for key in
            across_seed_keys
            if manifest.get(key)
            != reference.get(key)]
        if mismatches:
            raise ValueError(
                'Capacity-stress full-arm design '
                'differs across seeds; seed=%d: %s'
                % (
                    seed,
                    ', '.join(
                        mismatches)))

    if not np.isclose(
            float(design.get(
                'common_mean_edge_capacity',
                np.nan)),
            float(reference[
                'fixed_edge_capacity_budget']),
            rtol=1e-8,
            atol=1e-6):
        raise ValueError(
            'Stress design and run manifests '
            'use different capacity budgets.')
    if not np.isclose(
            float(design.get(
                'stress_capacity_target_cv',
                np.nan)),
            float(reference[
                'stress_capacity_target_cv']),
            rtol=1e-8,
            atol=1e-8):
        raise ValueError(
            'Stress design and run manifests '
            'use different target CV values.')
    return (
        shared_seeds,
        reference,
        design)


def _paired_t_payload(values):
    values = np.asarray(
        values,
        dtype=np.float64)
    stats_payload = _stats(
        values)
    mean = float(
        stats_payload['mean'])
    sd = float(
        stats_payload['sd'])
    n = int(
        stats_payload['n'])
    if sd <= 0.0:
        if abs(mean) <= 1e-15:
            return (
                0.0, 1.0,
                np.nan,
                stats_payload)
        return (
            math.copysign(
                np.inf, mean),
            0.0,
            np.nan,
            stats_payload)
    t_value = (
        mean
        / (
            sd
            / math.sqrt(
                float(n))))
    p_value = (
        float(
            2.0
            * scipy_stats.t.sf(
                abs(t_value),
                df=n - 1))
        if scipy_stats is not None
        else np.nan)
    return (
        float(t_value),
        p_value,
        float(mean / sd),
        stats_payload)


def _build_capacity_stress_tables(
        fixed_runs, full_runs,
        shared_seeds):
    seed_rows = []
    favorable_rows = []
    summary_rows = []
    favorable_summary_rows = []
    for (
            metric, metric_label,
            unit, scale) in (
                PAIRED_HELD_OUT_METRICS):
        fixed_values = []
        full_values = []
        heldout_counts = []
        for seed in shared_seeds:
            fixed_payload = (
                _summary_metric_payload(
                    fixed_runs[seed][
                        'summary'],
                    metric,
                    fixed_runs[seed][
                        'run_dir']))
            full_payload = (
                _summary_metric_payload(
                    full_runs[seed][
                        'summary'],
                    metric,
                    full_runs[seed][
                        'run_dir']))
            if int(
                    fixed_payload['count']
                    ) != int(
                        full_payload[
                            'count']):
                raise ValueError(
                    'Unequal held-out counts '
                    'for stress metric=%s seed=%d.'
                    % (
                        metric,
                        seed))
            fixed_values.append(
                float(
                    fixed_payload['mean'])
                * float(scale))
            full_values.append(
                float(
                    full_payload['mean'])
                * float(scale))
            heldout_counts.append(
                int(
                    fixed_payload[
                        'count']))

        fixed_values = np.asarray(
            fixed_values,
            dtype=np.float64)
        full_values = np.asarray(
            full_values,
            dtype=np.float64)
        differences = (
            full_values
            - fixed_values)
        lower_is_better = (
            metric
            in LOWER_IS_BETTER_METRICS)
        favorable = (
            (
                fixed_values
                - full_values)
            if lower_is_better
            else (
                full_values
                - fixed_values))
        favorable_percent = (
            favorable
            / np.maximum(
                np.abs(
                    fixed_values),
                1e-12)
            * 100.0)

        (
            paired_t,
            p_value,
            cohens_dz,
            difference_stats) = (
                _paired_t_payload(
                    differences))
        (
            _,
            favorable_p,
            favorable_dz,
            favorable_stats) = (
                _paired_t_payload(
                    favorable_percent))

        if (
                difference_stats[
                    'ci95_low']
                <= 0.0
                <= difference_stats[
                    'ci95_high']):
            interpretation = (
                'unresolved_at_95pct')
        elif (
                (
                    lower_is_better
                    and difference_stats[
                        'ci95_high']
                    < 0.0)
                or (
                    not lower_is_better
                    and difference_stats[
                        'ci95_low']
                    > 0.0)):
            interpretation = (
                'forecast_mc_favored')
        else:
            interpretation = (
                'fixed_capacity_favored')

        for index, seed in enumerate(
                shared_seeds):
            seed_rows.append({
                'metric': metric,
                'metric_label':
                    metric_label,
                'unit': unit,
                'seed': int(seed),
                'fixed_value':
                    float(
                        fixed_values[
                            index]),
                'forecast_mc_value':
                    float(
                        full_values[
                            index]),
                'paired_difference':
                    float(
                        differences[
                            index]),
                'difference_definition':
                    'forecast_mc_minus_fixed',
                'heldout_count':
                    int(
                        heldout_counts[
                            index]),
            })
            favorable_rows.append({
                'metric': metric,
                'metric_label':
                    metric_label,
                'unit': unit,
                'seed': int(seed),
                'paired_favorable_change_percent':
                    float(
                        favorable_percent[
                            index]),
                'favorable_definition':
                    'positive_favors_forecast_mc',
            })

        summary_rows.append({
            'metric': metric,
            'metric_label':
                metric_label,
            'unit': unit,
            'n_pairs':
                len(shared_seeds),
            'fixed_mean':
                float(
                    np.mean(
                        fixed_values)),
            'forecast_mc_mean':
                float(
                    np.mean(
                        full_values)),
            'mean_difference':
                difference_stats['mean'],
            'sd_difference':
                difference_stats['sd'],
            'ci95_low_difference':
                difference_stats[
                    'ci95_low'],
            'ci95_high_difference':
                difference_stats[
                    'ci95_high'],
            'paired_t': paired_t,
            'p_value': p_value,
            'cohens_dz':
                cohens_dz,
            'difference_definition':
                'forecast_mc_minus_fixed',
            'interpretation':
                interpretation,
        })
        favorable_summary_rows.append({
            'metric': metric,
            'metric_label':
                metric_label,
            'unit': unit,
            'n_pairs':
                len(shared_seeds),
            'mean_favorable_change_percent':
                favorable_stats['mean'],
            'sd_favorable_change_percent':
                favorable_stats['sd'],
            'ci95_low_favorable_change_percent':
                favorable_stats[
                    'ci95_low'],
            'ci95_high_favorable_change_percent':
                favorable_stats[
                    'ci95_high'],
            'p_value': favorable_p,
            'cohens_dz':
                favorable_dz,
            'favorable_definition':
                'positive_favors_forecast_mc',
        })

    seed_frame = pd.DataFrame(
        seed_rows)
    paired_summary = pd.DataFrame(
        summary_rows)
    favorable_seed = pd.DataFrame(
        favorable_rows)
    favorable_summary = pd.DataFrame(
        favorable_summary_rows)
    paired_summary[
        'holm_p_value'] = (
            _holm_adjust(
                paired_summary[
                    'p_value']
                .to_numpy(
                    dtype=np.float64)))
    favorable_summary[
        'holm_p_value'] = (
            _holm_adjust(
                favorable_summary[
                    'p_value']
                .to_numpy(
                    dtype=np.float64)))
    return {
        'seed_metrics':
            seed_frame,
        'paired_summary':
            paired_summary,
        'favorable_seed':
            favorable_seed,
        'favorable_summary':
            favorable_summary,
    }


def _project_stress_capacity_mean(
        values, target_mean,
        lower, upper):
    mapped = np.clip(
        np.asarray(
            values,
            dtype=np.float64),
        float(lower),
        float(upper))
    tolerance = (
        1e-10
        * max(
            abs(float(target_mean)),
            1.0))
    for _ in range(64):
        error = (
            float(target_mean)
            - float(
                np.mean(mapped)))
        if abs(error) <= tolerance:
            return mapped
        free = (
            mapped
            < float(upper)
            - tolerance
            if error > 0.0
            else mapped
            > float(lower)
            + tolerance)
        count = int(
            np.sum(free))
        if count == 0:
            break
        mapped[free] += (
            error
            * mapped.size
            / float(count))
        mapped = np.clip(
            mapped,
            float(lower),
            float(upper))
    if not np.isclose(
            float(
                np.mean(mapped)),
            float(target_mean),
            rtol=1e-8,
            atol=1e-7):
        raise ValueError(
            'Cannot reconstruct exact-mean '
            'stress capacity profile.')
    return mapped


def _map_stress_capacity(
        raw_values, target_mean,
        ceiling, target_cv):
    values = np.asarray(
        raw_values,
        dtype=np.float64)
    if (
            values.ndim != 1
            or values.size < 2
            or not np.all(
                np.isfinite(values))):
        raise ValueError(
            'Invalid MC provisioning cache.')
    values = np.maximum(
        values, 1e-6)
    raw_mean = float(
        np.mean(values))
    if float(target_cv) > 0.0:
        raw_std = float(
            np.std(
                values, ddof=0))
        if raw_std <= 1e-12:
            raise ValueError(
                'Positive stress target CV '
                'requires a non-constant MC profile.')
        mapped = (
            float(target_mean)
            + (
                values - raw_mean)
            / raw_std
            * (
                float(target_mean)
                * float(target_cv)))
    else:
        mapped = values * (
            float(target_mean)
            / raw_mean)
    return _project_stress_capacity_mean(
        mapped,
        target_mean,
        1.0,
        ceiling)


def _map_stress_capacity_by_protocol_split(
        raw_values, target_mean,
        ceiling, target_cv):
    """Reconstruct the train-time exact-mean mapping for both halves."""
    values = np.asarray(
        raw_values,
        dtype=np.float64)
    split = values.size // 2
    if split < 1 or split >= values.size:
        raise ValueError(
            'Stress capacity profile requires two non-empty halves.')
    return np.concatenate([
        _map_stress_capacity(
            values[:split],
            target_mean,
            ceiling,
            target_cv),
        _map_stress_capacity(
            values[split:],
            target_mean,
            ceiling,
            target_cv),
    ])


def _resolve_capacity_cache(
        plots_dir, manifest):
    raw_path = manifest.get(
        'provisioning_cache')
    if not raw_path:
        raise ValueError(
            'Stress full-arm manifest '
            'does not name a provisioning cache.')
    candidates = [
        Path(raw_path),
        Path(plots_dir)
        / '_shared_capacity_inputs'
        / Path(raw_path).name,
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        'Provisioning cache not found: %s'
        % raw_path)


def _capacity_stress_profile(
        plots_dir, manifest):
    cache_path = (
        _resolve_capacity_cache(
            plots_dir,
            manifest))
    with np.load(
            cache_path) as cached:
        if 'provisioning' not in (
                cached.files):
            raise ValueError(
                'Missing provisioning array '
                'in %s' % cache_path)
        raw_values = np.asarray(
            cached['provisioning'],
            dtype=np.float64)
    budget = float(
        manifest[
            'fixed_edge_capacity_budget'])
    ceiling = float(
        manifest[
            'edge_capacity_ceiling'])
    target_cv = float(
        manifest[
            'stress_capacity_target_cv'])
    mapped = _map_stress_capacity_by_protocol_split(
        raw_values,
        budget,
        ceiling,
        target_cv)
    observed_mean = float(
        np.mean(mapped))
    observed_std = float(
        np.std(
            mapped, ddof=0))
    observed_cv = (
        observed_std
        / max(
            abs(observed_mean),
            1e-12))
    if not np.isclose(
            observed_mean,
            float(
                manifest[
                    'mapped_mc_mean']),
            rtol=1e-7,
            atol=1e-4):
        raise ValueError(
            'Reconstructed stress capacity '
            'does not match the run manifest.')
    split = len(mapped) // 2
    heldout = mapped[split:]
    heldout_mean = float(
        np.mean(heldout))
    if not np.isclose(
            heldout_mean,
            float(
                manifest[
                    'mapped_mc_heldout_mean']),
            rtol=1e-7,
            atol=1e-4):
        raise ValueError(
            'Reconstructed held-out stress capacity does not match the '
            'run manifest.')
    return pd.DataFrame({
        'held_out_period':
            np.arange(
                1,
                len(heldout) + 1),
        'fixed_capacity':
            np.full(
                len(heldout),
                budget),
        'forecast_mc_capacity':
            heldout,
        'full_sequence_fixed_mean':
            np.full(
                len(heldout),
                budget),
        'full_sequence_forecast_mc_mean':
            np.full(
                len(heldout),
                observed_mean),
        'heldout_forecast_mc_mean':
            np.full(
                len(heldout),
                heldout_mean),
        'full_sequence_forecast_mc_std':
            np.full(
                len(heldout),
                observed_std),
        'full_sequence_forecast_mc_cv':
            np.full(
                len(heldout),
                observed_cv),
        'stress_capacity_target_cv':
            np.full(
                len(heldout),
                target_cv),
    })


def _collect_capacity_stress_bundle(
        plots_dir, allow_incomplete):
    fixed_runs = (
        _collect_capacity_stress_case(
            plots_dir,
            STRESS_FIXED_CASE,
            'PRED_MADDPG',
            'pure',
            allow_incomplete))
    full_runs = (
        _collect_capacity_stress_case(
            plots_dir,
            STRESS_FULL_CASE,
            'MADDPG',
            'full',
            allow_incomplete))
    (
        shared_seeds,
        reference,
        design) = (
            _validate_capacity_stress_design(
                plots_dir,
                fixed_runs,
                full_runs,
                allow_incomplete))
    tables = (
        _build_capacity_stress_tables(
            fixed_runs,
            full_runs,
            shared_seeds))
    tables[
        'capacity_profile'] = (
            _capacity_stress_profile(
                plots_dir,
                reference))
    tables['design'] = design
    tables['paired_seeds'] = (
        shared_seeds)
    return tables


def _plot_integrated_stress_capacity(
        axis, frame):
    x = frame[
        'held_out_period']
    axis.plot(
        x,
        frame[
            'fixed_capacity'],
        color='#7F8C8D',
        linestyle='--',
        linewidth=3.0,
        label=(
            'Forecast-visible '
            'fixed capacity'))
    axis.plot(
        x,
        frame[
            'forecast_mc_capacity'],
        color='#E64B35',
        linewidth=2.6,
        label=(
            'Forecast-MC '
            'redistribution'))
    axis.set_title(
        'Stress: held-out capacity profiles',
        fontweight='bold',
        pad=10)
    axis.set_xlabel(
        'Held-out provisioning period')
    axis.set_ylabel(
        'Edge capacity')
    axis.legend(
        loc='best',
        frameon=True,
        fontsize=LEGEND_FONTSIZE)
    axis.text(
        -0.12, 1.04,
        '(e)',
        transform=axis.transAxes,
        fontsize=16,
        fontweight='bold',
        va='bottom',
        ha='left')


def _plot_integrated_stress_effect(
        axis, summary):
    ordered = (
        summary.set_index(
            'metric')
        .loc[[
            item[0]
            for item in
            PAIRED_HELD_OUT_METRICS]]
        .reset_index())
    means = ordered[
        'mean_favorable_change_percent'
    ].to_numpy(
        dtype=np.float64)
    lows = ordered[
        'ci95_low_favorable_change_percent'
    ].to_numpy(
        dtype=np.float64)
    highs = ordered[
        'ci95_high_favorable_change_percent'
    ].to_numpy(
        dtype=np.float64)
    positions = np.arange(
        len(ordered))
    for (
            position, mean,
            low, high) in zip(
                positions,
                means,
                lows,
                highs):
        axis.errorbar(
            mean,
            position,
            xerr=[
                [mean - low],
                [high - mean],
            ],
            fmt='o',
            color=(
                '#E64B35'
                if mean >= 0.0
                else '#7F8C8D'),
            markeredgecolor='#222222',
            markeredgewidth=0.9,
            markersize=8.5,
            capsize=5,
            elinewidth=2.0,
            zorder=3)
    axis.axvline(
        0.0,
        color='#222222',
        linestyle='--',
        linewidth=1.5)
    axis.set_yticks(
        positions)
    axis.set_yticklabels(
        ordered[
            'metric_label'])
    axis.invert_yaxis()
    axis.set_title(
        'Stress: paired held-out effect',
        fontweight='bold',
        pad=10)
    axis.set_xlabel(
        'Favorable change of Forecast-MC vs. fixed (%)')
    axis.grid(
        True,
        axis='x',
        alpha=0.22)
    axis.text(
        -0.12, 1.04,
        '(f)',
        transform=axis.transAxes,
        fontsize=16,
        fontweight='bold',
        va='bottom',
        ha='left')


def _summary_metric_payload(
        summary, metric, run_dir):
    """Return an unambiguous held-out metric payload.

    `tardiness_penalty` must be written explicitly by the evaluator.
    The legacy key `tardiness` is intentionally not accepted because it may
    represent raw tardiness time rather than reward-side penalty cost.
    """
    metadata = (
        summary.get('_metadata', {})
        if isinstance(summary, dict)
        else {})
    if (
            int(metadata.get(
                'held_out_decision_periods', -1))
            != 144
            or int(metadata.get(
                'workflows_per_decision_period', -1))
            != 30):
        raise ValueError(
            'Held-out summary in %s does not use the protocol-v45 '
            'one-workflow-batch-per-period evaluation (144 periods, '
            '30 workflows per period).'
            % run_dir)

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
                ],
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
            (
                expected_algo,
                expected_mode,
                expected_no_borrowing,
                expected_no_fallback) = (
                    CASE_EXPECTED_CONFIG[
                        case_id])
            if (
                    manifest.get('algo')
                    != expected_algo
                    or manifest.get('mode')
                    != expected_mode
                    or manifest.get(
                        'scheduler')
                    != 'SUP'
                    or bool(manifest.get(
                        'disable_resource_borrowing',
                        False))
                    != expected_no_borrowing
                    or bool(manifest.get(
                        'disable_reactive_fallback',
                        False))
                    != expected_no_fallback):
                raise ValueError(
                    'Final evaluation directory %s contains '
                    'the wrong algorithm/intervention for %s.'
                    % (
                        run_dir,
                        case_id))
            seed = int(manifest['seed'])
            if seed in found:
                raise ValueError(
                    'Duplicate final evaluation for '
                    '%s seed=%d.'
                    % (
                        case_id,
                        seed))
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
                'algo':
                    manifest.get('algo'),
                'mode':
                    manifest.get('mode'),
                'offloading_learner_implementation':
                    manifest.get(
                        'offloading_learner_implementation'),
                'capacity_input_requirement':
                    manifest.get(
                        'capacity_input_requirement'),
                'forecast_input':
                    manifest.get(
                        'forecast_input'),
                'forecast_input_sha256':
                    manifest.get(
                        'forecast_input_sha256'),
                'forecast_cache':
                    manifest.get(
                        'forecast_cache'),
                'demand_input':
                    manifest.get(
                        'demand_input'),
                'demand_input_sha256':
                    manifest.get(
                        'demand_input_sha256'),
                'trace_input':
                    manifest.get(
                        'trace_input'),
                'trace_input_sha256':
                    manifest.get(
                        'trace_input_sha256'),
                'fixed_edge_capacity_budget':
                    manifest.get(
                        'fixed_edge_capacity_budget'),
                'mapped_mc_mean':
                    manifest.get(
                        'mapped_mc_mean'),
                'mapped_mc_std':
                    manifest.get(
                        'mapped_mc_std'),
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
        == 'complete_maddpg_full_sup']
    rows = []

    comparison_cases = [
        case_id for case_id in CORE_CASES
        if case_id
        != 'complete_maddpg_full_sup']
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


def paired_complete_vs_fixed(
        seed_frame):
    comparison_cases = [
        PAIRED_COMPLETE_CASE,
        PAIRED_FIXED_CASE,
    ]
    selected = seed_frame[
        seed_frame['case_id']
        .isin(comparison_cases)].copy()

    for case_id in comparison_cases:
        case_rows = selected[
            selected['case_id']
            == case_id]
        duplicates = case_rows.duplicated(
            subset=['seed'],
            keep=False)
        if bool(duplicates.any()):
            raise ValueError(
                'Duplicate seed rows in paired '
                'comparison for %s: %s'
                % (
                    case_id,
                    case_rows.loc[
                        duplicates,
                        ['seed', 'run_dir']]
                    .to_dict('records')))
        actual_seeds = {
            int(seed)
            for seed in case_rows[
                'seed'].tolist()}
        expected_seeds = set(
            CORE_SEEDS)
        if actual_seeds != expected_seeds:
            raise ValueError(
                'Paired complete-versus-fixed '
                'analysis requires the exact '
                'five-seed set for %s; '
                'missing=%s extra=%s'
                % (
                    case_id,
                    sorted(
                        expected_seeds
                        - actual_seeds),
                    sorted(
                        actual_seeds
                        - expected_seeds)))

    complete = selected[
        selected['case_id']
        == PAIRED_COMPLETE_CASE]
    fixed = selected[
        selected['case_id']
        == PAIRED_FIXED_CASE]
    paired = complete.merge(
        fixed,
        on='seed',
        how='inner',
        suffixes=(
            '_complete',
            '_fixed'),
        validate='one_to_one')
    paired = paired.sort_values(
        'seed').reset_index(drop=True)

    if not bool(
            (
                paired['algo_complete']
                == 'MADDPG').all()):
        raise ValueError(
            'The complete paired arm must use MADDPG.')
    if not bool(
            (
                paired['algo_fixed']
                == 'PRED_MADDPG').all()):
        raise ValueError(
            'The fixed paired arm must use forecast-visible PRED_MADDPG.')
    if not bool(
            (
                paired[
                    'capacity_input_requirement_complete']
                == 'forecast+mc').all()):
        raise ValueError(
            'The complete paired arm must use forecast+mc inputs.')
    if not bool(
            (
                paired[
                    'capacity_input_requirement_fixed']
                == 'forecast').all()):
        raise ValueError(
            'The fixed paired arm must expose the common forecast.')
    for seed_row in paired.to_dict(
            orient='records'):
        if (
                seed_row[
                    'forecast_input_complete']
                != seed_row[
                    'forecast_input_fixed']
                or seed_row[
                    'forecast_input_sha256_complete']
                != seed_row[
                    'forecast_input_sha256_fixed']
                or seed_row[
                    'forecast_cache_complete']
                != seed_row[
                    'forecast_cache_fixed']):
            raise ValueError(
                'Complete and fixed arms do not reuse the same forecast '
                'input/cache for seed=%d.'
                % int(seed_row['seed']))
        if (
                seed_row[
                    'trace_input_complete']
                != seed_row[
                    'trace_input_fixed']
                or seed_row[
                    'trace_input_sha256_complete']
                != seed_row[
                    'trace_input_sha256_fixed']):
            raise ValueError(
                'Complete and fixed arms do not reuse the same aggregate '
                'workflow trace for seed=%d.'
                % int(seed_row['seed']))
        if (
                seed_row[
                    'demand_input_complete']
                != seed_row[
                    'demand_input_fixed']
                or seed_row[
                    'demand_input_sha256_complete']
                != seed_row[
                    'demand_input_sha256_fixed']):
            raise ValueError(
                'Complete and fixed arms do not reuse the same aligned '
                'realized-demand input for seed=%d.'
                % int(seed_row['seed']))
        if not np.isclose(
                float(seed_row[
                    'fixed_edge_capacity_budget_complete']),
                float(seed_row[
                    'fixed_edge_capacity_budget_fixed']),
                rtol=1e-8, atol=1e-6):
            raise ValueError(
                'Complete and fixed arms use unequal nominal mean-capacity '
                'budgets for seed=%d.'
                % int(seed_row['seed']))
        complete_learner = seed_row.get(
            'offloading_learner_implementation_complete')
        fixed_learner = seed_row.get(
            'offloading_learner_implementation_fixed')
        if pd.isna(complete_learner):
            complete_learner = (
                'MADDPGAgentTrainer')
        if pd.isna(fixed_learner):
            fixed_learner = (
                'MADDPGAgentTrainer')
        if complete_learner != fixed_learner:
            raise ValueError(
                'Complete and fixed arms use different offloading learner '
                'implementations for seed=%d.'
                % int(seed_row['seed']))

    seed_rows = []
    summary_rows = []
    for metric, metric_label, unit, _ in (
            PAIRED_HELD_OUT_METRICS):
        complete_values = pd.to_numeric(
            paired[
                '%s_complete'
                % metric],
            errors='coerce'
        ).to_numpy(dtype=np.float64)
        fixed_values = pd.to_numeric(
            paired[
                '%s_fixed'
                % metric],
            errors='coerce'
        ).to_numpy(dtype=np.float64)
        differences = (
            complete_values
            - fixed_values)
        if (
                not np.all(
                    np.isfinite(
                        complete_values))
                or not np.all(
                    np.isfinite(
                        fixed_values))
                or not np.all(
                    np.isfinite(
                        differences))):
            raise ValueError(
                'Non-finite paired values for %s'
                % metric)

        difference_stats = _stats(
            differences)
        if difference_stats['n'] != len(
                CORE_SEEDS):
            raise ValueError(
                'Paired %s comparison uses n=%d, '
                'expected n=%d'
                % (
                    metric,
                    difference_stats['n'],
                    len(CORE_SEEDS)))

        difference_sd = float(
            difference_stats['sd'])
        difference_mean = float(
            difference_stats['mean'])
        if difference_sd <= 0.0:
            if abs(difference_mean) <= 1e-15:
                paired_t = 0.0
                p_value = 1.0
            else:
                paired_t = math.copysign(
                    np.inf,
                    difference_mean)
                p_value = 0.0
            cohens_dz = np.nan
        else:
            paired_t = (
                difference_mean
                / (
                    difference_sd
                    / math.sqrt(
                        float(
                            len(
                                differences)))))
            if scipy_stats is not None:
                p_value = float(
                    2.0
                    * scipy_stats.t.sf(
                        abs(paired_t),
                        df=(
                            len(
                                differences)
                            - 1)))
            else:
                p_value = np.nan
            cohens_dz = (
                difference_mean
                / difference_sd)

        ci_low = float(
            difference_stats[
                'ci95_low'])
        ci_high = float(
            difference_stats[
                'ci95_high'])
        lower_is_better = (
            metric
            in LOWER_IS_BETTER_METRICS)
        if ci_low <= 0.0 <= ci_high:
            interpretation = (
                'unresolved_at_95pct')
        elif (
                (
                    lower_is_better
                    and ci_high < 0.0)
                or (
                    not lower_is_better
                    and ci_low > 0.0)):
            interpretation = (
                'complete_framework_favored')
        else:
            interpretation = (
                'fixed_capacity_favored')

        for row_index, seed in enumerate(
                paired['seed'].tolist()):
            seed_rows.append({
                'metric': metric,
                'metric_label':
                    metric_label,
                'unit': unit,
                'seed': int(seed),
                'complete_case':
                    PAIRED_COMPLETE_CASE,
                'complete_label':
                    CASE_LABELS[
                        PAIRED_COMPLETE_CASE],
                'complete_value':
                    float(
                        complete_values[
                            row_index]),
                'fixed_case':
                    PAIRED_FIXED_CASE,
                'fixed_label':
                    CASE_LABELS[
                        PAIRED_FIXED_CASE],
                'fixed_value':
                    float(
                        fixed_values[
                            row_index]),
                'paired_difference':
                    float(
                        differences[
                            row_index]),
                'difference_definition':
                    'complete_minus_fixed',
                'favorable_direction':
                    (
                        'negative'
                        if lower_is_better
                        else 'positive'),
            })

        summary_rows.append({
            'metric': metric,
            'metric_label':
                metric_label,
            'unit': unit,
            'complete_case':
                PAIRED_COMPLETE_CASE,
            'complete_label':
                CASE_LABELS[
                    PAIRED_COMPLETE_CASE],
            'fixed_case':
                PAIRED_FIXED_CASE,
            'fixed_label':
                CASE_LABELS[
                    PAIRED_FIXED_CASE],
            'n_pairs':
                len(differences),
            'complete_mean':
                float(
                    np.mean(
                        complete_values)),
            'fixed_mean':
                float(
                    np.mean(
                        fixed_values)),
            'mean_difference':
                difference_mean,
            'sd_difference':
                difference_sd,
            'ci95_low_difference':
                ci_low,
            'ci95_high_difference':
                ci_high,
            'paired_t':
                float(paired_t),
            'p_value':
                float(p_value),
            'cohens_dz':
                float(cohens_dz),
            'difference_definition':
                'complete_minus_fixed',
            'favorable_direction':
                (
                    'negative'
                    if lower_is_better
                    else 'positive'),
            'interpretation':
                interpretation,
        })

    seed_frame_out = pd.DataFrame(
        seed_rows)
    summary_frame = pd.DataFrame(
        summary_rows)
    summary_frame[
        'holm_p_value'] = _holm_adjust(
            summary_frame[
                'p_value'].to_numpy(
                    dtype=np.float64))
    return (
        seed_frame_out,
        summary_frame)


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


def _validated_manifest_number(
        manifest, field, expected,
        run_dir, integer=False):
    if field not in manifest:
        raise ValueError(
            'Missing manifest field %s in %s'
            % (field, run_dir))
    try:
        actual = (
            int(manifest[field])
            if integer
            else float(manifest[field]))
    except (TypeError, ValueError):
        raise ValueError(
            'Non-numeric manifest field %s=%r in %s'
            % (
                field,
                manifest.get(field),
                run_dir))
    expected_value = (
        int(expected)
        if integer
        else float(expected))
    matches = (
        actual == expected_value
        if integer
        else math.isclose(
            actual,
            expected_value,
            rel_tol=0.0,
            abs_tol=1e-12))
    if not matches:
        raise ValueError(
            'Sensitivity setting mismatch in %s: '
            '%s=%r, expected %r'
            % (
                run_dir,
                field,
                actual,
                expected_value))
    return actual


def _validate_sensitivity_manifest(
        kind, value, case_id,
        manifest, run_dir):
    manifest_case = manifest.get(
        'case_id')
    if (
            manifest_case is not None
            and str(manifest_case)
            != case_id):
        raise ValueError(
            'Sensitivity case mismatch in %s: '
            'case_id=%r, expected %r'
            % (
                run_dir,
                manifest_case,
                case_id))

    expected_deadline = (
        value
        if kind == 'deadline'
        else NOMINAL_DEADLINE_FACTOR)
    expected_mc = (
        NOMINAL_MC_SAMPLES
        if kind == 'deadline'
        else value)
    deadline_factor = (
        _validated_manifest_number(
            manifest,
            'deadline_factor',
            expected_deadline,
            run_dir,
            integer=False))
    mc_samples = (
        _validated_manifest_number(
            manifest,
            'mc_samples',
            expected_mc,
            run_dir,
            integer=True))
    load_dir = str(
        manifest.get(
            'load_dir', ''))
    normalized_load_dir = (
        load_dir.replace(
            '\\', '/')
        .rstrip('/'))
    if (
            not normalized_load_dir
            or normalized_load_dir.endswith(
                '/best_model')
            or not normalized_load_dir.endswith(
                '/model')):
        raise ValueError(
            'Sensitivity run %s did not restore the final complete-MADDPG '
            'checkpoint: load_dir=%r.'
            % (
                run_dir,
                load_dir))
    return deadline_factor, mc_samples


def _validate_sensitivity_seed_frame(
        frame, kind, values):
    expected_pairs = {
        (float(value), int(seed))
        for value in values
        for seed in CORE_SEEDS}
    actual_pairs = {
        (
            float(row.setting),
            int(row.seed))
        for row in frame[
            ['setting', 'seed']]
        .itertuples(index=False)}
    if (
            len(frame)
            != len(expected_pairs)
            or actual_pairs
            != expected_pairs):
        missing = sorted(
            expected_pairs
            - actual_pairs)
        extra = sorted(
            actual_pairs
            - expected_pairs)
        raise ValueError(
            '%s sensitivity data are not an exact '
            '%d-setting x %d-seed grid; '
            'missing=%s extra=%s rows=%d'
            % (
                kind,
                len(values),
                len(CORE_SEEDS),
                missing,
                extra,
                len(frame)))

    duplicates = frame.duplicated(
        subset=[
            'sensitivity_type',
            'setting',
            'seed'],
        keep=False)
    if bool(duplicates.any()):
        raise ValueError(
            'Duplicate sensitivity setting/seed rows: %s'
            % frame.loc[
                duplicates,
                [
                    'sensitivity_type',
                    'setting',
                    'seed',
                    'run_dir']]
            .to_dict('records'))

    for metric in SENSITIVITY_METRICS:
        values_array = pd.to_numeric(
            frame[metric],
            errors='coerce'
        ).to_numpy(dtype=np.float64)
        if not np.all(
                np.isfinite(
                    values_array)):
            raise ValueError(
                'Non-finite %s values in %s '
                'sensitivity seed-level data'
                % (metric, kind))

    for field in [
            'trace_input_sha256',
            'forecast_input_sha256',
            'demand_input_sha256']:
        values_set = {
            str(value)
            for value in frame[
                field].tolist()
            if pd.notna(value)}
        if len(values_set) != 1:
            raise ValueError(
                '%s sensitivity runs do not share exactly one %s.'
                % (
                    kind,
                    field))

    return frame.sort_values(
        ['setting', 'seed']
    ).reset_index(drop=True)


def collect_sensitivity(
        plots_dir, kind, values,
        allow_incomplete):
    if kind not in SENSITIVITY_SETTINGS:
        raise ValueError(
            'Unknown sensitivity kind: %s'
            % kind)
    expected_values = (
        SENSITIVITY_SETTINGS[kind])
    if [
            float(value)
            for value in values] != [
            float(value)
            for value in expected_values]:
        raise ValueError(
            'Unexpected %s sensitivity grid: %s; '
            'expected %s'
            % (
                kind,
                list(values),
                expected_values))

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
            seed = int(
                manifest['seed'])
            directory_seed = _seed_from_name(
                run_dir.name)
            if (
                    directory_seed is not None
                    and directory_seed != seed):
                raise ValueError(
                    'Sensitivity seed mismatch in %s: '
                    'directory seed=%d, manifest seed=%d'
                    % (
                        run_dir,
                        directory_seed,
                        seed))
            if seed not in CORE_SEEDS:
                raise ValueError(
                    'Unexpected sensitivity seed=%d '
                    'in %s; expected one of %s'
                    % (
                        seed,
                        run_dir,
                        CORE_SEEDS))
            if seed in found:
                raise ValueError(
                    'Duplicate completed sensitivity '
                    'runs for %s seed=%d: %s and %s'
                    % (
                        case_id,
                        seed,
                        found[seed][0],
                        run_dir))
            deadline_factor, mc_samples = (
                _validate_sensitivity_manifest(
                    kind,
                    value,
                    case_id,
                    manifest,
                    run_dir))
            found[seed] = (
                run_dir,
                manifest,
                summary,
                deadline_factor,
                mc_samples)

        missing = [
            seed for seed in CORE_SEEDS
            if seed not in found]
        if missing:
            raise FileNotFoundError(
                'Sensitivity figures require all '
                'five independent seeds. Missing '
                '%s sensitivity case=%s seeds=%s. '
                '--allow-incomplete does not apply '
                'to Fig. 18 or Fig. 19.'
                % (
                    kind,
                    value,
                    missing))

        for seed in CORE_SEEDS:
            (
                run_dir,
                manifest,
                summary,
                deadline_factor,
                mc_samples) = (
                found[seed])
            row = {
                'sensitivity_type': kind,
                'setting': value,
                'case_id': case_id,
                'seed': seed,
                'run_dir': str(run_dir),
                'protocol':
                    manifest.get(
                        'experiment_protocol_version'),
                'manifest_deadline_factor':
                    deadline_factor,
                'manifest_mc_samples':
                    mc_samples,
                'trace_input_sha256':
                    manifest.get(
                        'trace_input_sha256'),
                'forecast_input_sha256':
                    manifest.get(
                        'forecast_input_sha256'),
                'demand_input_sha256':
                    manifest.get(
                        'demand_input_sha256'),
                'checkpoint_source':
                    manifest.get(
                        'load_dir'),
                'evaluation_summary_path':
                    str(
                        run_dir
                        / 'evaluation_summary.json'),
            }
            metric_counts = []
            for metric, _, _, scale in (
                    FINAL_METRICS):
                if metric == (
                        'degradation_rate'):
                    continue
                payload = _summary_metric_payload(
                    summary, metric, run_dir)
                if payload is None:
                    raise ValueError(
                        'Missing held-out %s in %s. '
                        'Sensitivity figures require '
                        'all five reported metrics.'
                        % (
                            metric,
                            run_dir))
                metric_counts.append(
                    int(payload['count']))
                row[metric] = (
                    float(payload['mean'])
                    * scale
                )
                row[
                    '%s_count'
                    % metric] = int(
                        payload['count'])
            if len(set(metric_counts)) != 1:
                raise ValueError(
                    'Inconsistent held-out metric '
                    'counts in %s: %s'
                    % (
                        run_dir,
                        metric_counts))
            row['evaluation_count'] = (
                metric_counts[0])
            rows.append(row)
    return _validate_sensitivity_seed_frame(
        pd.DataFrame(rows),
        kind,
        values)


def summarize_sensitivity(frame):
    rows = []
    for (
            sensitivity_type,
            setting), group in frame.groupby(
                ['sensitivity_type', 'setting']):
        for metric in SENSITIVITY_METRICS:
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


def _validate_sensitivity_summary(
        summary_frame, kind):
    settings = (
        SENSITIVITY_SETTINGS[kind])
    plotted_metrics = list(SENSITIVITY_METRICS)
    expected_pairs = {
        (metric, float(setting))
        for metric in plotted_metrics
        for setting in settings}
    actual_pairs = {
        (
            str(row.metric),
            float(row.setting))
        for row in summary_frame[
            ['metric', 'setting']]
        .itertuples(index=False)
        if str(row.metric)
        in plotted_metrics}
    if actual_pairs != expected_pairs:
        raise ValueError(
            'Incomplete %s sensitivity summary; '
            'missing=%s extra=%s'
            % (
                kind,
                sorted(
                    expected_pairs
                    - actual_pairs),
                sorted(
                    actual_pairs
                    - expected_pairs)))
    selected = summary_frame[
        summary_frame['metric']
        .isin(plotted_metrics)]
    if bool(selected.duplicated(
            subset=[
                'metric',
                'setting'],
            keep=False).any()):
        raise ValueError(
            'Duplicate metric/setting rows in '
            '%s sensitivity summary'
            % kind)
    if not np.all(
            selected['n']
            .to_numpy(dtype=int)
            == len(CORE_SEEDS)):
        raise ValueError(
            '%s sensitivity summary is not '
            'based on exactly five seeds: %s'
            % (
                kind,
                selected[
                    [
                        'metric',
                        'setting',
                        'n']]
                .to_dict('records')))
    for column in [
            'mean',
            'ci95_low',
            'ci95_high']:
        values_array = selected[
            column].to_numpy(
                dtype=np.float64)
        if not np.all(
                np.isfinite(
                    values_array)):
            raise ValueError(
                'Non-finite %s in %s '
                'sensitivity summary'
                % (
                    column,
                    kind))
    if bool((
            selected['ci95_low']
            > selected['mean']).any()
            or (
                selected['mean']
                > selected[
                    'ci95_high']).any()):
        raise ValueError(
            'Invalid confidence-interval '
            'ordering in %s sensitivity '
            'summary'
            % kind)


def render_sensitivity(
        summary_frame, output_dir,
        kind):
    set_academic_style()
    _validate_sensitivity_summary(
        summary_frame, kind)
    if kind == 'deadline':
        title_prefix = (
            'Held-out deadline-factor sensitivity')
        filename = (
            'Fig18_Deadline_Factor_Sensitivity')
        x_label = (
            r'Evaluation deadline factor $k$ in $D_j=kB_j$')
        metrics = [
            (
                'deadline_miss_ratio',
                'Deadline satisfaction ratio',
                'Satisfaction ratio (%)',
                'complement'),
            (
                'tardiness_penalty',
                'Held-out tardiness penalty',
                'Penalty cost',
                None),
            (
                'latency',
                'Held-out latency',
                'Latency (ms)',
                None),
            (
                'team_return',
                'Held-out team return',
                'Team return',
                None),
        ]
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
                'Latency (ms)',
                None),
            (
                'd1',
                r'Held-out $D_1$',
                r'$D_1$ ($\times 10^{-6}$)',
                None),
            (
                'deadline_miss_ratio',
                'Deadline miss ratio',
                'Miss ratio (%)',
                None),
            (
                'team_return',
                'Held-out team return',
                'Team return',
                None),
        ]

    figure_color = (
        '#4DBBD5'
        if kind == 'deadline'
        else '#E67E22')
    figure_marker = (
        'o'
        if kind == 'deadline'
        else 's')

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13.8, 10.5))
    for panel_index, (
            ax, (
            metric, title,
            ylabel,
            transform)) in enumerate(zip(
                axes.flatten(), metrics)):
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
        if transform == 'complement':
            y = 100.0 - y
            transformed_low = 100.0 - high
            high = 100.0 - low
            low = transformed_low
        ax.plot(
            x, y,
            color=figure_color,
            marker=figure_marker,
            linewidth=2.5,
            zorder=3)
        ax.fill_between(
            x, low, high,
            color=figure_color,
            alpha=0.16,
            linewidth=0,
            zorder=2)
        ax.set_title(
            title,
            fontweight='bold')
        ax.set_ylabel(ylabel)
        ax.text(
            -0.12, 1.04,
            '(%s)' % chr(
                ord('a')
                + panel_index),
            transform=ax.transAxes,
            fontsize=15,
            fontweight='bold',
            va='bottom',
            ha='left')
        if kind == 'mc':
            ax.set_xscale('log')
            ax.set_xticks(x)
            ax.get_xaxis().set_major_formatter(
                ticker.ScalarFormatter())
            ax.get_xaxis().set_minor_formatter(
                ticker.NullFormatter())
        else:
            ax.set_xticks(x)
        _set_axis_limits_from_values(
            ax,
            np.concatenate([low, high]),
            floor_zero=(
                metric in {
                    'deadline_miss_ratio',
                    'tardiness_penalty'}))
        ax.margins(x=0.05)

    fig.suptitle(
        title_prefix,
        fontsize=20,
        fontweight='bold',
        y=0.985)
    fig.supxlabel(
        x_label,
        fontsize=17,
        y=0.065)
    fig.text(
        0.5, 0.018,
        (
            'Frozen policies are evaluated on the same held-out inputs; '
            'points are five-seed means and bands are 95% t confidence intervals.'
            if kind == 'deadline'
            else 'Evaluation-only sweep with frozen policies; points are five-seed '
                 'means and bands are 95% t confidence intervals.'
        ),
        ha='center',
        fontsize=FIGURE_NOTE_FONTSIZE)
    fig.tight_layout(
        rect=[0.02, 0.12, 0.98, 0.94],
        h_pad=3.2,
        w_pad=1.2)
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
    print(
        'Generated %s'
        % base)


def _canonical_scheduler(value):
    text = str(value).strip().upper()
    aliases = {
        'SUBDEADLINE-URGENCY-PROPORTIONAL': 'SUP',
        'SUBDEADLINE URGENCY PROPORTIONAL': 'SUP',
        'HETEROGENEOUS EARLIEST FINISH TIME': 'HEFT',
        'EARLIEST DEADLINE FIRST': 'EDF',
    }
    return aliases.get(text, text)


def _first_existing_column(frame, aliases):
    columns = {
        str(column).strip().lower(): column
        for column in frame.columns}
    for alias in aliases:
        if alias.lower() in columns:
            return columns[alias.lower()]
    return None


def _scheduler_progress_source(plots_dir):
    benchmark_dir = (
        Path(plots_dir)
        / 'scheduler_benchmark')
    preferred = [
        benchmark_dir / filename
        for filename in SCHEDULER_PROGRESS_FILES]
    discovered = sorted(
        path for path in benchmark_dir.glob('*.csv')
        if path not in preferred
        and path.name != 'scheduler_summary.csv')
    candidate_paths = preferred + discovered
    attempted = []
    for path in candidate_paths:
        attempted.append(str(path))
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        scheduler_col = _first_existing_column(
            frame,
            ['scheduler', 'method', 'algorithm', 'policy'])
        if scheduler_col is None:
            continue
        scheduler_values = (
            frame[scheduler_col]
            .map(_canonical_scheduler))
        if not set(SCHEDULER_ORDER).issubset(
                set(scheduler_values.dropna().unique())):
            continue

        seed_col = _first_existing_column(
            frame,
            ['seed', 'random_seed', 'run_seed'])
        if seed_col is None:
            frame = frame.copy()
            frame['_derived_seed'] = 0
            seed_col = '_derived_seed'

        progress_col = _first_existing_column(
            frame,
            [
                'processed_workflows',
                'processed_instances',
                'workflow_index',
                'instance_index',
                'dag_index',
                'sample_index',
                'iteration',
                'step',
                'progress'])

        frame = frame.copy()
        frame['_scheduler'] = scheduler_values
        frame['_seed'] = pd.to_numeric(
            frame[seed_col], errors='coerce')
        frame = frame[
            frame['_scheduler'].isin(
                SCHEDULER_ORDER)]
        frame = frame[
            np.isfinite(frame['_seed'])]

        if progress_col is not None:
            frame['_progress_raw'] = pd.to_numeric(
                frame[progress_col], errors='coerce')
        else:
            frame['_progress_raw'] = (
                frame.groupby(
                    ['_scheduler', '_seed'])
                .cumcount() + 1)

        counts = (
            frame.groupby(
                ['_scheduler', '_seed'])
            .size())
        if counts.empty or int(counts.max()) < 2:
            # A single final row per seed cannot support a convergence curve.
            continue
        return path, frame

    raise FileNotFoundError(
        'No per-workflow/per-instance scheduler progress data were found. '
        'Fig20 is intentionally not reconstructed from scheduler_summary.csv '
        'or from one final row per seed. Export at least two ordered rows per '
        'scheduler and seed to one of: %s'
        % ', '.join(attempted))


def _scheduler_metric_column(frame, spec):
    direct = _first_existing_column(
        frame, spec['aliases'])
    if direct is not None:
        return direct, None

    metric_col = _first_existing_column(
        frame, ['metric', 'measure', 'metric_name'])
    value_col = _first_existing_column(
        frame, ['value', 'metric_value', 'score'])
    if metric_col is None or value_col is None:
        return None, None

    aliases = {
        alias.lower()
        for alias in spec['aliases']}
    selected = frame[
        frame[metric_col]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(aliases)].copy()
    if selected.empty:
        return None, None
    return value_col, selected


def collect_scheduler_convergence(plots_dir):
    source_path, raw = _scheduler_progress_source(
        plots_dir)
    metric_frames = {}
    exported_rows = []

    for spec in SCHEDULER_PROGRESS_METRICS:
        value_col, selected = _scheduler_metric_column(
            raw, spec)
        data = raw.copy() if selected is None else selected
        if value_col is None:
            continue
        data['_value'] = pd.to_numeric(
            data[value_col], errors='coerce')
        data = data[
            np.isfinite(data['_value'])
            & np.isfinite(data['_progress_raw'])]
        if data.empty:
            continue

        pieces = []
        for (scheduler, seed), group in data.groupby(
                ['_scheduler', '_seed']):
            group = group.sort_values(
                '_progress_raw').copy()
            values = group['_value'].to_numpy(
                dtype=np.float64)
            if values.size < 2:
                continue

            # Per-workflow/instance records are converted to running estimates.
            # Columns explicitly labelled cumulative/running are preserved.
            name = str(value_col).lower()
            if 'cumulative' in name or 'running' in name:
                cumulative = values
            else:
                cumulative = (
                    pd.Series(values)
                    .expanding(min_periods=1)
                    .mean()
                    .to_numpy())
            scale = float(spec['scale'])
            if (
                    spec['key'] in [
                        'workflow_deadline_miss_ratio',
                        'machine_utilization']
                    and np.nanmax(np.abs(cumulative)) > 1.5):
                # Preserve inputs that are already expressed as percentages.
                scale = 1.0
            cumulative = cumulative * scale
            progress = np.arange(
                1, len(cumulative) + 1,
                dtype=int)
            piece = pd.DataFrame({
                'scheduler': scheduler,
                'seed': int(seed),
                'progress': progress,
                'value': cumulative,
                'metric': spec['key'],
                'source_file': str(source_path),
                'source_column': str(value_col),
            })
            pieces.append(piece)

        if not pieces:
            continue
        metric_frame = pd.concat(
            pieces, ignore_index=True)
        available = set(
            metric_frame['scheduler'].unique())
        if not set(SCHEDULER_ORDER).issubset(
                available):
            continue

        # Keep only progress points supported by every scheduler/seed series.
        lengths = (
            metric_frame.groupby(
                ['scheduler', 'seed'])['progress']
            .max())
        common_length = int(lengths.min())
        if common_length < 2:
            continue
        metric_frame = metric_frame[
            metric_frame['progress']
            <= common_length].copy()
        metric_frames[spec['key']] = (
            metric_frame, spec)
        exported_rows.append(metric_frame)

    if not metric_frames:
        raise ValueError(
            'Scheduler progress data exist, but none of the expected '
            'trajectory metrics were found. Expected aliases include: %s'
            % ', '.join(
                alias
                for spec in SCHEDULER_PROGRESS_METRICS
                for alias in spec['aliases']))

    exported = pd.concat(
        exported_rows,
        ignore_index=True)
    return metric_frames, exported, source_path


def render_scheduler(
        plots_dir, output_dir):
    metric_frames, source_frame, source_path = (
        collect_scheduler_convergence(
            plots_dir))

    set_academic_style()
    fig, axes = plt.subplots(
        2, 2,
        figsize=(13.8, 9.8))
    axes = axes.flatten()

    for axis_index, spec in enumerate(
            SCHEDULER_PROGRESS_METRICS):
        ax = axes[axis_index]
        payload = metric_frames.get(
            spec['key'])
        if payload is None:
            ax.set_visible(False)
            continue
        frame, _ = payload
        axis_means = []
        for scheduler_index, scheduler in enumerate(
                SCHEDULER_ORDER):
            rows = frame[
                frame['scheduler']
                == scheduler]
            pivot = rows.pivot_table(
                index='seed',
                columns='progress',
                values='value',
                aggfunc='mean')
            pivot = pivot.sort_index(axis=1)
            matrix = pivot.to_numpy(
                dtype=np.float64)
            x = pivot.columns.to_numpy(
                dtype=float)
            mean, half = _mean_ci(matrix)
            axis_means.extend(
                mean.tolist())
            color, linestyle, marker, zorder = (
                SCHEDULER_STYLES[scheduler])
            mark_step = max(
                int(np.ceil(
                    len(x) / 6.0)),
                len(SCHEDULER_ORDER))
            mark_start = min(
                scheduler_index,
                max(len(x) - 1, 0))
            ax.plot(
                x, mean,
                label=scheduler,
                color=color,
                linestyle=linestyle,
                marker=marker,
                markevery=(
                    mark_start,
                    mark_step),
                linewidth=(
                    SCHEDULER_LINEWIDTHS[
                        scheduler]),
                markersize=7.5,
                markerfacecolor=(
                    SCHEDULER_MARKER_FACES[
                        scheduler]),
                markeredgecolor=color,
                markeredgewidth=1.4,
                zorder=zorder)
            ax.fill_between(
                x,
                mean - half,
                mean + half,
                color=color,
                alpha=0.10,
                linewidth=0,
                zorder=max(zorder - 1, 0))

        ax.set_title(
            spec['title'],
            fontweight='bold')
        ax.set_ylabel(spec['ylabel'])
        ax.xaxis.set_major_locator(
            ticker.MaxNLocator(
                integer=True, nbins=6))
        if spec['key'] != (
                'mean_positive_lateness_seconds'):
            finite_means = np.asarray(
                axis_means,
                dtype=np.float64)
            finite_means = finite_means[
                np.isfinite(finite_means)]
            if (
                    finite_means.size
                    and float(
                        np.min(finite_means))
                    <= 1e-12):
                data_high = float(
                    np.max(finite_means))
                zero_margin = max(
                    0.05 * data_high,
                    1e-9)
                ax.set_ylim(
                    bottom=-zero_margin)
            else:
                ax.set_ylim(bottom=0)

    visible_axes = [
        ax for ax in axes
        if ax.get_visible()]
    handles, labels = (
        visible_axes[0]
        .get_legend_handles_labels())
    fig.suptitle(
        'SUP, HEFT and EDF running-average comparison',
        fontsize=18,
        fontweight='bold',
        y=0.995)
    fig.legend(
        handles,
        labels,
        loc='upper center',
        bbox_to_anchor=(0.5, 0.945),
        ncol=3,
        frameon=True,
        fancybox=False,
        edgecolor='0.65',
        fontsize=14,
        columnspacing=1.8,
        handlelength=2.8)
    fig.text(
        0.5, 0.865,
        'Curves are cumulative running estimates over held-out batches; '
        'bands are 95% t confidence intervals across five seeds.',
        ha='center',
        fontsize=12)
    fig.supxlabel(
        'Number of processed workflow batches (10 workflows per batch)',
        fontsize=14,
        y=0.015)
    fig.tight_layout(
        rect=[0.02, 0.08, 0.98, 0.81])
    base = (
        output_dir
        / 'Fig20_SUP_HEFT_EDF_Convergence')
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
        'Generated %s from %s'
        % (base, source_path))
    return source_frame


def render_system_resources(
        plots_dir, output_dir,
        allow_incomplete):
    set_academic_style()
    fig, axes = plt.subplots(
        1, len(RESOURCE_METRICS),
        figsize=(12.6, 5.8))
    axes = np.atleast_1d(axes)
    source_rows = []

    for metric_index, (
            metric, title, ylabel,
            candidates) in enumerate(
                RESOURCE_METRICS):
        ax = axes[metric_index]
        for curve_index, (
                case_id, label, color,
                linestyle, marker,
                zorder) in enumerate(
                    RESOURCE_CURVES):
            x, matrix, seeds, runs = (
                load_case_trajectory(
                    plots_dir,
                    case_id,
                    candidates,
                    CORE_SEEDS,
                    allow_missing=
                        allow_incomplete))
            smoothed = _smooth_rows(
                matrix, window=5)
            mean, half = _mean_ci(
                smoothed)
            mark_step = max(
                int(len(x) / 8), 1)
            ax.plot(
                x, mean,
                label=label,
                color=color,
                linestyle=linestyle,
                marker=marker,
                markevery=(
                    curve_index,
                    mark_step),
                zorder=zorder)
            ax.fill_between(
                x,
                mean - half,
                mean + half,
                color=color,
                alpha=0.13,
                linewidth=0,
                zorder=max(zorder - 1, 0))

            for seed_index, seed in enumerate(
                    seeds):
                for point_index, episode in enumerate(
                        x):
                    source_rows.append({
                        'case_id': case_id,
                        'label': label,
                        'metric': metric,
                        'seed': seed,
                        'episode': int(episode),
                        'raw_value': float(
                            matrix[
                                seed_index,
                                point_index]),
                        'smoothed_value': float(
                            smoothed[
                                seed_index,
                                point_index]),
                        'metric_file': runs[
                            seed_index][
                                'metric_file'],
                    })

        ax.set_title(
            title,
            fontweight='bold')
        ax.set_xlabel('Episodes')
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(
            ticker.MaxNLocator(
                integer=True, nbins=6))

    handles, labels = (
        axes[0]
        .get_legend_handles_labels())
    fig.suptitle(
        'Measured system resource usage during training',
        fontsize=18,
        fontweight='bold',
        y=0.995)
    fig.legend(
        handles,
        labels,
        loc='upper center',
        bbox_to_anchor=(0.5, 0.905),
        ncol=3,
        frameon=True,
        fancybox=False,
        edgecolor='0.65',
        fontsize=14,
        columnspacing=1.6,
        handlelength=2.7,
        borderpad=0.6)
    fig.text(
        0.5, 0.765,
        'Lines are five-window moving averages of five-seed means; '
        'shaded bands show 95% t confidence intervals.',
        ha='center',
        fontsize=12)
    fig.tight_layout(
        rect=[0.015, 0.04, 0.985, 0.69],
        w_pad=1.8)
    base = (
        output_dir
        / 'Fig21_System_Resource_Usage')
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
    return pd.DataFrame(source_rows)


def _remove_obsolete_figure_files(output_dir):
    for stem in [
            'Fig20_SUP_HEFT_EDF_Comparison']:
        for suffix in [
                '.pdf', '.png', '.svg']:
            path = Path(output_dir) / (
                stem + suffix)
            if path.is_file():
                path.unlink()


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
        tests,
        paired_summary):
    proposed = main_summary[
        main_summary['case_id']
        == 'complete_maddpg_full_sup']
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
        '## Paired complete versus fixed-capacity analysis',
        '',
        '- Pairing variable: identical training seed.',
        '- Difference definition: complete framework minus '
        'forecast-visible fixed capacity without Forecast-MC provisioning.',
        '- Negative differences favor the complete framework '
        'for latency, D1, deadline-miss ratio and tardiness penalty; '
        'positive differences favor it for team return.',
        '',
    ])
    for _, row in paired_summary.iterrows():
        lines.append(
            '- %s: mean paired difference %.6g; '
            '95%% paired CI [%.6g, %.6g]; '
            'paired t=%.6g; p=%.6g; '
            'Holm p=%.6g; %s'
            % (
                row['metric_label'],
                row['mean_difference'],
                row[
                    'ci95_low_difference'],
                row[
                    'ci95_high_difference'],
                row['paired_t'],
                row['p_value'],
                row['holm_p_value'],
                row['interpretation']))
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
        '`welch_holm_effects.csv`. The same-seed paired comparison '
        'between the complete and fixed-capacity configurations is '
        'exported in `paired_complete_vs_fixed_summary.csv` and '
        '`paired_complete_vs_fixed_seed_differences.csv`.',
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
        default='./learning_curves_v45/')
    parser.add_argument(
        '--output-dir',
        default=None)
    parser.add_argument(
        '--allow-incomplete',
        action='store_true',
        default=False,
        help=(
            'Allow incomplete non-sensitivity diagnostics. '
            'Fig18 and Fig19 always require their exact '
            'four-setting by five-seed grids.'))
    parser.add_argument(
        '--skip-capacity-stress-panels',
        action='store_true',
        default=False,
        help=(
            'Keep the nominal four-panel Fig. 17 and skip the integrated '
            'equal-budget capacity-stress extension.'))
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

    capacity_stress_bundle = None
    capacity_stress_tables = {}
    if not args.skip_capacity_stress_panels:
        capacity_stress_bundle = (
            _collect_capacity_stress_bundle(
                plots_dir,
                args.allow_incomplete))
        capacity_stress_tables = {
            'capacity_stress_seed_metrics':
                capacity_stress_bundle[
                    'seed_metrics'],
            'capacity_stress_paired_summary':
                capacity_stress_bundle[
                    'paired_summary'],
            'capacity_stress_heldout_profile':
                capacity_stress_bundle[
                    'capacity_profile'],
            'capacity_stress_paired_favorable_changes':
                capacity_stress_bundle[
                    'favorable_seed'],
            'capacity_stress_favorable_change_summary':
                capacity_stress_bundle[
                    'favorable_summary'],
        }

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
            source_rows,
            (
                capacity_stress_bundle
                if group_key
                == 'incremental'
                else None))

    source_frame = pd.DataFrame(
        source_rows)
    source_frame.to_csv(
        table_dir
        / 'figure_trajectory_source_data.csv',
        index=False)
    if capacity_stress_bundle is not None:
        source_frame[
            source_frame[
                'figure_group']
            == 'incremental'
        ].to_csv(
            output_dir
            / (
                'Fig17_Proactive_Capacity_'
                'Validation_source.csv'),
            index=False)
        for (
                table_name,
                frame) in (
                    capacity_stress_tables
                    .items()):
            frame.to_csv(
                output_dir
                / (
                    '%s.csv'
                    % table_name),
                index=False)
        stress_manifest = {
            'plot_version':
                PLOT_VERSION,
            'integrated_in_plot_new':
                True,
            'paired_seeds': [
                int(seed)
                for seed in
                capacity_stress_bundle[
                    'paired_seeds']],
            'common_mean_edge_capacity':
                float(
                    capacity_stress_bundle[
                        'capacity_profile']
                    [
                        'full_sequence_fixed_mean'
                    ].iloc[0]),
            'stress_capacity_target_cv':
                float(
                    capacity_stress_bundle[
                        'capacity_profile']
                    [
                        'stress_capacity_target_cv'
                    ].iloc[0]),
            'difference_definition':
                'forecast_mc_minus_fixed',
            'favorable_change_definition':
                'positive_favors_forecast_mc',
            'panels': {
                'a-d':
                    'Nominal-capacity four-arm trajectories',
                'e':
                    'Held-out equal-mean capacity profiles',
                'f':
                    'Paired favorable percentage changes with 95% t intervals',
            },
        }
        (
            output_dir
            / 'capacity_stress_plot_manifest.json'
        ).write_text(
            json.dumps(
                stress_manifest,
                indent=2,
                ensure_ascii=False),
            encoding='utf-8')

    main_seed = collect_main_seed_metrics(
        plots_dir,
        args.allow_incomplete)
    main_summary = summarize_main_metrics(
        main_seed)
    tests = statistical_tests(
        main_seed)
    (
        paired_seed_differences,
        paired_summary) = (
            paired_complete_vs_fixed(
                main_seed))

    deadline_seed = collect_sensitivity(
        plots_dir,
        'deadline',
        SENSITIVITY_SETTINGS['deadline'],
        args.allow_incomplete)
    deadline_summary = summarize_sensitivity(
        deadline_seed)
    mc_seed = collect_sensitivity(
        plots_dir,
        'mc',
        SENSITIVITY_SETTINGS['mc'],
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
    _remove_obsolete_figure_files(
        output_dir)
    scheduler_convergence = render_scheduler(
        plots_dir,
        output_dir)
    system_resource_source = render_system_resources(
        plots_dir,
        output_dir,
        args.allow_incomplete)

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
        'scheduler_convergence':
            scheduler_convergence,
        'system_resource_source':
            system_resource_source,
        'welch_holm_effects':
            tests,
        'paired_complete_vs_fixed_seed_differences':
            paired_seed_differences,
        'paired_complete_vs_fixed_summary':
            paired_summary,
    }
    tables.update(
        capacity_stress_tables)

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
        'sensitivity_completeness': (
            'Fig18 and Fig19 require exact four-setting by '
            'five-seed grids. Missing, extra or duplicate '
            'setting/seed rows are rejected before plotting.'),
        'sensitivity_nominal_controls': {
            'deadline_sweep_mc_samples':
                NOMINAL_MC_SAMPLES,
            'mc_sweep_deadline_factor':
                NOMINAL_DEADLINE_FACTOR,
        },
        'sensitivity_manifest_validation': (
            'Every sensitivity run manifest must match the '
            'case setting and the nominal control value.'),
        'variability_outputs': [
            'standard deviation',
            '95% confidence interval',
            'interquartile range'],
        'statistical_tests': (
            'Welch independent-sample t-test, '
            'Holm correction within each metric, '
            'Hedges g effect size; same-seed paired '
            't-test and paired-difference 95% t interval '
            'for the complete-versus-fixed comparison'),
        'paired_comparison': {
            'complete_case':
                PAIRED_COMPLETE_CASE,
            'fixed_case':
                PAIRED_FIXED_CASE,
            'difference_definition':
                'complete_minus_fixed',
            'pairing_variable':
                'training seed',
            'required_seeds':
                CORE_SEEDS,
            'forecast_access': (
                'The complete and fixed-capacity arms both receive the '
                'same cached forecast sequence; only temporal capacity '
                'provisioning differs.'),
            'metrics': [
                metric
                for metric, _, _, _ in
                PAIRED_HELD_OUT_METRICS
            ],
        },
        'tardiness_figure_semantics': (
            'All online tardiness training-trend panels use the reward-side '
            'soft-deadline penalty stored in tardiness.pkl. '
            'Held-out tables use only the explicit evaluation-summary '
            'field tardiness_penalty. The ambiguous legacy field '
            'tardiness is never substituted or merged.'),
        'tardiness_training_artifact_provenance': (
            'Protocol-v45 online training curves write the reward-side soft-deadline '
            'penalty explicitly to tardiness.pkl.'),
        'tardiness_held_out_requirement': (
            'Every evaluation_summary.json used for tables must contain '
            'an explicit tardiness_penalty payload with mean, std and count. '
            'Raw tardiness time may be stored under a separate clearly '
            'unit-labelled field but is not used as penalty cost.'),
        'scheduler_convergence_semantics': (
            'Fig20 uses ordered held-out batch-level scheduler records and plots '
            'cumulative running estimates over 20 batches of 10 workflows each. '
            'This is empirical running-average stabilization, not an optimization-'
            'convergence proof. Final scheduler summaries are retained in tables '
            'but are not used to fabricate trajectories.'),
        'system_resource_semantics': (
            'Fig21 uses the measured training-window time.pkl and memory.pkl '
            'artifacts already recorded by train.py and applies a five-window '
            'moving average. The constant modeled communication-payload proxy is '
            'excluded because it is not measured network traffic and has no '
            'between-method variation.'),
        'capacity_stress_extension': {
            'enabled':
                not bool(
                    args.skip_capacity_stress_panels),
            'figure':
                'Fig17_Proactive_Capacity_Validation',
            'nominal_panels':
                'a-d',
            'stress_panels':
                'e-f',
            'fixed_control':
                'forecast-visible fixed-capacity MADDPG',
            'interpretation': (
                'equal-mean binding-capacity diagnostic; confidence '
                'intervals crossing zero are unresolved'),
        },
        'generated_figures': [
            GROUPS[key]['filename']
            for key in GROUPS
        ] + [
            'Fig18_Deadline_Factor_Sensitivity',
            'Fig19_MC_Sample_Sensitivity',
            'Fig20_SUP_HEFT_EDF_Convergence',
            'Fig21_System_Resource_Usage',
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
        tests,
        paired_summary)

    print(
        'All figures and reviewer files generated.')
    print(
        'Figures: %s' % output_dir)
    print(
        'Tables: %s' % table_dir)


if __name__ == '__main__':
    main()
