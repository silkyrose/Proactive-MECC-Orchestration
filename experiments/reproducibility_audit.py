import argparse
import ast
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd


AUDIT_PROTOCOL = 'reviewer-complete-eft-v45'
AUDIT_VERSION = 'reproducibility-audit-v45.1'
EXPECTED_PIPELINE_VERSION = 'reviewer-complete-one-pass-v45.0'
EXPECTED_PLOT_VERSION = 'reviewer-complete-figures-v46.0'
EXPECTED_MANIFEST_PROTOCOL = 'reviewer-complete-eft-v45'
EXPECTED_REVIEWER_EXTENSION = 'reviewer-interventions-v45'
CAPACITY_STRESS_DESIGN_VERSION = 'capacity-stress-v7'
TRACE_RECORDS = 10000
TRAINING_TRACE_RECORDS = 8000
HELD_OUT_TRACE_RECORDS = 2000
AGENT_COUNT = 6
WORKFLOWS_PER_AGENT = 5
WORKFLOWS_PER_DECISION_SLOT = AGENT_COUNT * WORKFLOWS_PER_AGENT
DECISION_SLOTS_PER_EPISODE = 25
WORKFLOWS_PER_EPISODE = (
    WORKFLOWS_PER_DECISION_SLOT * DECISION_SLOTS_PER_EPISODE)
WORKFLOW_BATCH_STRIDE = WORKFLOWS_PER_DECISION_SLOT + 1
FORECAST_PERIODS = 288
TRAINING_FORECAST_PERIODS = 144
HELD_OUT_FORECAST_PERIODS = 144
MIN_FORECAST_HISTORY = 48
MIN_FORECAST_RECORDS = FORECAST_PERIODS + MIN_FORECAST_HISTORY
PROVISIONING_HORIZON = 2
NOMINAL_EDGE_CAPACITY = 800.0
STRESS_EDGE_CAPACITY = 520.0
STRESS_CAPACITY_TARGET_CV = 0.10
EDGE_CAPACITY_CEILING = 1500.0
CLOUD_CAPACITY = 6000.0


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_file(explicit, candidates, label):
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError('%s not found: %s' % (label, path))
        return path

    here = Path(__file__).resolve()
    checked = []
    for parent in [here.parent] + list(here.parents):
        for candidate in candidates:
            path = (parent / candidate).resolve()
            checked.append(str(path))
            if path.is_file():
                return path
    raise FileNotFoundError(
        '%s not found. Checked:\n  %s'
        % (label, '\n  '.join(checked)))


def _source_entry(path):
    path = Path(path).resolve()
    return {
        'path': str(path),
        'size_bytes': int(path.stat().st_size),
        'sha256': _sha256(path),
    }


def _resolve_python_source(module_name, explicit, candidates, label):
    if explicit:
        return _resolve_file(explicit, candidates, label)

    # Prefer deterministic repository paths. This avoids importing package
    # initializers merely to locate a source file.
    try:
        return _resolve_file(None, candidates, label)
    except FileNotFoundError:
        pass

    # Search source files directly.  Calling importlib.find_spec() for a
    # submodule can import its parent package and execute package initializers;
    # a read-only preflight must not load Gym, TensorFlow, or training code.
    here = Path(__file__).resolve()
    filename = Path(candidates[0]).name
    for parent in list(here.parents)[:5]:
        for path in sorted(parent.glob('**/' + filename)):
            normalized = str(path).replace('\\', '/')
            if module_name.split('.')[-1] in path.stem:
                return path.resolve()
            if 'environment' in module_name and path.name == 'environment.py':
                return path.resolve()
            if 'maddpg.trainer' in module_name and '/maddpg/trainer/' in normalized:
                return path.resolve()
    raise FileNotFoundError(
        '%s not found for module %s' % (label, module_name))


def _declared_constant(path, name):
    path = Path(path)
    try:
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    except (OSError, SyntaxError) as exc:
        raise RuntimeError(
            'Cannot inspect %s for %s: %s' % (path, name, exc))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(
                isinstance(target, ast.Name) and target.id == name
                for target in node.targets):
            continue
        try:
            return ast.literal_eval(node.value)
        except (ValueError, TypeError):
            return None
    return None


def _require_declared_constant(path, name, expected):
    actual = _declared_constant(path, name)
    if actual != expected:
        raise RuntimeError(
            '%s declares %s=%r; %s requires %r.'
            % (path, name, actual, AUDIT_VERSION, expected))


def _declared_argument_default(path, option):
    """Return (found, default) for an argparse add_argument call."""
    path = Path(path)
    try:
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    except (OSError, SyntaxError) as exc:
        raise RuntimeError(
            'Cannot inspect argparse defaults in %s: %s' % (path, exc))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        if not (
                isinstance(function, ast.Attribute)
                and function.attr == 'add_argument'):
            continue
        options = []
        for argument in node.args:
            try:
                value = ast.literal_eval(argument)
            except (ValueError, TypeError):
                continue
            if isinstance(value, str):
                options.append(value)
        if option not in options:
            continue
        for keyword in node.keywords:
            if keyword.arg == 'default':
                try:
                    return True, ast.literal_eval(keyword.value)
                except (ValueError, TypeError):
                    return True, None
        return True, None
    return False, None


def _require_argument_default(path, option, expected):
    found, actual = _declared_argument_default(path, option)
    if not found or actual != expected:
        raise RuntimeError(
            '%s argparse option %s has default %r; %s requires %r.'
            % (path, option, actual, AUDIT_VERSION, expected))


def _require_source_markers(path, required):
    """Check small protocol-critical source invariants independent of layout."""
    path = Path(path)
    try:
        source = path.read_text(encoding='utf-8')
    except OSError as exc:
        raise RuntimeError('Cannot inspect source %s: %s' % (path, exc))
    compact = ''.join(source.split())
    for marker in required:
        if ''.join(marker.split()) not in compact:
            raise RuntimeError(
                '%s is missing protocol-critical source invariant: %s'
                % (path, marker))


def _require_no_augmented_assignment(path, function_name, variable_name):
    """Reject a real +=/-=/... assignment inside one named function only."""
    path = Path(path)
    try:
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    except (OSError, SyntaxError) as exc:
        raise RuntimeError(
            'Cannot inspect function %s in %s: %s'
            % (function_name, path, exc))
    functions = [
        node for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == function_name
    ]
    if len(functions) != 1:
        raise RuntimeError(
            '%s must define exactly one %s() function; found %d.'
            % (path, function_name, len(functions)))
    for node in ast.walk(functions[0]):
        if (
                isinstance(node, ast.AugAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id == variable_name):
            raise RuntimeError(
                '%s performs an augmented assignment on %s inside %s(); '
                'this would corrupt workflow row alignment.'
                % (path, variable_name, function_name))


def _extract_demand_series(data):
    """Extract demand while preserving a numeric first row without a header."""
    if data.shape[1] < 2:
        raise ValueError(
            'Forecast trace must contain an index and aggregate-load column')

    values = pd.to_numeric(data.iloc[:, 1], errors='coerce')
    valid = values.notna()
    if not bool(valid.any()):
        raise ValueError('Forecast trace contains no numeric demand values')
    valid_indices = np.flatnonzero(valid.to_numpy())
    first_valid = int(valid_indices[0])
    last_valid = int(valid_indices[-1])
    values = values.iloc[first_valid:last_valid + 1]
    values = values.interpolate(limit_direction='both')
    series = values.astype(float).to_numpy(dtype=np.float64)
    if series.size == 0 or not np.all(np.isfinite(series)):
        raise ValueError('Forecast trace contains non-finite demand values')
    return series, first_valid, last_valid


def _read_demand_series(path):
    """Match train.py's header-safe forecast-input reader exactly."""
    return _extract_demand_series(pd.read_csv(path, header=None))


def _audit_header_equivalence(series):
    """Prove that headered/headerless encodings retain identical values."""
    series = np.asarray(series, dtype=np.float64)
    numeric_rows = pd.DataFrame({
        0: np.arange(len(series), dtype=int),
        1: series,
    })
    headered_rows = pd.concat([
        pd.DataFrame([['period', 'aggregate_demand']]),
        numeric_rows,
    ], ignore_index=True)
    headerless, headerless_first, headerless_last = (
        _extract_demand_series(numeric_rows))
    headered, headered_first, headered_last = (
        _extract_demand_series(headered_rows))
    if not np.array_equal(headerless, headered):
        raise RuntimeError(
            'Header-safe forecast self-test dropped or changed a numeric row.')

    forecast_a, realized_a, _, _ = _deterministic_ridge_forecast(
        headerless, FORECAST_PERIODS)
    forecast_b, realized_b, _, _ = _deterministic_ridge_forecast(
        headered, FORECAST_PERIODS)
    if (
            not np.array_equal(forecast_a, forecast_b)
            or not np.array_equal(realized_a, realized_b)):
        raise RuntimeError(
            'Headered/headerless forecast self-test produced different '
            'aligned results.')
    return {
        'numeric_records_tested': int(len(series)),
        'headerless_first_numeric_row_zero_based': int(headerless_first),
        'headerless_last_numeric_row_zero_based': int(headerless_last),
        'headered_first_numeric_row_zero_based': int(headered_first),
        'headered_last_numeric_row_zero_based': int(headered_last),
        'numeric_series_exactly_equal': True,
        'forecast_288_exactly_equal': True,
        'realized_288_exactly_equal': True,
    }


def _deterministic_ridge_forecast(series, periods):
    """Reproduce the v45 forecast span and its causal training boundary."""
    periods = int(periods)
    if periods < 2 or len(series) < periods + MIN_FORECAST_HISTORY:
        raise ValueError(
            'Forecast trace needs at least %d numeric observations for '
            '%d aligned periods; found %d.'
            % (periods + MIN_FORECAST_HISTORY, periods, len(series)))

    model_series = np.asarray(series[:-periods], dtype=np.float64)
    realized = np.asarray(series[-periods:], dtype=np.float64)
    lag = min(24, max(4, len(model_series) // 10))
    design = []
    targets = []
    for index in range(lag, len(model_series)):
        design.append(np.r_[1.0, model_series[index - lag:index]])
        targets.append(model_series[index])
    design = np.asarray(design, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if design.ndim != 2 or design.shape[0] == 0:
        raise ValueError('Forecast history is insufficient for ridge fitting')

    ridge = 1e-3 * np.eye(design.shape[1])
    ridge[0, 0] = 0.0
    coefficients = np.linalg.solve(
        design.T.dot(design) + ridge,
        design.T.dot(targets))

    history = model_series.tolist()
    predictions = []
    upper = max(1.0, 2.0 * float(np.max(model_series)))
    for _ in range(periods):
        features = np.r_[1.0, history[-lag:]]
        prediction = float(np.dot(features, coefficients))
        prediction = float(np.clip(prediction, 0.1, upper))
        predictions.append(prediction)
        history.append(prediction)
    forecast = np.asarray(predictions, dtype=np.float64)
    if not np.all(np.isfinite(forecast)):
        raise ValueError('Deterministic forecast contains non-finite values')
    return forecast, realized, lag, len(model_series)


def _episode_record_indices(range_start, range_end, first_batch_index):
    """Mirror the audited workflow-index formula in simple_reference.py."""
    available = int(range_end) - int(range_start)
    if available < WORKFLOWS_PER_DECISION_SLOT:
        raise ValueError(
            'Workflow split contains %d rows; one slot requires %d.'
            % (available, WORKFLOWS_PER_DECISION_SLOT))
    offset_span = available - WORKFLOWS_PER_DECISION_SLOT + 1
    indices = []
    for slot_offset in range(DECISION_SLOTS_PER_EPISODE):
        batch_index = int(first_batch_index) + slot_offset
        basic_index = (
            int(range_start)
            + (batch_index * WORKFLOW_BATCH_STRIDE) % offset_span)
        indices.extend(range(
            basic_index,
            basic_index + WORKFLOWS_PER_DECISION_SLOT))
    return indices


def _audit_workflow_split(range_start, range_end, label):
    """Exhaustively verify all cyclic 25-slot episode starts."""
    available = int(range_end) - int(range_start)
    offset_span = available - WORKFLOWS_PER_DECISION_SLOT + 1
    reachable_starts = {
        int(range_start)
        + (batch_index * WORKFLOW_BATCH_STRIDE) % offset_span
        for batch_index in range(offset_span)
    }
    if len(reachable_starts) != offset_span:
        raise RuntimeError(
            '%s workflow stride does not reach every valid batch start.'
            % label)

    for first_batch_index in range(offset_span):
        indices = _episode_record_indices(
            range_start, range_end, first_batch_index)
        if (
                len(indices) != WORKFLOWS_PER_EPISODE
                or len(set(indices)) != WORKFLOWS_PER_EPISODE
                or min(indices) < range_start
                or max(indices) >= range_end):
            raise RuntimeError(
                '%s workflow indexing failed at cyclic episode start %d.'
                % (label, first_batch_index))
    return {
        'row_range_half_open': [int(range_start), int(range_end)],
        'valid_episode_start_positions_checked': int(offset_span),
        'record_reads_per_episode': WORKFLOWS_PER_EPISODE,
        'unique_records_per_episode': WORKFLOWS_PER_EPISODE,
        'all_reads_within_split': True,
        'all_batch_starts_reachable': True,
    }


def _finite_correlation(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if (
            len(left) < 2
            or np.std(left) <= 1e-12
            or np.std(right) <= 1e-12):
        return None
    value = float(np.corrcoef(left, right)[0, 1])
    return value if np.isfinite(value) else None


def _profile(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        'count': int(len(values)),
        'min': float(np.min(values)),
        'mean': float(np.mean(values)),
        'std': float(np.std(values)),
        'max': float(np.max(values)),
    }


def _nested_value(payload, keys):
    current = payload
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def _validate_existing_manifest(
        manifest_path, data_sources, runtime_sources, released_scripts):
    """Reject stale, incomplete, or fingerprint-inconsistent prior output."""
    if not manifest_path.exists():
        return
    if not manifest_path.is_file():
        raise RuntimeError(
            'Existing reproducibility manifest path is not a file: %s'
            % manifest_path)
    try:
        existing = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            'Existing reproducibility manifest is unreadable: %s' % exc)

    required_values = {
        ('reproducibility_protocol',): AUDIT_PROTOCOL,
        ('audit_version',): AUDIT_VERSION,
        ('decision_period_protocol', 'forecast_periods'):
            FORECAST_PERIODS,
        ('decision_period_protocol', 'training_periods'):
            TRAINING_FORECAST_PERIODS,
        ('decision_period_protocol', 'held_out_periods'):
            HELD_OUT_FORECAST_PERIODS,
        ('decision_period_protocol', 'decision_slots_per_episode'):
            DECISION_SLOTS_PER_EPISODE,
        ('decision_period_protocol', 'workflows_per_decision_period'):
            WORKFLOWS_PER_DECISION_SLOT,
        ('decision_period_protocol', 'workflow_record_reads_per_episode'):
            WORKFLOWS_PER_EPISODE,
        ('model_selection_protocol', 'reported_checkpoint'): 'final',
        ('model_selection_protocol', 'save_best_checkpoint'): False,
        ('model_selection_protocol', 'periodic_heldout_evaluation'): False,
        ('model_selection_protocol', 'held_out_evaluations_per_seed'): 1,
        ('model_selection_protocol', 'held_out_decision_periods'):
            HELD_OUT_FORECAST_PERIODS,
        ('capacity_design', 'nominal_mean_edge_capacity'):
            NOMINAL_EDGE_CAPACITY,
        ('capacity_design', 'stress_common_mean_edge_capacity'):
            STRESS_EDGE_CAPACITY,
        ('capacity_design', 'stress_target_temporal_cv'):
            STRESS_CAPACITY_TARGET_CV,
        ('capacity_design', 'edge_capacity_ceiling'):
            EDGE_CAPACITY_CEILING,
        ('capacity_design', 'cloud_capacity'): CLOUD_CAPACITY,
    }
    for keys, expected in required_values.items():
        actual = _nested_value(existing, keys)
        if actual != expected:
            raise RuntimeError(
                'Existing reproducibility manifest has %s=%r; %s requires '
                '%r. Use a new output directory.'
                % ('.'.join(keys), actual, AUDIT_VERSION, expected))

    fingerprint_groups = {
        ('data',): data_sources,
        ('runtime_sources',): runtime_sources,
        ('runtime_sources', 'released_scripts'): released_scripts,
    }
    for prefix, current_entries in fingerprint_groups.items():
        for name, entry in current_entries.items():
            actual = _nested_value(
                existing, prefix + (name, 'sha256'))
            expected = entry['sha256']
            if actual != expected:
                raise RuntimeError(
                    'Existing reproducibility manifest fingerprint for '
                    '%s.%s is %r; current SHA-256 is %r. Training is '
                    'blocked to prevent mixed inputs or source revisions.'
                    % ('.'.join(prefix), name, actual, expected))


def _require_exact_float(argument_name, actual, expected):
    actual = float(actual)
    if (
            not np.isfinite(actual)
            or not np.isclose(actual, float(expected), rtol=0.0, atol=1e-12)):
        raise ValueError(
            '--%s must be exactly %.12g for %s; received %.12g.'
            % (
                argument_name.replace('_', '-'), expected,
                AUDIT_VERSION, actual))


def _validate_design(args):
    if args.expected_protocol != AUDIT_PROTOCOL:
        raise ValueError(
            '--expected-protocol must be %s; received %s'
            % (AUDIT_PROTOCOL, args.expected_protocol))
    if args.max_episode_len != DECISION_SLOTS_PER_EPISODE:
        raise ValueError(
            '--max-episode-len must be exactly %d for %s'
            % (DECISION_SLOTS_PER_EPISODE, AUDIT_VERSION))
    if args.provisioning_horizon != PROVISIONING_HORIZON:
        raise ValueError(
            '--provisioning-horizon must be exactly %d for %s'
            % (PROVISIONING_HORIZON, AUDIT_VERSION))
    if args.forecast_periods != FORECAST_PERIODS:
        raise ValueError(
            '--forecast-periods must be exactly %d for %s'
            % (FORECAST_PERIODS, AUDIT_VERSION))
    _require_exact_float(
        'fixed_edge_capacity', args.fixed_edge_capacity,
        NOMINAL_EDGE_CAPACITY)
    _require_exact_float(
        'stress_edge_capacity', args.stress_edge_capacity,
        STRESS_EDGE_CAPACITY)
    _require_exact_float(
        'stress_capacity_target_cv', args.stress_capacity_target_cv,
        STRESS_CAPACITY_TARGET_CV)
    _require_exact_float(
        'edge_capacity_ceiling', args.edge_capacity_ceiling,
        EDGE_CAPACITY_CEILING)
    _require_exact_float(
        'cloud_capacity', args.cloud_capacity, CLOUD_CAPACITY)
    if args.mc_seed < 0:
        raise ValueError('--mc-seed must be non-negative')


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            'Read-only v45 preflight of experiment inputs, source protocols, '
            'final-checkpoint model selection, decision-period alignment, '
            'and fixed capacity-design parameters.'))
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--trace-input', default=None)
    parser.add_argument('--forecast-input', default=None)
    parser.add_argument('--scenario-file', default=None)
    parser.add_argument('--environment-file', default=None)
    parser.add_argument('--newcore-file', default=None)
    parser.add_argument('--maddpg-file', default=None)
    parser.add_argument('--train-file', default=None)
    parser.add_argument('--run-all-file', default=None)
    parser.add_argument('--plot-file', default=None)
    parser.add_argument('--workflow-manifest-file', default=None)
    parser.add_argument('--expected-protocol', default=AUDIT_PROTOCOL)
    parser.add_argument(
        '--max-episode-len', type=int,
        default=DECISION_SLOTS_PER_EPISODE)
    parser.add_argument(
        '--provisioning-horizon', type=int,
        default=PROVISIONING_HORIZON)
    parser.add_argument(
        '--forecast-periods', type=int, default=FORECAST_PERIODS)
    parser.add_argument(
        '--fixed-edge-capacity', type=float,
        default=NOMINAL_EDGE_CAPACITY)
    parser.add_argument(
        '--edge-capacity-ceiling', type=float,
        default=EDGE_CAPACITY_CEILING)
    parser.add_argument(
        '--cloud-capacity', type=float, default=CLOUD_CAPACITY)
    parser.add_argument(
        '--stress-edge-capacity', type=float,
        default=STRESS_EDGE_CAPACITY)
    parser.add_argument(
        '--stress-capacity-target-cv', type=float,
        default=STRESS_CAPACITY_TARGET_CV)
    parser.add_argument('--mc-seed', type=int, default=20260719)
    return parser.parse_args()


def main():
    args = parse_args()
    _validate_design(args)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    trace_path = _resolve_file(
        args.trace_input,
        [
            Path('data/MAjobinput.csv'),
            Path('data/processed/MAjobinput.csv'),
            Path('MAjobinput.csv'),
        ],
        'aggregate workflow trace')
    forecast_path = _resolve_file(
        args.forecast_input,
        [
            Path('data/lambda.csv'),
            Path('data/processed/lambda.csv'),
            Path('lambda.csv'),
        ],
        'forecast load trace')
    scenario_path = _resolve_python_source(
        'multiagent.scenarios.simple_reference',
        args.scenario_file,
        [
            Path('multiagent/scenarios/simple_reference.py'),
            Path('../multiagent/scenarios/simple_reference.py'),
            Path('simple_reference.py'),
        ],
        'scenario source')
    environment_path = _resolve_python_source(
        'multiagent.environment',
        args.environment_file,
        [
            Path('multiagent/environment.py'),
            Path('../multiagent/environment.py'),
            Path('environment.py'),
        ],
        'environment source')
    newcore_path = _resolve_python_source(
        'multiagent.newcore',
        args.newcore_file,
        [
            Path('multiagent/newcore.py'),
            Path('../multiagent/newcore.py'),
            Path('newcore.py'),
        ],
        'world/core source')
    maddpg_path = _resolve_python_source(
        'maddpg.trainer.maddpg',
        args.maddpg_file,
        [
            Path('maddpg/trainer/maddpg.py'),
            Path('../maddpg/trainer/maddpg.py'),
            Path('maddpg.py'),
        ],
        'MADDPG source')
    train_path = _resolve_file(
        args.train_file, [Path('train.py')], 'training driver')
    run_all_path = _resolve_file(
        args.run_all_file, [Path('run_all.py')], 'experiment runner')
    plot_path = _resolve_file(
        args.plot_file, [Path('plot_new.py')], 'paper plotter')
    workflow_manifest_path = _resolve_file(
        args.workflow_manifest_file,
        [Path('generate_workflow_manifest.py')],
        'workflow manifest generator')

    audit_path = Path(__file__).resolve()
    _require_declared_constant(
        audit_path, 'AUDIT_PROTOCOL', args.expected_protocol)
    _require_declared_constant(
        audit_path, 'AUDIT_VERSION', AUDIT_VERSION)
    _require_declared_constant(
        train_path, 'TRAINING_PROTOCOL', args.expected_protocol)
    _require_declared_constant(
        train_path, 'REVIEWER_EXTENSION', EXPECTED_REVIEWER_EXTENSION)
    _require_declared_constant(
        run_all_path, 'EXPECTED_TRAIN_PROTOCOL', args.expected_protocol)
    _require_declared_constant(
        run_all_path, 'PIPELINE_VERSION', EXPECTED_PIPELINE_VERSION)
    _require_declared_constant(
        run_all_path, 'CAPACITY_STRESS_DESIGN_VERSION',
        CAPACITY_STRESS_DESIGN_VERSION)
    _require_declared_constant(
        plot_path, 'EXPECTED_PROTOCOL', args.expected_protocol)
    _require_declared_constant(
        plot_path, 'PLOT_VERSION', EXPECTED_PLOT_VERSION)
    _require_declared_constant(
        plot_path, 'CAPACITY_STRESS_DESIGN_VERSION',
        CAPACITY_STRESS_DESIGN_VERSION)
    _require_declared_constant(
        workflow_manifest_path, 'MANIFEST_PROTOCOL',
        EXPECTED_MANIFEST_PROTOCOL)
    _require_declared_constant(
        scenario_path, 'AGENT_COUNT', AGENT_COUNT)
    _require_declared_constant(
        scenario_path, 'WORKFLOWS_PER_AGENT', WORKFLOWS_PER_AGENT)
    _require_declared_constant(
        scenario_path, 'DEFAULT_EDGE_CAPACITY', NOMINAL_EDGE_CAPACITY)
    _require_declared_constant(
        scenario_path, 'DEFAULT_EDGE_CAPACITY_CEILING',
        EDGE_CAPACITY_CEILING)
    _require_declared_constant(
        scenario_path, 'DEFAULT_CLOUD_CAPACITY', CLOUD_CAPACITY)

    for script_path in [train_path, run_all_path]:
        _require_argument_default(
            script_path, '--max-episode-len',
            DECISION_SLOTS_PER_EPISODE)
        _require_argument_default(
            script_path, '--forecast-periods', FORECAST_PERIODS)
        _require_argument_default(
            script_path, '--periodic-eval-episodes', 0)
        _require_argument_default(
            script_path, '--fixed-edge-capacity', NOMINAL_EDGE_CAPACITY)
        _require_argument_default(
            script_path, '--edge-capacity-ceiling', EDGE_CAPACITY_CEILING)
        _require_argument_default(
            script_path, '--cloud-capacity', CLOUD_CAPACITY)
    _require_argument_default(
        train_path, '--save-best-checkpoint', False)
    _require_argument_default(
        run_all_path, '--stress-edge-capacity', STRESS_EDGE_CAPACITY)
    _require_argument_default(
        run_all_path, '--stress-capacity-target-cv',
        STRESS_CAPACITY_TARGET_CV)

    _require_source_markers(
        train_path,
        [
            'if int(args.forecast_periods) != 288:',
            'if int(args.periodic_eval_episodes) != 0:',
            'if bool(args.save_best_checkpoint):',
            'if held_out_periods != 144:',
            "'periodic_heldout_evaluation': False",
            "'reported_checkpoint': 'final'",
        ])
    _require_source_markers(
        run_all_path,
        [
            'if int(args.forecast_periods) != 288:',
            'if int(args.periodic_eval_episodes) != 0:',
            "command.append('--no-save-best-checkpoint')",
            "'periodic_heldout_evaluation': False",
            "'reported_checkpoint': 'final'",
        ])
    _require_source_markers(
        plot_path,
        [
            "manifest.get('reported_checkpoint') != 'final'",
            "manifest.get('periodic_heldout_evaluation', True)",
            "int(manifest.get('forecast_periods', -1)) != 288",
            "int(metadata.get('held_out_decision_periods', -1)) != 144",
        ])
    _require_source_markers(
        scenario_path,
        [
            'batch_stride = records_per_slot + 1',
            'row_index = (basic_index + agent_index * '
            'WORKFLOWS_PER_AGENT + j)',
            'len(set(record_indices)) != records_per_slot',
        ])
    _require_no_augmented_assignment(
        scenario_path, '_load_next_workflow_batch', 'basic_index')
    _require_source_markers(
        workflow_manifest_path,
        [
            'DECISION_SLOTS_PER_EPISODE = 25',
            'WORKFLOWS_PER_EPISODE = (WORKFLOWS_PER_DECISION_SLOT * '
            'DECISION_SLOTS_PER_EPISODE)',
            "'records_per_episode': WORKFLOWS_PER_EPISODE",
            'len(set(indices))',
        ])

    columns = ['jobname', 'startindex', 'endindex', 'instnum']
    frame = pd.read_csv(trace_path, header=None, names=columns)
    if len(frame) < TRACE_RECORDS:
        raise ValueError(
            'Aggregate trace must contain at least %d rows; found %d.'
            % (TRACE_RECORDS, len(frame)))
    frame = frame.iloc[:TRACE_RECORDS].copy()
    for column in ['startindex', 'endindex', 'instnum']:
        frame[column] = pd.to_numeric(frame[column], errors='coerce')
    invalid = int(frame[
        ['startindex', 'endindex', 'instnum']
    ].isna().any(axis=1).sum())
    if invalid:
        raise ValueError(
            'The first %d aggregate records contain %d invalid numeric rows.'
            % (TRACE_RECORDS, invalid))
    if bool((frame['instnum'] <= 0).any()):
        raise ValueError('Trace contains non-positive instnum values')

    inverted_mask = frame['endindex'] < frame['startindex']
    inverted_indices = np.flatnonzero(
        inverted_mask.to_numpy()).astype(int)
    inverted_count = int(inverted_mask.sum())
    frame['canonical_startindex'] = np.minimum(
        frame['startindex'], frame['endindex'])
    frame['canonical_endindex'] = np.maximum(
        frame['startindex'], frame['endindex'])
    frame['interval_was_reversed'] = inverted_mask.astype(bool)

    training = frame.iloc[:TRAINING_TRACE_RECORDS]
    evaluation = frame.iloc[
        TRAINING_TRACE_RECORDS:TRACE_RECORDS]
    instance_cap = float(np.quantile(training['instnum'], 0.99))
    transformed = np.maximum(
        1.0,
        np.rint(
            np.minimum(
                frame['instnum'].to_numpy(dtype=np.float64),
                instance_cap) * 0.25))

    demand_series, first_numeric_row, last_numeric_row = (
        _read_demand_series(forecast_path))
    if len(demand_series) < MIN_FORECAST_RECORDS:
        raise ValueError(
            'Forecast trace needs at least %d numeric observations; found %d.'
            % (MIN_FORECAST_RECORDS, len(demand_series)))
    forecast, realized, lag, history_count = (
        _deterministic_ridge_forecast(
            demand_series, args.forecast_periods))
    split = args.forecast_periods // 2
    if (
            split != TRAINING_FORECAST_PERIODS
            or args.forecast_periods - split != HELD_OUT_FORECAST_PERIODS):
        raise RuntimeError(
            'Forecast split is not the required 144 training + 144 held-out '
            'periods.')
    forecast_mae = float(np.mean(np.abs(forecast - realized)))
    forecast_correlation = _finite_correlation(forecast, realized)
    header_equivalence = _audit_header_equivalence(demand_series)
    workflow_indexing_audit = {
        'training': _audit_workflow_split(
            0, TRAINING_TRACE_RECORDS, 'training'),
        'held_out_evaluation': _audit_workflow_split(
            TRAINING_TRACE_RECORDS, TRACE_RECORDS,
            'held_out_evaluation'),
    }

    data_sources = {
        'aggregate_workflow_trace': _source_entry(trace_path),
        'forecast_load_trace': _source_entry(forecast_path),
    }
    released_scripts = {
        'train.py': _source_entry(train_path),
        'run_all.py': _source_entry(run_all_path),
        'plot_new.py': _source_entry(plot_path),
        'reproducibility_audit.py': _source_entry(audit_path),
        'generate_workflow_manifest.py': _source_entry(
            workflow_manifest_path),
    }
    script_dir = run_all_path.parent
    for name in [
            'scheduler_benchmark.py', 'sup_scheduler.py',
            'prepare_alibaba_trace.py']:
        path = script_dir / name
        if path.is_file():
            released_scripts[name] = _source_entry(path)
    runtime_sources = {
        'scenario': _source_entry(scenario_path),
        'environment': _source_entry(environment_path),
        'newcore': _source_entry(newcore_path),
        'maddpg': _source_entry(maddpg_path),
    }
    manifest_path = output_dir / 'reproducibility_manifest.json'
    partial_outputs = [
        output_dir / 'audited_workflow_trace_first_10000.csv',
        output_dir / 'audited_aligned_forecast_periods.csv',
        output_dir / 'reproducibility_parameter_table.csv',
    ]
    if (
            not manifest_path.exists()
            and any(path.exists() for path in partial_outputs)):
        raise RuntimeError(
            'Existing reproducibility output is missing its manifest. '
            'Refusing to overwrite incomplete audit artifacts; use a new '
            'output directory.')
    _validate_existing_manifest(
        manifest_path, data_sources, runtime_sources, released_scripts)

    normalized_trace_path = (
        output_dir / 'audited_workflow_trace_first_10000.csv')
    frame[
        [
            'jobname', 'startindex', 'endindex',
            'canonical_startindex', 'canonical_endindex',
            'interval_was_reversed', 'instnum',
        ]
    ].to_csv(normalized_trace_path, index=False)

    aligned_path = output_dir / 'audited_aligned_forecast_periods.csv'
    pd.DataFrame({
        'period_index': np.arange(args.forecast_periods, dtype=int),
        'protocol_split': [
            'training' if index < split else 'held_out'
            for index in range(args.forecast_periods)],
        'deterministic_forecast': forecast,
        'realized_aggregate_demand': realized,
    }).to_csv(aligned_path, index=False)

    payload = {
        'reproducibility_protocol': AUDIT_PROTOCOL,
        'audit_version': AUDIT_VERSION,
        'audit_scope': (
            'read-only preflight of inputs, protocol constants, temporal '
            'alignment, final-only checkpoint policy, fixed capacity design, '
            'and SHA-256 source/input identity'),
        'created_with_python': platform.python_version(),
        'platform': platform.platform(),
        'data': data_sources,
        'runtime_sources': {
            'scenario': runtime_sources['scenario'],
            'environment': runtime_sources['environment'],
            'newcore': runtime_sources['newcore'],
            'maddpg': runtime_sources['maddpg'],
            'released_scripts': released_scripts,
        },
        'source_protocol_audit': {
            'training_protocol': args.expected_protocol,
            'reviewer_extension': EXPECTED_REVIEWER_EXTENSION,
            'pipeline_version': EXPECTED_PIPELINE_VERSION,
            'plot_version': EXPECTED_PLOT_VERSION,
            'capacity_stress_design_version':
                CAPACITY_STRESS_DESIGN_VERSION,
            'workflow_manifest_protocol': EXPECTED_MANIFEST_PROTOCOL,
            'argparse_defaults_checked': True,
            'final_checkpoint_guards_checked': True,
            'scenario_workflow_index_formula_checked': True,
            'stale_protocols_accepted': False,
        },
        'workflow_construction': {
            'columns': columns,
            'records_used': TRACE_RECORDS,
            'training_records': 'rows 0-7999',
            'held_out_evaluation_records': 'rows 8000-9999',
            'training_record_count': int(len(training)),
            'evaluation_record_count': int(len(evaluation)),
            'instance_winsorization': (
                '99th percentile computed on rows 0-7999 only'),
            'instance_cap': instance_cap,
            'instance_scale': 0.25,
            'transformed_instance_min': float(np.min(transformed)),
            'transformed_instance_mean': float(np.mean(transformed)),
            'transformed_instance_max': float(np.max(transformed)),
            'workflow_indexing_audit': workflow_indexing_audit,
            'interval_endpoint_audit': {
                'reversed_interval_count': inverted_count,
                'reversed_record_indices_first_50': (
                    inverted_indices[:50].tolist()),
                'source_values_modified': False,
                'runtime_effect': (
                    'none in the aggregate MARL surrogate; startindex/endindex '
                    'are provenance while instnum determines relative load'),
                'canonicalization_rule_for_reporting': (
                    'canonical_start=min(startindex,endindex); '
                    'canonical_end=max(startindex,endindex)'),
                'audited_trace_csv': str(normalized_trace_path),
                'audited_trace_sha256': _sha256(normalized_trace_path),
            },
        },
        'decision_period_protocol': {
            'agents': AGENT_COUNT,
            'workflows_per_actor': WORKFLOWS_PER_AGENT,
            'workflows_per_decision_period': WORKFLOWS_PER_DECISION_SLOT,
            'decision_slots_per_episode': int(args.max_episode_len),
            'workflow_record_reads_per_episode': int(
                args.max_episode_len * WORKFLOWS_PER_DECISION_SLOT),
            'unique_workflow_records_per_complete_episode':
                WORKFLOWS_PER_EPISODE,
            'workflow_batch_window_stride': WORKFLOW_BATCH_STRIDE,
            'workflow_batch_semantics': (
                'each decision slot loads a fresh deterministic cyclic '
                '30-record window from the active trace split; exhaustive '
                'indexing audit proves all 750 reads are unique within every '
                'complete 25-slot episode'),
            'aggregate_forecast_values_per_decision_period': 1,
            'aggregate_capacity_values_per_decision_period': 1,
            'provisioning_horizon_slots': int(args.provisioning_horizon),
            'provisioning_horizon_semantics': (
                'two aligned slot entries are prefetched together; each '
                'decision slot consumes its own forecast and capacity entry'),
            'forecast_periods': int(args.forecast_periods),
            'training_periods': int(split),
            'held_out_periods': int(args.forecast_periods - split),
            'alignment': (
                'one fresh 30-workflow batch, one realized aggregate demand, '
                'one causal aggregate forecast, and one capacity value share '
                'the same global decision-slot index'),
        },
        'model_selection_protocol': {
            'training_objective': (
                'transition rewards drive critic and actor optimization'),
            'training_budget_pre_specified': True,
            'reported_checkpoint': 'final',
            'save_best_checkpoint': False,
            'periodic_heldout_evaluation': False,
            'held_out_evaluations_per_seed': 1,
            'held_out_decision_periods': HELD_OUT_FORECAST_PERIODS,
            'held_out_access': (
                'one deterministic evaluation after all optimizer updates'),
            'online_training_reward_used_for_checkpoint_selection': False,
        },
        'forecast_and_mc': {
            'numeric_demand_observations': int(len(demand_series)),
            'minimum_numeric_demand_observations': MIN_FORECAST_RECORDS,
            'first_numeric_csv_row_zero_based': int(first_numeric_row),
            'last_numeric_csv_row_zero_based': int(last_numeric_row),
            'header_reader': (
                'header=None; numeric second column; trim only nonnumeric '
                'boundary rows; interpolate internal missing values'),
            'header_and_no_header_equivalence_audit': header_equivalence,
            'model_history_observations': int(history_count),
            'autoregressive_lag': int(lag),
            'aligned_periods': int(args.forecast_periods),
            'aligned_training_periods': int(split),
            'aligned_held_out_periods': int(args.forecast_periods - split),
            'realized_span': 'final 288 numeric aggregate-demand observations',
            'forecast_profile': _profile(forecast),
            'realized_demand_profile': _profile(realized),
            'forecast_realized_mae': forecast_mae,
            'forecast_realized_correlation': forecast_correlation,
            'aligned_period_csv': str(aligned_path),
            'aligned_period_csv_sha256': _sha256(aligned_path),
            'mc_sample_sizes': [100, 500, 2000, 5000],
            'nominal_mc_samples': 2000,
            'mc_critical_fractile': 29.0 / 30.0,
            'mc_seed': int(args.mc_seed),
        },
        'capacity_design': {
            'design_version': CAPACITY_STRESS_DESIGN_VERSION,
            'nominal_mean_edge_capacity': float(args.fixed_edge_capacity),
            'stress_common_mean_edge_capacity': float(args.stress_edge_capacity),
            'stress_target_temporal_cv': float(
                args.stress_capacity_target_cv),
            'edge_capacity_ceiling': float(args.edge_capacity_ceiling),
            'cloud_capacity': float(args.cloud_capacity),
            'stress_equal_budget_contrast': {
                'fixed_arm': (
                    'PRED_MADDPG, forecast visible, capacity held constant'),
                'forecast_mc_arm': (
                    'MADDPG, same forecast visible, Forecast-MC redistributes '
                    'the same mean capacity over time'),
                'additional_mean_capacity_for_forecast_mc': 0.0,
            },
        },
        'deadline_construction': {
            'model': 'D_j = k * EFT_j',
            'nominal_factor': 2.5,
            'sensitivity_factors': [1.5, 2.0, 2.5, 3.0],
        },
        'random_seeds': {
            'independent_training_seeds': [11, 23, 37, 41, 53],
            'secondary_diagnostic_seeds': [11, 23, 37],
            'mc_seed': int(args.mc_seed),
            'statistical_unit': 'independently initialized training run',
        },
    }

    manifest_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding='utf-8')

    parameter_rows = [
        ('Protocol', AUDIT_PROTOCOL, ''),
        ('Audit version', AUDIT_VERSION, ''),
        ('Agents', AGENT_COUNT, 'actors'),
        ('Workflows per actor per slot', WORKFLOWS_PER_AGENT, 'workflows'),
        ('Workflows per decision slot', WORKFLOWS_PER_DECISION_SLOT, 'workflows'),
        ('Decision slots per episode', args.max_episode_len, 'slots'),
        ('Workflow record reads per episode',
         args.max_episode_len * WORKFLOWS_PER_DECISION_SLOT, 'record reads'),
        ('Unique workflow records per complete episode',
         WORKFLOWS_PER_EPISODE, 'records'),
        ('Workflow window stride', WORKFLOW_BATCH_STRIDE, 'records'),
        ('Training trace records', TRAINING_TRACE_RECORDS, 'records'),
        ('Held-out trace records', HELD_OUT_TRACE_RECORDS, 'records'),
        ('Forecast periods', args.forecast_periods, 'periods'),
        ('Forecast training periods', split, 'periods'),
        ('Forecast held-out periods', args.forecast_periods - split, 'periods'),
        ('Periodic held-out evaluations', 0, 'evaluations during training'),
        ('Final held-out evaluations per seed', 1, 'evaluation'),
        ('Provisioning horizon', args.provisioning_horizon, 'slots'),
        ('Instance cap', instance_cap, 'raw instnum'),
        ('Instance scale', 0.25, 'multiplier'),
        ('Nominal edge-capacity mean', args.fixed_edge_capacity, 'capacity units'),
        ('Stress common edge-capacity mean', args.stress_edge_capacity, 'capacity units'),
        ('Stress capacity target CV', args.stress_capacity_target_cv, 'ratio'),
        ('Edge capacity ceiling', args.edge_capacity_ceiling, 'capacity units'),
        ('Cloud capacity', args.cloud_capacity, 'capacity units'),
        ('MC critical fractile', 29.0 / 30.0, 'probability'),
        ('MC seed', args.mc_seed, ''),
    ]
    pd.DataFrame(
        parameter_rows,
        columns=['parameter', 'value', 'unit']
    ).to_csv(
        output_dir / 'reproducibility_parameter_table.csv',
        index=False)

    if inverted_count:
        print(
            'Trace interval audit: %d record(s) have reversed endpoints; '
            'source rows were retained and canonical endpoints were exported.'
            % inverted_count)
    else:
        print('Trace interval audit: no reversed endpoints found.')
    print(
        'Decision-period audit: 25 slots/episode, 30 fresh workflows/slot, '
        '750 record reads/episode, one aligned forecast and capacity/slot.')
    print(
        'Forecast audit: %d causal predictions aligned with %d realized '
        'aggregate-demand periods (144 training + 144 held out).'
        % (len(forecast), len(realized)))
    print(
        'Forecast CSV audit: headered and headerless encodings preserve the '
        'same numeric series and all 288 aligned results.')
    print(
        'Model-selection audit: no best checkpoint and no periodic held-out '
        'evaluation; the full-budget final checkpoint is evaluated once.')
    print(
        'Source audit: v45 protocol constants, final-only guards, and '
        'SHA-256 fingerprints are consistent.')
    print('Reproducibility audit passed: %s' % output_dir)


if __name__ == '__main__':
    main()
