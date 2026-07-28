import argparse
import hashlib
import importlib.util
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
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
    for parent in [here.parent] + list(here.parents):
        for candidate in candidates:
            path = parent / candidate
            if path.is_file():
                return path.resolve()
    raise FileNotFoundError(
        '%s not found. Checked: %s'
        % (label, candidates))


def _source_entry(path):
    return {
        'path': str(path),
        'size_bytes': int(path.stat().st_size),
        'sha256': _sha256(path),
    }


def _resolve_python_source(
        module_name, explicit, candidates, label):
    if explicit:
        return _resolve_file(
            explicit, candidates, label)

    # Prefer deterministic repository paths.  This avoids importing package
    # initializers merely to locate a source file (and therefore avoids Gym's
    # unrelated deprecation banner during the audit).
    try:
        return _resolve_file(
            None, candidates, label)
    except FileNotFoundError:
        pass

    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, AttributeError, ValueError):
        spec = None
    if (
            spec is not None
            and spec.origin
            and spec.origin not in ['built-in', 'frozen']):
        path = Path(spec.origin).resolve()
        if path.is_file():
            return path

    here = Path(__file__).resolve()
    filename = Path(candidates[0]).name
    for parent in list(here.parents)[:5]:
        matches = sorted(
            parent.glob('**/' + filename))
        for path in matches:
            text = str(path).replace('\\', '/')
            if module_name.split('.')[-1] in path.stem:
                return path.resolve()
            if 'environment' in module_name and path.name == 'environment.py':
                return path.resolve()
            if 'maddpg.trainer' in module_name and '/maddpg/trainer/' in text:
                return path.resolve()
    raise FileNotFoundError(
        '%s not found for module %s' % (label, module_name))


def main():
    parser = argparse.ArgumentParser(
        description='Validate and fingerprint the released experiment inputs.')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--trace-input', default=None)
    parser.add_argument('--forecast-input', default=None)
    parser.add_argument('--scenario-file', default=None)
    parser.add_argument('--environment-file', default=None)
    parser.add_argument('--maddpg-file', default=None)
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    trace_path = _resolve_file(
        args.trace_input,
        [
            Path('data/MAjobinput.csv'),
            Path('data/processed/MAjobinput.csv'),
        ],
        'aggregate workflow trace')
    forecast_path = _resolve_file(
        args.forecast_input,
        [Path('data/processed/lambda.csv')],
        'forecast load trace')
    scenario_path = _resolve_python_source(
        'multiagent.scenarios.simple_reference',
        args.scenario_file,
        [
            Path('multiagent/scenarios/simple_reference.py'),
            Path('../multiagent/scenarios/simple_reference.py'),
        ],
        'scenario source')
    environment_path = _resolve_python_source(
        'multiagent.environment',
        args.environment_file,
        [
            Path('multiagent/environment.py'),
            Path('../multiagent/environment.py'),
        ],
        'environment source')
    maddpg_path = _resolve_python_source(
        'maddpg.trainer.maddpg',
        args.maddpg_file,
        [
            Path('maddpg/trainer/maddpg.py'),
            Path('../maddpg/trainer/maddpg.py'),
        ],
        'MADDPG source')

    columns = ['jobname', 'startindex', 'endindex', 'instnum']
    frame = pd.read_csv(
        trace_path, header=None, names=columns).iloc[:10000].copy()
    if len(frame) != 10000:
        raise ValueError(
            'The released aggregate trace must contain at least 10,000 rows; '
            'found %d' % len(frame))

    for column in ['startindex', 'endindex', 'instnum']:
        frame[column] = pd.to_numeric(frame[column], errors='coerce')
    invalid = int(frame[
        ['startindex', 'endindex', 'instnum']
    ].isna().any(axis=1).sum())
    if invalid:
        raise ValueError(
            'The first 10,000 aggregate records contain %d invalid numeric rows'
            % invalid)
    if bool((frame['instnum'] <= 0).any()):
        raise ValueError('Trace contains non-positive instnum values')

    # Some released aggregate records encode the two interval endpoints in
    # reverse order.  The aggregate MARL runtime uses ``instnum`` for workload
    # construction and retains start/end only as trace provenance fields, so
    # reversed endpoints must be audited rather than treated as a fatal error.
    inverted_mask = frame['endindex'] < frame['startindex']
    inverted_indices = np.flatnonzero(
        inverted_mask.to_numpy()).astype(int)
    inverted_count = int(inverted_mask.sum())

    frame['canonical_startindex'] = np.minimum(
        frame['startindex'], frame['endindex'])
    frame['canonical_endindex'] = np.maximum(
        frame['startindex'], frame['endindex'])
    frame['interval_was_reversed'] = inverted_mask.astype(bool)

    training = frame.iloc[:8000]
    evaluation = frame.iloc[8000:10000]
    instance_cap = float(np.quantile(training['instnum'], 0.99))
    transformed = np.maximum(
        1.0,
        np.rint(
            np.minimum(frame['instnum'].to_numpy(dtype=float), instance_cap)
            * 0.25))

    forecast = pd.read_csv(forecast_path)
    if forecast.shape[1] < 2:
        forecast = pd.read_csv(forecast_path, header=None)
    if forecast.shape[1] < 2:
        raise ValueError(
            'Forecast trace must contain an index and load column')
    loads = pd.to_numeric(
        forecast.iloc[:, 1], errors='coerce').interpolate().bfill().ffill()
    if len(loads) < 48 or bool(loads.isna().any()):
        raise ValueError(
            'Forecast trace must contain at least 48 valid load observations')

    script_dir = Path(__file__).resolve().parent
    released_scripts = {}
    for name in [
            'train.py', 'run_all.py', 'plot_new.py',
            'scheduler_benchmark.py', 'sup_scheduler.py',
            'prepare_alibaba_trace.py',
            'generate_workflow_manifest.py']:
        path = script_dir / name
        if path.is_file():
            released_scripts[name] = _source_entry(path)

    normalized_trace_path = (
        output_dir / 'audited_workflow_trace_first_10000.csv')
    frame[
        [
            'jobname',
            'startindex',
            'endindex',
            'canonical_startindex',
            'canonical_endindex',
            'interval_was_reversed',
            'instnum',
        ]
    ].to_csv(normalized_trace_path, index=False)

    payload = {
        'reproducibility_protocol': 'reviewer-complete-eft-v40',
        'created_with_python': platform.python_version(),
        'platform': platform.platform(),
        'data': {
            'aggregate_workflow_trace': _source_entry(trace_path),
            'forecast_load_trace': _source_entry(forecast_path),
        },
        'runtime_sources': {
            'scenario': _source_entry(scenario_path),
            'environment': _source_entry(environment_path),
            'maddpg': _source_entry(maddpg_path),
            'released_scripts': released_scripts,
        },
        'workflow_construction': {
            'columns': columns,
            'records_used': 10000,
            'interval_endpoint_audit': {
                'reversed_interval_count': inverted_count,
                'reversed_record_indices_first_50': (
                    inverted_indices[:50].tolist()),
                'source_values_modified': False,
                'runtime_effect': (
                    'none in the aggregate MARL surrogate; startindex/endindex '
                    'are retained as provenance fields while instnum determines '
                    'the workflow load'),
                'canonicalization_rule_for_reporting': (
                    'canonical_start=min(startindex,endindex); '
                    'canonical_end=max(startindex,endindex)'),
                'audited_trace_csv': str(normalized_trace_path),
                'audited_trace_sha256': _sha256(normalized_trace_path),
            },
            'training_records': 'rows 0-7999',
            'held_out_evaluation_records': 'rows 8000-9999',
            'training_record_count': int(len(training)),
            'evaluation_record_count': int(len(evaluation)),
            'agents': 6,
            'workflows_per_agent_per_episode': 5,
            'records_per_episode': 30,
            'episode_window_stride': 31,
            'instance_winsorization': '99th percentile computed on rows 0-7999 only',
            'instance_cap': instance_cap,
            'instance_scale': 0.25,
            'transformed_instance_min': float(np.min(transformed)),
            'transformed_instance_mean': float(np.mean(transformed)),
            'transformed_instance_max': float(np.max(transformed)),
        },
        'deadline_construction': {
            'model': 'D_j = k * EFT_j',
            'nominal_factor': 2.5,
            'sensitivity_factors': [1.5, 2.0, 2.5, 3.0],
            'eft_definition': (
                'single-workflow service-time proxy using the same edge '
                'communication and queue/computation equations at the common '
                'nominal fixed-edge capacity'),
        },
        'forecast_and_mc': {
            'forecast_records': int(len(loads)),
            'forecast_min': float(loads.min()),
            'forecast_mean': float(loads.mean()),
            'forecast_max': float(loads.max()),
            'mc_sample_sizes': [100, 500, 2000, 5000],
            'mc_critical_fractile': 29.0 / 30.0,
            'mc_seed': 20260719,
        },
        'random_seeds': {
            'independent_training_seeds': [11, 23, 37, 41, 53],
            'secondary_diagnostic_seeds': [11, 23, 37],
            'statistical_unit': 'independently initialized training run',
        },
    }

    (output_dir / 'reproducibility_manifest.json').write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding='utf-8')

    parameter_rows = [
        ('Protocol', 'reviewer-complete-eft-v40', ''),
        ('Agents', 6, 'agents'),
        ('Workflows per agent', 5, 'workflows/episode'),
        ('Training records', 8000, 'records'),
        ('Held-out records', 2000, 'records'),
        ('Instance cap', instance_cap, 'raw instnum'),
        ('Instance scale', 0.25, 'multiplier'),
        ('Nominal deadline factor', 2.5, 'EFT multiplier'),
        ('Fixed edge capacity', 800.0, 'capacity units'),
        ('Edge capacity ceiling', 1500.0, 'capacity units'),
        ('Cloud capacity', 6000.0, 'capacity units'),
        ('MC critical fractile', 29.0 / 30.0, 'probability'),
        ('MC seed', 20260719, ''),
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
    print('Reproducibility audit passed: %s' % output_dir)


if __name__ == '__main__':
    main()
