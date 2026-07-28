import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve_input(value):
    requested = Path(value).expanduser()
    if requested.is_file():
        return requested.resolve()

    here = Path(__file__).resolve()
    candidates = [
        Path('data/MAjobinput.csv'),
        Path('data/processed/MAjobinput.csv'),
    ]
    for parent in [Path.cwd()] + list(here.parents):
        for candidate in candidates:
            path = parent / candidate
            if path.is_file():
                return path.resolve()
    raise FileNotFoundError(
        'Aggregate workflow input not found: %s' % value)


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Generate an auditable workflow-record manifest matching the '
            'runtime transformations in simple_reference.py.'))
    parser.add_argument(
        '--input', default='data/MAjobinput.csv')
    parser.add_argument(
        '--output-dir', default='data/processed/reproducibility')
    args = parser.parse_args()

    source = _resolve_input(args.input)
    output_dir = Path(args.output_dir).expanduser().resolve()

    columns = ['jobname', 'startindex', 'endindex', 'instnum']
    frame = pd.read_csv(
        source, header=None, names=columns).iloc[:10000].copy()
    if len(frame) != 10000:
        raise ValueError(
            'Exactly 10,000 released records are required for this manifest')

    frame['instnum'] = pd.to_numeric(
        frame['instnum'], errors='raise')
    frame['startindex'] = pd.to_numeric(
        frame['startindex'], errors='raise')
    frame['endindex'] = pd.to_numeric(
        frame['endindex'], errors='raise')
    if bool((frame['instnum'] <= 0).any()):
        raise ValueError(
            'Trace contains non-positive instnum values')

    inverted_mask = (
        frame['endindex'] < frame['startindex'])
    inverted_indices = np.flatnonzero(
        inverted_mask.to_numpy()).astype(int)
    frame['interval_was_reversed'] = (
        inverted_mask.astype(bool))
    frame['canonical_startindex'] = np.minimum(
        frame['startindex'], frame['endindex'])
    frame['canonical_endindex'] = np.maximum(
        frame['startindex'], frame['endindex'])

    cap = float(np.quantile(
        frame.iloc[:8000]['instnum'], 0.99))
    frame['record_index'] = np.arange(len(frame), dtype=int)
    frame['split'] = np.where(
        frame['record_index'] < 8000, 'train', 'held_out_eval')
    frame['raw_instnum'] = frame['instnum'].astype(float)
    frame['winsorized_instnum'] = np.minimum(
        frame['raw_instnum'], cap)
    frame['runtime_instnum'] = np.maximum(
        1.0,
        np.rint(frame['winsorized_instnum'] * 0.25))
    frame['episode_window_stride'] = 31
    frame['records_per_episode'] = 30

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_csv = output_dir / 'workflow_record_manifest.csv'
    frame[
        [
            'record_index', 'split', 'jobname',
            'startindex', 'endindex',
            'canonical_startindex', 'canonical_endindex',
            'interval_was_reversed',
            'raw_instnum', 'winsorized_instnum',
            'runtime_instnum',
            'records_per_episode',
            'episode_window_stride',
        ]
    ].to_csv(manifest_csv, index=False)

    metadata = {
        'source_path': str(source),
        'source_sha256': _sha256(source),
        'manifest_path': str(manifest_csv),
        'manifest_sha256': _sha256(manifest_csv),
        'training_rows': [0, 7999],
        'held_out_evaluation_rows': [8000, 9999],
        'instance_cap_training_p99': cap,
        'instance_scale': 0.25,
        'interval_endpoint_audit': {
            'reversed_interval_count': int(
                inverted_mask.sum()),
            'reversed_record_indices_first_50': (
                inverted_indices[:50].tolist()),
            'source_values_modified': False,
            'canonicalization_rule_for_reporting': (
                'canonical_start=min(startindex,endindex); '
                'canonical_end=max(startindex,endindex)'),
            'runtime_note': (
                'The aggregate MARL surrogate retains start/end as '
                'provenance fields; workload construction uses instnum.'),
        },
        'agents': 6,
        'workflows_per_agent': 5,
        'records_per_episode': 30,
        'episode_window_stride': 31,
        'note': (
            'Deadlines are not stored here. train.py constructs D_j = k * '
            'EFT_j at reset time so deadline sensitivity uses identical '
            'workflow records and only changes k.'),
    }
    (output_dir / 'workflow_manifest_metadata.json').write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding='utf-8')
    print('Generated workflow manifest: %s' % output_dir)


if __name__ == '__main__':
    main()
