import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


MANIFEST_PROTOCOL = 'reviewer-complete-eft-v45'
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


def _episode_record_indices(range_start, range_end, first_batch_index):
    """Mirror simple_reference.py without importing the training stack."""
    available = int(range_end) - int(range_start)
    if available < WORKFLOWS_PER_DECISION_SLOT:
        raise ValueError(
            'Workflow split contains %d records but one decision slot '
            'requires %d.' % (available, WORKFLOWS_PER_DECISION_SLOT))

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


def _audit_split_indexing(range_start, range_end, label):
    """Exhaustively audit every cyclic episode start in one trace split."""
    available = int(range_end) - int(range_start)
    offset_span = available - WORKFLOWS_PER_DECISION_SLOT + 1
    if offset_span <= 0:
        raise ValueError('%s split is too short for one workflow batch' % label)

    reachable_starts = {
        int(range_start)
        + (batch_index * WORKFLOW_BATCH_STRIDE) % offset_span
        for batch_index in range(offset_span)
    }
    if len(reachable_starts) != offset_span:
        raise RuntimeError(
            '%s split does not visit every valid workflow-batch start.'
            % label)

    minimum_unique = WORKFLOWS_PER_EPISODE
    maximum_unique = 0
    for first_batch_index in range(offset_span):
        indices = _episode_record_indices(
            range_start, range_end, first_batch_index)
        unique_count = len(set(indices))
        minimum_unique = min(minimum_unique, unique_count)
        maximum_unique = max(maximum_unique, unique_count)
        if (
                len(indices) != WORKFLOWS_PER_EPISODE
                or unique_count != WORKFLOWS_PER_EPISODE
                or min(indices) < range_start
                or max(indices) >= range_end):
            raise RuntimeError(
                '%s workflow indexing failed at episode batch index %d: '
                'reads=%d unique=%d bounds=[%d,%d].'
                % (
                    label, first_batch_index, len(indices), unique_count,
                    min(indices), max(indices)))

    return {
        'split': label,
        'row_range_half_open': [int(range_start), int(range_end)],
        'valid_batch_start_count': int(offset_span),
        'all_valid_batch_starts_reachable': True,
        'episode_start_positions_exhaustively_checked': int(offset_span),
        'record_reads_per_episode': WORKFLOWS_PER_EPISODE,
        'minimum_unique_records_per_episode': int(minimum_unique),
        'maximum_unique_records_per_episode': int(maximum_unique),
        'all_episode_reads_within_split': True,
    }


def _validate_existing_output(metadata_path, manifest_csv, source_sha256):
    """Refuse to silently overwrite a stale or inconsistent manifest."""
    if not metadata_path.exists() and not manifest_csv.exists():
        return
    if not metadata_path.is_file() or not manifest_csv.is_file():
        raise RuntimeError(
            'Existing workflow-manifest output is incomplete; use a new '
            'output directory or remove the incomplete output explicitly.')
    try:
        existing = json.loads(metadata_path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            'Existing workflow manifest metadata is unreadable: %s' % exc)

    expected = {
        'manifest_protocol': MANIFEST_PROTOCOL,
        'source_sha256': source_sha256,
        'generator_source_sha256': _sha256(Path(__file__).resolve()),
        'records_per_decision_slot': WORKFLOWS_PER_DECISION_SLOT,
        'decision_slots_per_episode': DECISION_SLOTS_PER_EPISODE,
        'records_per_episode': WORKFLOWS_PER_EPISODE,
        'episode_window_stride': WORKFLOW_BATCH_STRIDE,
    }
    for key, value in expected.items():
        if existing.get(key) != value:
            raise RuntimeError(
                'Existing workflow manifest has %s=%r; current protocol '
                'requires %r. Use a new output directory.'
                % (key, existing.get(key), value))
    recorded_manifest_hash = existing.get('manifest_sha256')
    actual_manifest_hash = _sha256(manifest_csv)
    if recorded_manifest_hash != actual_manifest_hash:
        raise RuntimeError(
            'Existing workflow manifest CSV does not match its recorded '
            'SHA-256. Refusing to overwrite inconsistent audit output.')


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
        source, header=None, names=columns).iloc[:TRACE_RECORDS].copy()
    if len(frame) != TRACE_RECORDS:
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
        frame.iloc[:TRAINING_TRACE_RECORDS]['instnum'], 0.99))
    frame['record_index'] = np.arange(len(frame), dtype=int)
    frame['split'] = np.where(
        frame['record_index'] < TRAINING_TRACE_RECORDS,
        'train', 'held_out_eval')
    frame['raw_instnum'] = frame['instnum'].astype(float)
    frame['winsorized_instnum'] = np.minimum(
        frame['raw_instnum'], cap)
    frame['runtime_instnum'] = np.maximum(
        1.0,
        np.rint(frame['winsorized_instnum'] * 0.25))
    frame['records_per_decision_slot'] = WORKFLOWS_PER_DECISION_SLOT
    frame['decision_slots_per_episode'] = DECISION_SLOTS_PER_EPISODE
    frame['episode_window_stride'] = WORKFLOW_BATCH_STRIDE
    frame['records_per_episode'] = WORKFLOWS_PER_EPISODE

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_csv = output_dir / 'workflow_record_manifest.csv'
    metadata_path = output_dir / 'workflow_manifest_metadata.json'
    source_sha256 = _sha256(source)
    _validate_existing_output(
        metadata_path, manifest_csv, source_sha256)

    indexing_audit = {
        'training': _audit_split_indexing(
            0, TRAINING_TRACE_RECORDS, 'training'),
        'held_out_evaluation': _audit_split_indexing(
            TRAINING_TRACE_RECORDS, TRACE_RECORDS,
            'held_out_evaluation'),
    }
    frame[
        [
            'record_index', 'split', 'jobname',
            'startindex', 'endindex',
            'canonical_startindex', 'canonical_endindex',
            'interval_was_reversed',
            'raw_instnum', 'winsorized_instnum',
            'runtime_instnum',
            'records_per_decision_slot',
            'decision_slots_per_episode',
            'records_per_episode',
            'episode_window_stride',
        ]
    ].to_csv(manifest_csv, index=False)

    metadata = {
        'manifest_protocol': MANIFEST_PROTOCOL,
        'source_path': str(source),
        'source_sha256': source_sha256,
        'generator_source_sha256': _sha256(Path(__file__).resolve()),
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
        'agents': AGENT_COUNT,
        'workflows_per_agent_per_slot': WORKFLOWS_PER_AGENT,
        'records_per_decision_slot': WORKFLOWS_PER_DECISION_SLOT,
        'decision_slots_per_episode': DECISION_SLOTS_PER_EPISODE,
        'records_per_episode': WORKFLOWS_PER_EPISODE,
        'episode_window_stride': WORKFLOW_BATCH_STRIDE,
        'indexing_formula': (
            'basic_index = split_start + (batch_index * 31) % '
            '(split_size - 30 + 1); actor a reads '
            'basic_index + 5*a through basic_index + 5*a + 4'),
        'workflow_indexing_audit': indexing_audit,
        'note': (
            'Deadlines are not stored here. train.py constructs D_j = k * '
            'EFT_j at reset time so deadline sensitivity uses identical '
            'workflow records and only changes k.'),
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding='utf-8')
    print('Generated workflow manifest: %s' % output_dir)


if __name__ == '__main__':
    main()
