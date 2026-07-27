import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


ALIASES = {
    'jobname': ['jobname', 'job_name', 'job', 'workflow', 'workflow_id'],
    'startindex': ['startindex', 'start_index', 'start', 'start_time'],
    'endindex': ['endindex', 'end_index', 'end', 'end_time'],
    'instnum': ['instnum', 'instance_num', 'instances', 'instance_count'],
}


def _sha256(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest


def _find_column(frame, explicit, canonical):
    if explicit:
        if explicit not in frame.columns:
            raise ValueError(
                'Column %r not found for %s' % (explicit, canonical))
        return explicit
    lower = {str(column).lower(): column for column in frame.columns}
    for alias in ALIASES[canonical]:
        if alias.lower() in lower:
            return lower[alias.lower()]
    raise ValueError(
        'Could not infer %s column. Pass --%s-column explicitly.'
        % (canonical, canonical.replace('_', '-')))


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Convert an aggregate Alibaba-derived workflow CSV into the exact '
            'four-column file consumed by simple_reference.py. The script does '
            'not invent DAG edges or deadlines.'))
    parser.add_argument('--input', required=True)
    parser.add_argument(
        '--output', default='data/processed/MAjobinput.csv')
    parser.add_argument('--jobname-column', default=None)
    parser.add_argument('--startindex-column', default=None)
    parser.add_argument('--endindex-column', default=None)
    parser.add_argument('--instnum-column', default=None)
    parser.add_argument('--limit', type=int, default=10000)
    args = parser.parse_args()

    source = Path(args.input).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if args.limit < 10000:
        raise ValueError(
            '--limit must be at least 10000 for the released split')

    # First try a header-aware read. If the file is already the released
    # four-column format, fall back to the canonical no-header interpretation.
    frame = pd.read_csv(source)
    if frame.shape[1] == 4 and not any(
            str(column).lower() in sum(ALIASES.values(), [])
            for column in frame.columns):
        frame = pd.read_csv(
            source, header=None,
            names=['jobname', 'startindex', 'endindex', 'instnum'])

    mapping = {
        'jobname': _find_column(
            frame, args.jobname_column, 'jobname'),
        'startindex': _find_column(
            frame, args.startindex_column, 'startindex'),
        'endindex': _find_column(
            frame, args.endindex_column, 'endindex'),
        'instnum': _find_column(
            frame, args.instnum_column, 'instnum'),
    }

    selected = frame[
        [
            mapping['jobname'],
            mapping['startindex'],
            mapping['endindex'],
            mapping['instnum'],
        ]
    ].copy()
    selected.columns = [
        'jobname', 'startindex', 'endindex', 'instnum']

    selected['jobname'] = selected['jobname'].astype(str).str.strip()
    for column in ['startindex', 'endindex', 'instnum']:
        selected[column] = pd.to_numeric(
            selected[column], errors='coerce')

    selected = selected.dropna(
        subset=['jobname', 'startindex', 'endindex', 'instnum'])
    selected = selected[
        (selected['jobname'] != '')
        & (selected['instnum'] > 0)
    ].copy()

    # Preserve aggregate records whose interval endpoints are reversed.  The
    # released canonical four-column file stores ordered endpoints, while the
    # provenance metadata records exactly how many rows were swapped.
    reversed_mask = (
        selected['endindex'] < selected['startindex'])
    reversed_count = int(reversed_mask.sum())
    original_start = selected.loc[
        reversed_mask, 'startindex'].copy()
    selected.loc[
        reversed_mask, 'startindex'] = selected.loc[
            reversed_mask, 'endindex'].to_numpy()
    selected.loc[
        reversed_mask, 'endindex'] = original_start.to_numpy()

    selected = selected.sort_values(
        ['startindex', 'endindex', 'jobname'],
        kind='mergesort').drop_duplicates(
            subset=['jobname', 'startindex', 'endindex'],
            keep='first')

    if len(selected) < 10000:
        raise ValueError(
            'Only %d valid records remain; at least 10,000 are required'
            % len(selected))

    selected = selected.iloc[:args.limit].copy()
    output.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output, header=False, index=False)

    metadata = {
        'source_path': str(source),
        'source_sha256': _sha256(source),
        'output_path': str(output),
        'output_sha256': _sha256(output),
        'column_mapping': mapping,
        'filtering': [
            'drop missing jobname/start/end/instnum',
            'swap startindex/endindex when endindex < startindex',
            'require instnum > 0',
            'stable sort by startindex, endindex, jobname',
            'deduplicate identical jobname/start/end records',
        ],
        'reversed_interval_rows_swapped': reversed_count,
        'records_written': int(len(selected)),
        'header_written': False,
    }
    (output.with_suffix(
        output.suffix + '.provenance.json')
    ).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding='utf-8')
    print('Prepared trace: %s' % output)


if __name__ == '__main__':
    main()
