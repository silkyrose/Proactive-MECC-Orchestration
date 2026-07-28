import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from sup_scheduler import (
    Activity,
    compute_subdeadlines,
    schedule_arrivals_sup,
    topological_order,
)


SEEDS = [11, 23, 37, 41, 53]
SCHEDULERS = ['SUP', 'HEFT', 'EDF']


def _resolve_trace_path(explicit=None):
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(
                'Trace input not found: %s' % path)
        return path

    here = Path(__file__).resolve()
    candidates = []
    for parent in here.parents:
        candidates.extend([
            parent / 'data' / 'MAjobinput.csv',
            parent / 'data' / 'processed' / 'MAjobinput.csv',
        ])
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        'Could not locate data/MAjobinput.csv or '
        'data/processed/MAjobinput.csv. Pass --trace-input explicitly.')


def _read_trace(path):
    columns = ['jobname', 'startindex', 'endindex', 'instnum']
    frame = pd.read_csv(
        path, header=None, names=columns).iloc[:10000].copy()
    if len(frame) < 10000:
        raise ValueError(
            'Scheduler benchmark requires at least 10,000 trace rows')
    frame['instnum'] = pd.to_numeric(
        frame['instnum'], errors='coerce')
    frame['startindex'] = pd.to_numeric(
        frame['startindex'], errors='coerce')
    frame['endindex'] = pd.to_numeric(
        frame['endindex'], errors='coerce')
    frame = frame.interpolate().bfill().ffill()
    return frame


def _workflow_from_row(
        row, workflow_id, instance_cap,
        instance_scale, deadline_factor):
    """Reconstruct one deterministic five-task fork-join DAG.

    The aggregate trace supplies a workflow-level instance count rather than
    task-level dependencies.  For the scheduling-only study, each workflow is
    decomposed using the same disclosed template:

        t0 -> {t1, t2} -> t3 -> t4

    Task workloads sum to the winsorized/scaled aggregate instance count.
    """
    raw = float(row['instnum'])
    scaled = max(
        1.0,
        round(min(raw, instance_cap) * instance_scale))
    base_seconds = scaled * 1e-4

    fractions = [0.15, 0.20, 0.25, 0.20, 0.20]
    predecessors = [
        (),
        ('t0',),
        ('t0',),
        ('t1', 't2'),
        ('t3',),
    ]

    activities = []
    for index, fraction in enumerate(fractions):
        task_id = '%s_t%d' % (workflow_id, index)
        parents = tuple(
            '%s_%s' % (workflow_id, parent)
            for parent in predecessors[index])
        activities.append(Activity(
            task_id=task_id,
            workflow_id=workflow_id,
            workload=base_seconds * fraction,
            predecessors=parents,
        ))

    # Critical-path EFT for the disclosed template.
    critical_path = (
        fractions[0]
        + max(fractions[1], fractions[2])
        + fractions[3]
        + fractions[4]
    ) * base_seconds
    workflow_deadline = max(
        critical_path * float(deadline_factor),
        critical_path + 1e-9)
    return compute_subdeadlines(
        activities,
        workflow_deadline=workflow_deadline,
        frequency=1.0)


def _children_map(activities):
    children = {
        task_id: []
        for task_id in activities}
    for task_id, activity in activities.items():
        for parent in activity.predecessors:
            children[parent].append(task_id)
    return children


def _ready_order(
        activities, priority):
    remaining = set(activities)
    finished = set()
    order = []
    while remaining:
        ready = [
            task_id
            for task_id in remaining
            if all(
                parent in finished
                for parent
                in activities[task_id].predecessors)
        ]
        if not ready:
            raise ValueError(
                'Reconstructed DAG contains a cycle')
        ready.sort(
            key=lambda task_id: priority(task_id))
        selected = ready[0]
        order.append(selected)
        remaining.remove(selected)
        finished.add(selected)
    return order


def _edf_order(activities):
    return _ready_order(
        activities,
        priority=lambda task_id: (
            float(activities[task_id].sub_deadline),
            task_id))


def _heft_order(activities):
    children = _children_map(activities)
    rank = {}

    def upward(task_id):
        if task_id in rank:
            return rank[task_id]
        tail = max(
            (upward(child)
             for child in children[task_id]),
            default=0.0)
        rank[task_id] = (
            float(activities[task_id].workload)
            + tail)
        return rank[task_id]

    for task_id in activities:
        upward(task_id)

    return _ready_order(
        activities,
        priority=lambda task_id: (
            -rank[task_id],
            float(activities[task_id].sub_deadline),
            task_id))


def _sup_order(activities, machine_count):
    # Interleave the deterministic topological streams of all workflows to
    # emulate concurrent arrivals without depending on dictionary order.
    grouped = {}
    for task_id, activity in activities.items():
        grouped.setdefault(
            activity.workflow_id, {})[task_id] = activity

    streams = []
    for workflow_id in sorted(grouped):
        group = list(grouped[workflow_id].values())
        streams.append(topological_order(group))

    arrival = []
    for stage in range(
            max(len(stream) for stream in streams)):
        for stream in streams:
            if stage < len(stream):
                arrival.append(stream[stage])

    sequence, _ = schedule_arrivals_sup(
        arrival_order=arrival,
        activities=activities,
        machine_count=int(machine_count))
    return sequence


def _complete_schedule(
        order, activities, machine_count):
    machine_available = [0.0] * int(machine_count)
    finish_by_task = {}
    entries = []

    for task_id in order:
        activity = activities[task_id]
        if any(
                parent not in finish_by_task
                for parent in activity.predecessors):
            raise ValueError(
                'Scheduler produced a non-topological sequence')

        parent_finish = max(
            (
                finish_by_task[parent]
                for parent in activity.predecessors
            ),
            default=0.0)

        best = None
        for machine_id in range(machine_count):
            start = max(
                machine_available[machine_id],
                parent_finish)
            finish = (
                start
                + float(activity.workload))
            candidate = (
                finish, start, machine_id)
            if best is None or candidate < best:
                best = candidate

        finish, start, machine_id = best
        machine_available[machine_id] = finish
        finish_by_task[task_id] = finish
        entries.append({
            'task_id': task_id,
            'workflow_id':
                activity.workflow_id,
            'machine_id': machine_id,
            'start': start,
            'finish': finish,
            'deadline':
                float(activity.sub_deadline),
            'workload':
                float(activity.workload),
        })

    return entries


def _metrics(entries, machine_count):
    if not entries:
        return {
            'makespan_seconds': 0.0,
            'task_deadline_miss_ratio': 0.0,
            'workflow_deadline_miss_ratio': 0.0,
            'mean_positive_lateness_seconds': 0.0,
            'machine_utilization': 0.0,
        }

    makespan = max(item['finish'] for item in entries)
    task_lateness = [
        max(
            item['finish'] - item['deadline'],
            0.0)
        for item in entries
    ]
    task_miss = [
        value > 1e-12
        for value in task_lateness]

    workflow_miss = {}
    for item, missed in zip(entries, task_miss):
        workflow_miss[item['workflow_id']] = (
            workflow_miss.get(
                item['workflow_id'], False)
            or bool(missed))

    total_work = sum(
        item['workload'] for item in entries)
    positive = [
        value for value in task_lateness
        if value > 0.0]

    return {
        'makespan_seconds': float(makespan),
        'task_deadline_miss_ratio': float(
            np.mean(task_miss)),
        'workflow_deadline_miss_ratio': float(
            np.mean(list(
                workflow_miss.values()))),
        'mean_positive_lateness_seconds': float(
            np.mean(positive)
            if positive else 0.0),
        'machine_utilization': float(
            total_work
            / max(
                machine_count * makespan,
                1e-12)),
    }


def _t_critical(n):
    values = {
        2: 12.706,
        3: 4.303,
        4: 3.182,
        5: 2.776,
        6: 2.571,
        7: 2.447,
        8: 2.365,
        9: 2.306,
        10: 2.262,
    }
    return values.get(n, 1.96)


def _summary(values):
    values = np.asarray(
        values, dtype=np.float64)
    n = len(values)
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
        'n': int(n),
        'mean': mean,
        'sd': sd,
        'ci95_low': mean - half,
        'ci95_high': mean + half,
        'median': float(median),
        'q1': float(q1),
        'q3': float(q3),
        'iqr': float(q3 - q1),
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Reconstructed-DAG comparison of SUP, HEFT and EDF.'))
    parser.add_argument('--trace-input', default=None)
    parser.add_argument(
        '--output-dir',
        default='./learning_curves/scheduler_benchmark')
    parser.add_argument(
        '--seeds',
        default='11,23,37,41,53')
    parser.add_argument(
        '--workflows-per-seed',
        type=int,
        default=200)
    parser.add_argument(
        '--workflows-per-batch',
        type=int,
        default=10)
    parser.add_argument(
        '--machine-count',
        type=int,
        default=8)
    parser.add_argument(
        '--deadline-factor',
        type=float,
        default=2.5)
    args = parser.parse_args()

    seeds = [
        int(item.strip())
        for item in args.seeds.split(',')
        if item.strip()]
    if not seeds:
        raise ValueError('At least one seed is required')
    if args.machine_count <= 0:
        raise ValueError('--machine-count must be positive')
    if args.workflows_per_batch <= 0:
        raise ValueError(
            '--workflows-per-batch must be positive')

    trace_path = _resolve_trace_path(
        args.trace_input)
    frame = _read_trace(trace_path)
    training_instances = frame.iloc[:8000]['instnum']
    instance_cap = float(
        np.quantile(training_instances, 0.99))
    eval_frame = frame.iloc[8000:10000].reset_index(drop=True)

    output_dir = Path(
        args.output_dir).resolve()
    output_dir.mkdir(
        parents=True, exist_ok=True)

    batch_rows = []
    seed_rows = []

    for seed in seeds:
        rng = np.random.RandomState(seed + 700000)
        count = min(
            int(args.workflows_per_seed),
            len(eval_frame))
        indices = rng.choice(
            len(eval_frame),
            size=count,
            replace=False)

        per_scheduler = {
            scheduler: []
            for scheduler in SCHEDULERS}

        for batch_index, start in enumerate(
                range(
                    0, count,
                    int(args.workflows_per_batch))):
            selected = indices[
                start:
                start + int(args.workflows_per_batch)]
            activities = {}
            for local_index, row_index in enumerate(selected):
                workflow_id = (
                    'seed%d_b%d_w%d'
                    % (
                        seed,
                        batch_index,
                        local_index))
                activities.update(
                    _workflow_from_row(
                        eval_frame.iloc[int(row_index)],
                        workflow_id,
                        instance_cap=instance_cap,
                        instance_scale=0.25,
                        deadline_factor=
                            float(args.deadline_factor)))

            for scheduler in SCHEDULERS:
                if scheduler == 'SUP':
                    order = _sup_order(
                        activities,
                        machine_count=int(args.machine_count))
                elif scheduler == 'HEFT':
                    order = _heft_order(activities)
                else:
                    order = _edf_order(activities)

                entries = _complete_schedule(
                    order,
                    activities,
                    machine_count=
                        int(args.machine_count))
                metrics = _metrics(
                    entries,
                    machine_count=
                        int(args.machine_count))
                row = {
                    'seed': int(seed),
                    'batch_index':
                        int(batch_index),
                    'scheduler': scheduler,
                    'workflow_count':
                        int(len(selected)),
                }
                row.update(metrics)
                batch_rows.append(row)
                per_scheduler[scheduler].append(
                    metrics)

        for scheduler in SCHEDULERS:
            row = {
                'seed': int(seed),
                'scheduler': scheduler,
            }
            for key in [
                    'makespan_seconds',
                    'task_deadline_miss_ratio',
                    'workflow_deadline_miss_ratio',
                    'mean_positive_lateness_seconds',
                    'machine_utilization']:
                row[key] = float(np.mean([
                    item[key]
                    for item
                    in per_scheduler[scheduler]
                ]))
            seed_rows.append(row)

    summary_rows = []
    metric_names = [
        'makespan_seconds',
        'task_deadline_miss_ratio',
        'workflow_deadline_miss_ratio',
        'mean_positive_lateness_seconds',
        'machine_utilization',
    ]
    for scheduler in SCHEDULERS:
        scheduler_rows = [
            row for row in seed_rows
            if row['scheduler'] == scheduler]
        for metric in metric_names:
            stats = _summary([
                row[metric]
                for row in scheduler_rows])
            summary_rows.append({
                'scheduler': scheduler,
                'metric': metric,
                **stats,
            })

    pd.DataFrame(batch_rows).to_csv(
        output_dir
        / 'scheduler_batch_level.csv',
        index=False)
    pd.DataFrame(seed_rows).to_csv(
        output_dir
        / 'scheduler_seed_level.csv',
        index=False)
    pd.DataFrame(summary_rows).to_csv(
        output_dir
        / 'scheduler_summary.csv',
        index=False)

    metadata = {
        'trace_input': str(trace_path),
        'trace_records': 'held-out rows 8000-9999',
        'seeds': seeds,
        'workflows_per_seed':
            int(args.workflows_per_seed),
        'workflows_per_batch':
            int(args.workflows_per_batch),
        'machine_count':
            int(args.machine_count),
        'deadline_factor':
            float(args.deadline_factor),
        'instance_winsorization':
            'training rows 0-7999, 99th percentile',
        'instance_scale': 0.25,
        'reconstructed_dag_template':
            't0 -> {t1,t2} -> t3 -> t4',
        'task_workload_fractions':
            [0.15, 0.20, 0.25, 0.20, 0.20],
        'scope': (
            'Scheduling-only reconstructed-DAG study. '
            'It is separate from the aggregate MARL surrogate.'),
        'schedulers': {
            'SUP':
                'Algorithms 2-3 insertion/swap implementation',
            'HEFT':
                'upward-rank ready-list scheduling on identical machines',
            'EDF':
                'earliest-subdeadline topological list scheduling',
        },
    }
    (
        output_dir
        / 'scheduler_benchmark_metadata.json'
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False),
        encoding='utf-8')

    print(
        'Scheduler benchmark completed: %s'
        % output_dir)


if __name__ == '__main__':
    main()
