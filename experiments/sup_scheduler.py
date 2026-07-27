"""SUP scheduling module for the reconstructed-DAG study.

Implements the scheduling-stage logic described by manuscript Algorithms 2–3.
It is intentionally separate from the aggregate MARL surrogate, which does not
execute task-level DAG ordering.
"""

from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import heapq
import math


@dataclass(frozen=True)
class Activity:
    task_id: str
    workflow_id: str
    workload: float
    predecessors: Tuple[str, ...] = ()
    sub_deadline: float = math.inf


@dataclass(frozen=True)
class ScheduledActivity:
    task_id: str
    workflow_id: str
    machine_id: int
    start: float
    finish: float
    sub_deadline: float


@dataclass(frozen=True)
class ScheduleEvaluation:
    feasible: bool
    makespan: float
    entries: Tuple[ScheduledActivity, ...]


def topological_order(activities: Sequence[Activity]) -> List[str]:
    """Deterministic Kahn topological order."""
    by_id = {a.task_id: a for a in activities}
    if len(by_id) != len(activities):
        raise ValueError("Duplicate task_id values are not allowed")

    indegree: Dict[str, int] = {task_id: 0 for task_id in by_id}
    children: Dict[str, List[str]] = {task_id: [] for task_id in by_id}

    for activity in activities:
        for parent in activity.predecessors:
            if parent not in by_id:
                raise ValueError(
                    "Task %s references missing predecessor %s"
                    % (activity.task_id, parent))
            indegree[activity.task_id] += 1
            children[parent].append(activity.task_id)

    ready = [task_id for task_id, degree in indegree.items() if degree == 0]
    heapq.heapify(ready)
    order: List[str] = []

    while ready:
        task_id = heapq.heappop(ready)
        order.append(task_id)
        for child in sorted(children[task_id]):
            indegree[child] -= 1
            if indegree[child] == 0:
                heapq.heappush(ready, child)

    if len(order) != len(activities):
        raise ValueError("Workflow graph contains a cycle")
    return order


def compute_subdeadlines(
    activities: Sequence[Activity],
    workflow_deadline: float,
    frequency: float = 1.0,
) -> Dict[str, Activity]:
    """Algorithm 2: EST/EFT then proportional sub-deadlines."""
    if workflow_deadline <= 0:
        raise ValueError("workflow_deadline must be positive")
    if frequency <= 0:
        raise ValueError("frequency must be positive")
    if not activities:
        return {}

    by_id = {a.task_id: a for a in activities}
    order = topological_order(activities)
    eft: Dict[str, float] = {}

    for task_id in order:
        activity = by_id[task_id]
        est = max((eft[p] for p in activity.predecessors), default=0.0)
        duration = max(float(activity.workload), 0.0) / float(frequency)
        eft[task_id] = est + duration

    critical_eft = max(eft.values())
    if critical_eft <= 0:
        raise ValueError("At least one activity must have positive workload")

    scale = float(workflow_deadline) / critical_eft
    return {
        task_id: replace(by_id[task_id], sub_deadline=scale * eft[task_id])
        for task_id in order
    }


def evaluate_sequence(
    sequence: Sequence[str],
    activities: Mapping[str, Activity],
    machine_count: int,
) -> ScheduleEvaluation:
    """Dispatch candidate sequence to least-busy identical machines."""
    if machine_count <= 0:
        raise ValueError("machine_count must be positive")
    if len(set(sequence)) != len(sequence):
        return ScheduleEvaluation(False, math.inf, ())

    machine_available = [0.0] * int(machine_count)
    finish_by_task: Dict[str, float] = {}
    entries: List[ScheduledActivity] = []

    for task_id in sequence:
        activity = activities.get(task_id)
        if activity is None:
            return ScheduleEvaluation(False, math.inf, ())
        if any(parent not in finish_by_task for parent in activity.predecessors):
            return ScheduleEvaluation(False, math.inf, ())

        parent_finish = max(
            (finish_by_task[parent] for parent in activity.predecessors),
            default=0.0)
        machine_id = min(
            range(machine_count),
            key=lambda idx: (machine_available[idx], idx))
        start = max(machine_available[machine_id], parent_finish)
        finish = start + max(float(activity.workload), 0.0)

        entries.append(ScheduledActivity(
            task_id=activity.task_id,
            workflow_id=activity.workflow_id,
            machine_id=machine_id,
            start=start,
            finish=finish,
            sub_deadline=float(activity.sub_deadline),
        ))
        finish_by_task[task_id] = finish
        machine_available[machine_id] = finish

        if finish > float(activity.sub_deadline) + 1e-12:
            return ScheduleEvaluation(
                False, max(machine_available), tuple(entries))

    return ScheduleEvaluation(
        True,
        max(machine_available) if entries else 0.0,
        tuple(entries))


def _is_better(
    candidate: ScheduleEvaluation,
    best: Optional[ScheduleEvaluation],
) -> bool:
    if not candidate.feasible:
        return False
    return best is None or candidate.makespan < best.makespan - 1e-12


def sup_insert_activity(
    current_sequence: Sequence[str],
    new_task_id: str,
    activities: Mapping[str, Activity],
    machine_count: int,
    processed_task_ids: Iterable[str] = (),
) -> Tuple[List[str], ScheduleEvaluation]:
    """Algorithm 3: insertion first, then swap fallback."""
    if new_task_id not in activities:
        raise KeyError("Unknown activity %s" % new_task_id)
    if new_task_id in current_sequence:
        raise ValueError("new_task_id already exists in the schedule")

    new_activity = activities[new_task_id]
    processed = set(processed_task_ids)

    best_sequence: Optional[List[str]] = None
    best_eval: Optional[ScheduleEvaluation] = None

    # Try insertion before activities from different workflows.
    for position, existing_id in enumerate(current_sequence):
        existing = activities[existing_id]
        if existing.workflow_id == new_activity.workflow_id:
            continue
        candidate = list(current_sequence)
        candidate.insert(position, new_task_id)
        evaluation = evaluate_sequence(candidate, activities, machine_count)
        if _is_better(evaluation, best_eval):
            best_sequence, best_eval = candidate, evaluation

    # Also consider appending after the current scheme.
    appended = list(current_sequence) + [new_task_id]
    appended_eval = evaluate_sequence(appended, activities, machine_count)
    if _is_better(appended_eval, best_eval):
        best_sequence, best_eval = appended, appended_eval

    if best_sequence is not None and best_eval is not None:
        return best_sequence, best_eval

    # If insertion finds no feasible scheme, swap A' with an unprocessed
    # activity from another workflow.
    swap_best_sequence: Optional[List[str]] = None
    swap_best_eval: Optional[ScheduleEvaluation] = None
    new_index = len(appended) - 1

    for position, existing_id in enumerate(current_sequence):
        existing = activities[existing_id]
        if existing.workflow_id == new_activity.workflow_id:
            continue
        if existing_id in processed:
            continue

        candidate = list(appended)
        candidate[position], candidate[new_index] = (
            candidate[new_index], candidate[position])
        evaluation = evaluate_sequence(candidate, activities, machine_count)
        if _is_better(evaluation, swap_best_eval):
            swap_best_sequence, swap_best_eval = candidate, evaluation

    if swap_best_sequence is not None and swap_best_eval is not None:
        return swap_best_sequence, swap_best_eval

    return appended, appended_eval


def schedule_arrivals_sup(
    arrival_order: Sequence[str],
    activities: Mapping[str, Activity],
    machine_count: int,
) -> Tuple[List[str], ScheduleEvaluation]:
    """Repeatedly apply Algorithm 3 to a topologically valid arrival stream."""
    sequence: List[str] = []
    evaluation = ScheduleEvaluation(True, 0.0, ())
    for task_id in arrival_order:
        sequence, evaluation = sup_insert_activity(
            sequence, task_id, activities, machine_count)
    return sequence, evaluation


def prepare_workflow_subdeadlines(
    activities: Sequence[Activity],
    workflow_deadlines: Mapping[str, float],
    frequency: float = 1.0,
) -> Dict[str, Activity]:
    """Apply Algorithm 2 independently to each workflow."""
    grouped: Dict[str, List[Activity]] = {}
    for activity in activities:
        grouped.setdefault(activity.workflow_id, []).append(activity)

    result: Dict[str, Activity] = {}
    for workflow_id, group in grouped.items():
        if workflow_id not in workflow_deadlines:
            raise KeyError(
                "Missing workflow deadline for %s" % workflow_id)
        result.update(compute_subdeadlines(
            group,
            workflow_deadlines[workflow_id],
            frequency=frequency))
    return result
