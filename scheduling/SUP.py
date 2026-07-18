"""Reference implementation of the manuscript's SUP scheduling policy.

The module contains the two deterministic operations in Algorithms 2 and 3:
proportional sub-deadline calculation on a workflow DAG and insertion/swap
selection for a newly arrived activity.
"""

from dataclasses import dataclass, replace
from typing import List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class Activity:
    """A schedulable activity after offloading."""

    activity_id: str
    workflow_id: str
    duration: float
    sub_deadline: float
    ready_at: float = 0.0
    processed: bool = False


@dataclass(frozen=True)
class ScheduleEvaluation:
    """Completion times and feasibility of a single-machine sequence."""

    completion_times: Tuple[float, ...]
    makespan: float
    feasible: bool


def _topological_order(adjacency: np.ndarray) -> List[int]:
    indegree = adjacency.sum(axis=0).astype(int)
    ready = [int(i) for i in np.flatnonzero(indegree == 0)]
    order: List[int] = []
    while ready:
        node = ready.pop(0)
        order.append(node)
        for child in np.flatnonzero(adjacency[node]):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(int(child))
        ready.sort()
    if len(order) != adjacency.shape[0]:
        raise ValueError("partial_order must describe an acyclic workflow")
    return order


def calculate_subdeadlines(
    partial_order: Sequence[Sequence[int]],
    workloads: Sequence[float],
    workflow_deadline: float,
    frequency: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """Calculate EST, EFT, and proportional sub-deadlines (Algorithm 2).

    ``partial_order[i][j] == 1`` means that task ``i`` precedes task ``j``.
    The returned topological order makes the calculation independent of input
    row order.
    """

    adjacency = np.asarray(partial_order, dtype=int)
    workload = np.asarray(workloads, dtype=float)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("partial_order must be a square adjacency matrix")
    if workload.shape != (adjacency.shape[0],):
        raise ValueError("workloads must contain one value per task")
    if np.any(workload < 0) or workflow_deadline <= 0 or frequency <= 0:
        raise ValueError("workloads must be nonnegative; deadline/frequency positive")

    order = _topological_order(adjacency)
    est = np.zeros(len(order), dtype=float)
    eft = np.zeros(len(order), dtype=float)
    for task in order:
        parents = np.flatnonzero(adjacency[:, task])
        est[task] = float(np.max(eft[parents])) if parents.size else 0.0
        eft[task] = est[task] + workload[task] / frequency

    critical_eft = float(np.max(eft))
    if critical_eft <= 0:
        raise ValueError("at least one task must have positive workload")
    subdeadlines = workflow_deadline * eft / critical_eft
    return est, eft, subdeadlines, order


def evaluate_schedule(sequence: Sequence[Activity]) -> ScheduleEvaluation:
    """Evaluate the precedence-ready serial sequence used by Algorithm 3."""

    now = 0.0
    completion: List[float] = []
    feasible = True
    for activity in sequence:
        if activity.duration < 0 or activity.ready_at < 0:
            raise ValueError("duration and ready_at must be nonnegative")
        now = max(now, activity.ready_at) + activity.duration
        completion.append(now)
        feasible = feasible and now <= activity.sub_deadline
    return ScheduleEvaluation(tuple(completion), now, feasible)


def _best_feasible(candidates: Sequence[Sequence[Activity]]) -> List[Activity]:
    feasible = []
    for index, candidate in enumerate(candidates):
        score = evaluate_schedule(candidate)
        if score.feasible:
            feasible.append((score.makespan, index, list(candidate)))
    return min(feasible, default=(0.0, 0, []), key=lambda item: (item[0], item[1]))[2]


def schedule_arrival(
    current: Sequence[Activity], new_activity: Activity
) -> List[Activity]:
    """Insert, then if necessary swap, a new activity (Algorithm 3).

    Insertions before activities from another workflow are evaluated first,
    including the append position. If none is feasible, the policy evaluates
    swaps with unprocessed activities from other workflows. The original
    sequence plus the new activity is retained when no feasible alternative is
    found.
    """

    base = list(current)
    insertions: List[List[Activity]] = []
    for position, activity in enumerate(base):
        if activity.workflow_id != new_activity.workflow_id:
            insertions.append(base[:position] + [new_activity] + base[position:])
    insertions.append(base + [new_activity])
    best = _best_feasible(insertions)
    if best:
        return best

    appended = base + [new_activity]
    swaps: List[List[Activity]] = []
    new_position = len(appended) - 1
    for position, activity in enumerate(base):
        if not activity.processed and activity.workflow_id != new_activity.workflow_id:
            candidate = list(appended)
            candidate[position], candidate[new_position] = (
                candidate[new_position],
                candidate[position],
            )
            swaps.append(candidate)
    return _best_feasible(swaps) or appended


def activities_from_workflow(
    workflow_id: str,
    workloads: Sequence[float],
    subdeadlines: Sequence[float],
    frequency: float,
) -> List[Activity]:
    """Build activities using the durations assumed in Algorithm 2."""

    if frequency <= 0:
        raise ValueError("frequency must be positive")
    if len(workloads) != len(subdeadlines):
        raise ValueError("workloads and subdeadlines must have equal length")
    return [
        Activity(
            activity_id=f"{workflow_id}:{index}",
            workflow_id=workflow_id,
            duration=float(workload) / frequency,
            sub_deadline=float(deadline),
        )
        for index, (workload, deadline) in enumerate(zip(workloads, subdeadlines))
    ]
