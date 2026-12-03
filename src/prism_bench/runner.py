# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The job lifecycle around a scenario: `run_job` runs one job on every rank under the
timing protocol of docs/timing-protocol.md and writes its record,
`check_requirements` fails every rank when any rank lacks a requirement,
`rank_layout` places a rank in the group of its role and target, `neighbor_effect`
compares a neighbor job's passes, and `precise_sleep` is the sleep scenarios call."""

import errno
import gzip
import heapq
import importlib.util
import json
import logging
import os
import re
import shutil
import signal
import socket
import sys
import threading
import time
import traceback
from array import array
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from functools import partial
from itertools import groupby
from pathlib import Path
from string import Template
from typing import Any, Literal, NamedTuple, TypeVar, get_args

from pydantic import BaseModel, ValidationError

from prism_bench import pathcheck
from prism_bench.clock import Clock, MonotonicClock, wall_offset
from prism_bench.command import run_bounded
from prism_bench.dist.calibrate import Calibration, calibrate, on_rank0
from prism_bench.dist.comm import (
    FINISH_CAP_S,
    CollectiveMismatch,
    Comm,
    RankLost,
    connect,
    finish_timeout_s,
    rdzv_timeout_s,
)
from prism_bench.dist.context import (
    HOST_CHECKED,
    ContextConflict,
    Host,
    RankContext,
    clock_domain,
    host_of,
    placement_error,
)
from prism_bench.errors import (
    ErrorKind,
    PrismError,
    RequirementMissing,
    ScenarioError,
    StepFailed,
    Terminated,
    UsageError,
    call_each,
    error_chain,
    error_notes,
    error_words,
    fd_exhaustion,
    model_error,
    noted,
    require_utf8,
    strongest,
)
from prism_bench.hostfiles import host_listing, host_value
from prism_bench.measure import (
    NestedSpanError,
    RankPhase,
    Recorder,
    SlowOp,
    SpanKind,
)
from prism_bench.output import flush_out, keep_code, out
from prism_bench.plan.model import JobSpec, NeighborSpec
from prism_bench.record import (
    LEAD_VAR,
    CacheInfo,
    ChildIo,
    ChildRecord,
    ClientCounters,
    ClientIdleUse,
    ErrorInfo,
    FailedPhase,
    HistogramRecord,
    IntervalRecord,
    MountState,
    NeighborEffect,
    NodeCounters,
    NodeFacts,
    Pass,
    PerRankRecord,
    PhaseRecord,
    Property,
    RankDetailRecord,
    RanksFile,
    RanksInfo,
    RanksPhaseRecord,
    RevisitRecord,
    RevisitTally,
    Role,
    RunRecord,
    ScanLatency,
    ScanRecord,
    ScanTally,
    SlowOpRecord,
    TargetInfo,
    TeardownState,
    TimingInfo,
    ToolInfo,
    WritebackError,
    new_run_id,
    raw_file_name,
    rpcs_counted,
    tool_info,
    write_record,
    write_side_file,
)
from prism_bench.scenarios import load_scenario
from prism_bench.scenarios.base import (
    Json,
    Mount,
    ParamsBase,
    PhaseSpec,
    Requirement,
    RunContext,
    Scenario,
    Store,
    workload_for,
)
from prism_bench.stats import (
    DirectionShare,
    FioHistogram,
    FoldedOps,
    PhaseResult,
    choose_method,
    fold_ops,
    nearest_rank,
    rank_details,
    reduce_phase,
    stonewall_loads,
)
from prism_bench.storage.cache import (
    CachePolicy,
    Cursor,
    Prepared,
    baseline_sync,
    pmap,
    prepare,
    revalidate,
    run_drop_hook,
    sync_filesystems,
)
from prism_bench.storage.capabilities import probe_mounts
from prism_bench.storage.clientstats import (
    ClientReading,
    client_delta,
    copy_offload,
    mount_state_delta,
    nfs_mount_points,
    node_delta,
    node_facts,
    read_client,
    read_mount_ops,
    read_node,
    read_proc_io,
    read_statfs,
    used_ops,
    with_per_call,
)
from prism_bench.storage.faults import (
    Fault,
    classify,
    close_fault,
    missing,
    retry_listed,
    stat_size,
    storage_failed,
)
from prism_bench.storage.posix import (
    MOUNTINFO,
    IoError,
    MountEntry,
    close_deferred,
    direct_io_supported,
    known_target,
    mount_entry,
    require_mountinfo,
    target_info,
)
from prism_bench.toolchain import node_tools
from prism_bench.units import format_rate
from prism_bench.verdict import (
    MARKS,
    Failure,
    Finding,
    Held,
    Tallied,
    fold,
    merge,
    outcome,
    printed_words,
)

log = logging.getLogger(__name__)

PrepareCache = Callable[[CachePolicy, Sequence[str], Sequence[int] | None], Prepared]
"""The signature of `storage.cache.prepare`, which `run_job` calls before each phase."""

_SPIN_NS = 200_000
# Guess: a broadcast reaches the last rank within twice the time the start
# calibration's barrier release took to reach every rank, and 1 ms covers a rank
# that wakes late. A rank that misses its instant only starts late, and the phase's
# skew bound records it.
_RELEASE_LEAD_NS = 1_000_000
_MONOTONIC = MonotonicClock()
_RUNNING_CALLS: list[threading.Thread] = []
_UNSET_VAR = re.compile(r"\$\{(\w+)\}")
SLOW_OPS_PER_PHASE = 32
"""How many of its slowest ops, over every rank, a phase record keeps."""
GPU_PROBE_S = 30.0
"""How long the `gpu` requirement waits for `nvidia-smi -L`, which can hang while a
GPU has fallen off the bus, before it reads whether the host has a GPU as unknown."""

M = TypeVar("M", bound=BaseModel)

PER_RANK_SCENARIOS = frozenset(
    {
        "selftest.sleep",
        "metadata.create",
        "metadata.delete",
        "metadata.list",
        "metadata.mkdir",
        "metadata.mkdir_tree",
        "metadata.rename",
        "metadata.stat",
        "data.read",
        "data.write",
        "fio.job",
    }
)
"""The scenarios a job with a neighbor, a target list, or `node_sweep` may run. Each
touches only its own rank's files, or its peers' files on the same target, and calls
`ctx.comm` only in the teardown of a `layout=shared` metadata run, which such a job
rejects (inferred from the scenario modules). A target list or a neighbor gives each
group of ranks its own rank 0 over the one job-wide `ctx.comm`, so a scenario that
coordinates through `ctx.comm` by rank would see two rank 0s, and when only some
ranks act, as under `node_sweep` or in a neighbor job's passes, a collective in a
scenario method would deadlock. None declares a co-phase (`PhaseSpec.window`),
because the runner splits only single phases between node groups and passes."""


class Slot(NamedTuple):
    """Where one rank runs in a job. A group is the ranks that share a role and a
    target. `group_rank` and `group_size` are the rank's index and the rank count in
    its group, and `target_index` points into `RunRecord.targets`."""

    role: Role
    group_rank: int
    group_size: int
    target_index: int


def _role_targets(
    target: str | list[str], neighbor: NeighborSpec | None
) -> tuple[list[str], list[str]]:
    """Return the victim's and the neighbor's target lists. A neighbor without its
    own target, or a job without a neighbor, uses the victim's."""
    victim = [target] if isinstance(target, str) else target
    if neighbor is None or neighbor.target is None:
        return victim, victim
    nb = neighbor.target
    return victim, [nb] if isinstance(nb, str) else nb


def rank_layout(rank: RankContext, job: JobSpec | None) -> Slot:
    """Return the slot of `rank` in `job`, or in a run without a job file when None.
    Pure. Without a neighbor every rank is a victim. Under `separate_nodes` the job
    ranks below `world_size - neighbor.ranks` are victims, and under `same_nodes`
    the local ranks below `(world_size - neighbor.ranks) // num_nodes` on every
    node. The k-th node of a role, counted from 0 in node order, uses entry
    `k % len(list)` of that role's target list, the target's index is its place
    among the distinct paths of both lists in first-seen order, and a group ranks
    its members by node, then by local rank."""
    if job is None:
        return Slot("victim", rank.rank, rank.world_size, 0)
    nb = job.neighbor
    lists = dict(zip(get_args(Role), _role_targets(job.target, nb)))
    distinct = list(dict.fromkeys(lists["victim"] + lists["neighbor"]))
    victims = rank.world_size - (0 if nb is None else nb.ranks)
    victim_nodes = victims // rank.local_world_size

    def place(node: int, local: int) -> tuple[Role, int]:
        role: Role = "victim"
        k = node
        if nb is not None and nb.placement == "separate_nodes":
            if node >= victim_nodes:
                role, k = "neighbor", node - victim_nodes
        elif nb is not None and local >= victims // rank.num_nodes:
            role = "neighbor"
        paths = lists[role]
        return role, distinct.index(paths[k % len(paths)])

    places = [
        place(node, local)
        for node in range(rank.num_nodes)
        for local in range(rank.local_world_size)
    ]
    me = rank.node_rank * rank.local_world_size + rank.local_rank
    mine = places[me]
    return Slot(mine[0], places[:me].count(mine), places.count(mine), mine[1])


def common_promises(
    mounts: Collection[Mount],
    held_open: bool = False,
    declared: Collection[Property] = (),
) -> frozenset[Property]:
    """Return the properties that `coord.promised` gives every `Mount` of `mounts`, each
    distinct mount of the job's ranks once, with `held_open`, which the runner hands
    each rank's scenario as `RunContext.promises` without it. Whether a property holds
    between two clients depends on both mounts, as mount.lustre(8) keeps `flock`
    coherent only among clients that all mount with it, so one client's mount that lacks
    a promise takes it from the run. `declared` holds the properties that the site
    declares for the job's targets, which a mount of class `other` promises."""
    # coord imports the runner through workers.
    from prism_bench.scenarios.coord import promised

    return frozenset(
        p
        for p in get_args(Property)
        if all(promised(p, fs, options, held_open, declared) for fs, options in mounts)
    )


def _invalid(message: str) -> UsageError:
    return UsageError(ErrorKind.VALIDATION, message)


def check_job(
    scenario: Scenario[Any],
    params: BaseModel,
    target: str | list[str],
    job: JobSpec | None,
) -> tuple[Scenario[Any], BaseModel] | None:
    """Return the neighbor of `job` as its scenario and its params, whose
    `duration_s` is `lead_s` plus the victim's `duration_s` plus `tail_s`, or None
    without a neighbor.

    Raises `UsageError` with kind `validation` (exit 2) for a `target` that is not
    `job.target` or, without a job, is a list, a victim or neighbor target list
    without two distinct paths, a victim or neighbor scenario outside
    `PER_RANK_SCENARIOS` with a
    neighbor, a target list, or `node_sweep`, a `layout=shared` metadata run or a
    run with `scan_rate` with a target list or a neighbor, and in a neighbor job for
    a `metadata.stat` run with `revisit_s` in either role, `neighbor.ranks` not
    below `ranks`, a victim without `duration_s`, a neighbor scenario without a
    `duration_s` param or whose params set it, invalid neighbor params,
    `node_sweep` on either role, a scenario with other than one measured phase, a
    victim with `keep=true`, a `data.write` victim with `dataset_dir`, and under
    `same_nodes` two roles that read one `dataset_dir`, one `cold` and one
    `warm`."""
    _check_targets(target, job)
    listed = isinstance(target, list)
    nb = None if job is None else job.neighbor
    if listed or getattr(params, "node_sweep", None) is not None or nb is not None:
        _check_per_rank([scenario.name] + ([] if nb is None else [nb.scenario]))
    neighbor = None
    if job is not None and nb is not None:
        # A revisit run sets its own phase lengths, so it can neither give a
        # neighbor its duration_s nor take one. Checked first, so this reason wins.
        if getattr(params, "revisit_s", None) or nb.params.get("revisit_s"):
            raise _invalid("metadata.stat revisit_s needs no neighbor")
        neighbor = _neighbor_run(nb, job.ranks, params)
    for s, p in [(scenario, params)] + ([] if neighbor is None else [neighbor]):
        _check_role(s, p, listed, nb is not None)
    if nb is not None and neighbor is not None:
        _check_pass_state([(scenario, params), neighbor], nb.placement)
    return neighbor


def _check_targets(target: str | list[str], job: JobSpec | None) -> None:
    # `rank_layout` groups ranks by `job.target`, so `target` must be that list.
    if job is not None and target != job.target:
        raise _invalid(f"target is not job {job.job_id}'s target")
    if isinstance(target, list) and job is None:
        raise _invalid("a target list needs a job")
    if isinstance(target, list) and len(set(target)) < 2:
        raise _invalid("a target list needs two distinct paths")
    # A neighbor's list takes the victim's rule, since the canary of `prism remote
    # submit` runs each target list of a plan as a victim's.
    nb = None if job is None else job.neighbor
    if nb is not None and isinstance(nb.target, list) and len(set(nb.target)) < 2:
        raise _invalid("a neighbor target list needs two distinct paths")


def _check_per_rank(names: list[str]) -> None:
    for name in names:
        if name not in PER_RANK_SCENARIOS:
            raise _invalid(
                f"scenario {name} cannot run with a neighbor, a target list, or "
                "node_sweep"
            )


def _neighbor_run(
    nb: NeighborSpec, ranks: int, victim_params: BaseModel
) -> tuple[Scenario[Any], BaseModel]:
    """Return the neighbor's scenario and its params, `duration_s` set by the runner."""
    if nb.ranks >= ranks:
        raise _invalid("neighbor.ranks must be below ranks")
    victim_s = getattr(victim_params, "duration_s", None)
    if victim_s is None:
        raise _invalid("a neighbor job needs duration_s on the victim")
    neighbor = load_scenario(nb.scenario)()
    if "duration_s" not in neighbor.Params.model_fields:
        raise _invalid(f"neighbor scenario {nb.scenario} has no duration_s")
    if "duration_s" in nb.params:
        raise _invalid("the runner sets the neighbor's duration_s")
    nb_params = validate_model(
        neighbor.Params,
        {**nb.params, "duration_s": nb.lead_s + victim_s + nb.tail_s},
        f"params for neighbor {nb.scenario}",
    )
    return neighbor, nb_params


def _check_role(
    scenario: Scenario[Any], params: BaseModel, listed: bool, with_neighbor: bool
) -> None:
    shared = getattr(params, "layout", None) == "shared"
    if (listed or with_neighbor) and shared and scenario.name.startswith("metadata."):
        raise _invalid("metadata layout=shared needs one target and no neighbor")
    # Each group paces its own scans, so a job with two groups would run scan_rate
    # once per group while its record calls scan_rate the whole job's rate.
    if (listed or with_neighbor) and getattr(params, "scan_rate", None) is not None:
        raise _invalid(f"{scenario.name} scan_rate needs one target and no neighbor")
    if not with_neighbor:
        return
    if getattr(params, "node_sweep", None) is not None:
        raise _invalid("node_sweep cannot run in a neighbor job")
    if [x.kind for x in scenario.phases(params)].count(SpanKind.MEASURED) != 1:
        raise _invalid("a neighbor job needs one measured phase per scenario")


def _check_pass_state(
    roles: list[tuple[Scenario[Any], BaseModel]], placement: str
) -> None:
    """Raise `UsageError` (kind `validation`, exit 2) when a neighbor job's victim
    and neighbor, in that order, leave state for another pass or role to find."""
    victim, params = roles[0]
    kept = getattr(params, "keep", False)
    named_dir = getattr(params, "dataset_dir", None) is not None
    if kept or (named_dir and victim.name == "data.write"):
        what = "keep=true" if kept else "dataset_dir with data.write"
        raise _invalid(
            f"a neighbor job's victim cannot set {what}, because every pass "
            "must start from the state the first started from"
        )
    # Each role's other files sit in its own workdir, so two roles on one node read
    # the same files only from one dataset_dir (inferred from the scenario modules).
    dirs = [getattr(p, "dataset_dir", None) for _, p in roles]
    policies = {
        spec.cache
        for s, p in roles
        for spec in s.phases(p)
        if spec.kind is SpanKind.MEASURED
    }
    if (
        placement == "same_nodes"
        and None not in dirs
        and len({os.path.normpath(str(d)) for d in dirs}) == 1
        and {CachePolicy.COLD, CachePolicy.WARM} <= policies
    ):
        raise _invalid(
            f"under same_nodes the victim and the neighbor read the files of "
            f"dataset_dir {dirs[0]}, one cold and one warm, and a node's page "
            "cache cannot be both"
        )


def _check_placement(rank: RankContext, job: JobSpec | None) -> None:
    """Raise `ContextConflict` (kind `context_conflict`, exit 2) when the world size
    is not `job.ranks`, or when the victim's and the neighbor's rank counts cannot
    fill whole nodes under `separate_nodes`, or the same share of every node under
    `same_nodes`. A run without a job file fits any world."""
    if job is None:
        return
    if job.ranks != rank.world_size:
        raise ContextConflict(
            f"job {job.job_id} runs on {job.ranks} ranks, not {rank.world_size}"
        )
    neighbor = job.neighbor
    if neighbor is None:
        return
    counts = (rank.world_size - neighbor.ranks, neighbor.ranks)
    if neighbor.placement == "separate_nodes":
        if any(c % rank.local_world_size for c in counts):
            raise ContextConflict(
                "separate_nodes needs both rank counts to be multiples of "
                f"LOCAL_WORLD_SIZE {rank.local_world_size}"
            )
    elif any(c % rank.num_nodes for c in counts):
        raise ContextConflict(
            "same_nodes needs both rank counts to be multiples of the node count "
            f"{rank.num_nodes}"
        )


def _check_hosts(comm: Comm, rank: RankContext) -> None:
    """Raise `ContextConflict` (kind `context_conflict`, exit 2) on every rank when
    `placement_error` finds every rank's host, node index, and local rank off the
    placement PRISM counts nodes by. Under PMIx its message also says to set
    `PRISM_LOCAL_WORLD_SIZE` and `PRISM_LOCAL_RANK`, from which PRISM reads each
    rank's place on its host. Every rank of a launcher of `HOST_CHECKED` calls it
    once it joined the hub, before it touches its target. Raises `RankLost` (kind
    `rank_lost`) when a rank is gone."""
    placed = comm.gather((*host_of(), rank.node_rank, rank.local_rank))
    found = None
    if placed is not None:
        hosts = [(Host(n, b), node, local) for n, b, node, local in placed]
        found = placement_error(hosts, rank.local_world_size)
        if found is not None and rank.launcher == "pmix":
            found += (
                "; under PMIx, set PRISM_LOCAL_WORLD_SIZE to the number of ranks on "
                "each host and PRISM_LOCAL_RANK to each rank's place on its host"
            )
    error: str | None = comm.broadcast(found)
    if error is not None:
        raise ContextConflict(error)


def neighbor_effect(
    pre: PhaseResult,
    contended: PhaseResult,
    post: PhaseResult,
    neighbor: PhaseResult,
    qos_cap_bps: float | None,
    covered: bool,
) -> NeighborEffect:
    """Return what `neighbor`, the neighbor's `contended` phase, did to the victim,
    whose measured phases of the three passes are `pre`, `contended`, and `post`.
    Pure. `slowdown_p99` is None when either p99 is None or `pre`'s is 0, and
    `qos_cap_ratio` is None when `qos_cap_bps` is. docs/metrics.md defines each
    field."""
    p99_pre, p99 = pre.latency.p99_ns, contended.latency.p99_ns
    return NeighborEffect(
        covered=covered,
        slowdown_p99=None if p99 is None or not p99_pre else p99 / p99_pre,
        throughput_retained=contended.ops_per_s / pre.ops_per_s,
        neighbor_bps=neighbor.throughput_bps,
        baseline_drift=abs(post.ops_per_s - pre.ops_per_s) / pre.ops_per_s,
        qos_cap_ratio=(
            None if qos_cap_bps is None else neighbor.throughput_bps / qos_cap_bps
        ),
    )


def requirement_met(name: Requirement, target: str | None) -> bool | None:
    """Return whether this host, or for `direct_io` the directory `target`, has
    `name`. `direct_io` with no `target` returns None, since there is nothing to
    probe. It runs `probe_direct` and raises its `IoError` (kind `io_error`, exit 4)
    when the create or the delete fails, as when `target` denies it, or its client
    limit `ScenarioError` (kind `scenario_error`, exit 4). `gpu` needs `nvidia-smi -L`
    to list a GPU, and is None, with a line on stderr that says so, when it gives no
    answer within `GPU_PROBE_S`."""
    match name:
        case "torch" | "numpy" | "fsspec":
            return importlib.util.find_spec(name) is not None
        case "fio" | "git" | "conda":
            return shutil.which(name) is not None
        case "gpu":
            try:
                listed = run_bounded(["nvidia-smi", "-L"], GPU_PROBE_S)
            except OSError:
                return False
            if listed is None:
                say(
                    f"prism: nvidia-smi -L gave no answer within {GPU_PROBE_S:g} s, "
                    "so whether this host has a GPU is unknown"
                )
                return None
            text = listed.stdout.decode(errors="replace")
            return any(line.startswith("GPU ") for line in text.splitlines())
        case "root":
            return os.geteuid() == 0
        case "direct_io":
            return None if target is None else direct_io_supported(target)


def missing_requirement(
    name: Requirement, rank: int | None = None, unknown: bool = False
) -> RequirementMissing:
    """Return the `RequirementMissing` (kind `missing_dependency`, exit 3) for a
    missing `name`, naming `rank` when it is not None. For a package or a tool, the
    message says how to add it, as in `requirement fio is not met on rank 1: install
    fio and put it on PATH on every node`. With `unknown`, for a `gpu` probe that
    gave no answer, it says `requirement gpu is unknown` and why. A missing
    `direct_io` names the capability `direct_io`."""
    match name:
        case "torch" | "fsspec":
            fix = (
                f": run pip install '.[{name}]' from the repository root, or set "
                f"install.python to a Python that has {name}"
            )
        case "numpy":
            fix = (
                ": run pip install '.[torch]' from the repository root, or set "
                "install.python, or rank_python when set, to a Python that has numpy"
            )
        case "fio" | "git" | "conda":
            fix = f": install {name} and put it on PATH on every node"
        case "gpu" if unknown:
            fix = f": nvidia-smi -L gave no answer within {GPU_PROBE_S:g} s"
        case _:
            fix = ""
    where = "" if rank is None else f" on rank {rank}"
    state = "unknown" if unknown else "not met"
    return RequirementMissing(
        f"requirement {name} is {state}{where}{fix}",
        rank,
        capability="direct_io" if name == "direct_io" else None,
    )


def check_requirements(reqs: Iterable[Requirement], target: str, comm: Comm) -> None:
    """Probe `reqs` on this rank in sorted order up to the first missing one, then
    gather every rank's result on rank 0, which broadcasts the verdict. Every rank
    calls it at the same point, as with any collective.

    When any rank lacks a requirement, or cannot tell whether it has it, every rank
    raises the `missing_requirement` error (kind `missing_dependency`, exit 3) of
    the first such name in sorted order and the lowest rank with it.
    """
    mine: tuple[Requirement, bool] | None = None
    for name in sorted(reqs):
        met = requirement_met(name, target)
        if not met:
            mine = (name, met is None)
            break
    gathered = comm.gather(mine)
    missing = None
    if gathered is not None:
        missing = min(
            ((got[0], rank, got[1]) for rank, got in enumerate(gathered) if got),
            default=None,
        )
    missing = comm.broadcast(missing)
    if missing is not None:
        name, rank, unknown = missing
        raise missing_requirement(name, rank, unknown)


def precise_sleep(ns: int) -> None:
    """Return `ns` nanoseconds after the call, by `time.perf_counter_ns`. It sleeps
    all but the last 200,000 ns, then spins on the counter, because Linux wakes a
    sleeping thread up to its timer slack late, 50 us by default (prctl(2),
    PR_SET_TIMERSLACK). `ns <= 0` returns at once."""
    if ns <= 0:
        return
    deadline = time.perf_counter_ns() + ns
    if ns > _SPIN_NS:
        time.sleep((ns - _SPIN_NS) / 10**9)
    while time.perf_counter_ns() < deadline:
        pass


def _idle_window(
    mount_point: str, sleep: Callable[[int], None]
) -> dict[str, int] | Literal["unknown"]:
    """Return `used_ops` of this node's NFS op counts on `mount_point` over 1 s, empty
    when the window was idle, or `unknown` at once when the mount has no per-op
    stats, since then no sleep can tell. Use the client cache serves sends no op, so
    it reads idle."""
    before = read_mount_ops(mount_point)
    if before is None:
        return "unknown"
    sleep(10**9)
    after = read_mount_ops(mount_point)
    if after is None:
        return "unknown"
    return used_ops(before, after)


def _drift_err_ns(start: Calibration, end: Calibration | None) -> int | None:
    if end is None:
        return None
    return max(abs(e - s) for s, e in zip(start.offsets_ns, end.offsets_ns))


def phase_skew(
    t0_ns: Sequence[int],
    start: Calibration,
    end: Calibration | None,
    start_lag_ns: Sequence[tuple[int, int]] | None = None,
) -> tuple[int, int]:
    """Return `(start_spread_ns, skew_bound_ns)` for one phase from rank 0's
    calibrations, where `t0_ns[r]` is rank r's phase start on its own clock. With
    `end` None, as for a run that failed before its end calibration, it uses the
    start calibration alone.

    Each `t0` maps to rank 0's clock through the midpoint of rank r's start and end
    offsets, and `start_spread_ns` is the max minus the min of the mapped values.
    `skew_bound_ns` is the latest minus the earliest instant at which any rank can
    have read its `t0`, by `on_rank0`, plus, when `start_lag_ns` gives each rank's
    earliest and latest lag, as fio phases and `agent.session` phases with agent
    processes do, the largest latest lag minus the smallest earliest lag.

    The bound rests on two assumptions (docs/timing-protocol.md): an offset is off
    by at most half the round trip of the exchange that measured it, and each
    offset moves monotonically between the two calibrations (a guess). Each rank
    then started inside its own interval, so the true spread is at most the bound.
    """
    end_offsets = start.offsets_ns if end is None else end.offsets_ns
    mapped = [
        t0 - (s + e) // 2 for t0, s, e in zip(t0_ns, start.offsets_ns, end_offsets)
    ]
    starts = [on_rank0(t0, r, start, end) for r, t0 in enumerate(t0_ns)]
    lag_spread_ns = (
        0
        if start_lag_ns is None
        else max(hi for _, hi in start_lag_ns) - min(lo for lo, _ in start_lag_ns)
    )
    skew_bound_ns = (
        max(hi for _, hi in starts) - min(lo for lo, _ in starts) + lag_spread_ns
    )
    return max(mapped) - min(mapped), skew_bound_ns


def validate_model(model: type[M], data: Mapping[str, Any], what: str) -> M:
    """Return `data` parsed as `model`. Raises `UsageError` with kind `validation`
    (exit 2) as `model_error` words it."""
    try:
        return model.model_validate(data)
    except ValidationError as err:
        raise model_error(what, err) from None


def expand_target(template: str, environ: Mapping[str, str]) -> str:
    """Return the directory `template` names once `$VAR` and `${VAR}` are replaced
    from `environ`, with `$$` read as `$`. Raises `UsageError` with kind
    `validation` for a `${VAR}` that `environ` lacks or a result that is not valid
    UTF-8, and kind `usage` when the result is not a directory or its stat fails
    with an errno other than ENOENT or ENOTDIR, naming that errno."""
    path = Template(template).safe_substitute(environ)
    if unset := _UNSET_VAR.search(path):
        msg = f"{unset[1]} is not set"
        raise UsageError(
            ErrorKind.VALIDATION,
            f"invalid target {template}: {msg}",
            details=[{"loc": "target", "msg": msg}],
        )
    require_utf8(path, ("target",))
    if not pathcheck.is_dir(path, ErrorKind.USAGE):
        raise UsageError(ErrorKind.USAGE, f"target {path} is not a directory")
    return path


@contextmanager
def _unless_gone() -> Iterator[None]:
    """Swallow an OSError of ENOENT or ESTALE, which say the path is already gone."""
    try:
        yield
    except OSError as err:
        # An NFS client that cached a handle for a name another client deleted gets
        # ESTALE rather than ENOENT (nfs(5), "stale file handle").
        if err.errno not in (errno.ENOENT, errno.ESTALE):
            raise


def remove_tree(root: str | Path) -> None:
    """Remove `root` and everything under it. A path that is already gone counts as
    removed, by `_unless_gone`, because after a lost rank the survivors' teardown may
    still be deleting files here while rank 0 removes the tree. Any other OSError
    propagates, such as ENOTEMPTY from a directory a survivor is still filling."""
    entries: list[os.DirEntry[str]] = []
    with _unless_gone():
        entries = list(os.scandir(root))
    for entry in entries:
        if entry.is_dir(follow_symlinks=False):
            remove_tree(entry.path)
        else:
            with _unless_gone():
                os.unlink(entry.path)
    with _unless_gone():
        os.rmdir(root)


REMOVE_WAIT_S = 10.0
"""How long `retry_removal` tries a removal again, from its first ENOTEMPTY or EBUSY."""


def retry_removal(
    ctx: RunContext, remove: Callable[[Path], object], root: Path
) -> None:
    """Call `remove(root)`, and while it raises ENOTEMPTY or EBUSY, call it again after
    a pause on `ctx.sleep`. The pauses double from 50 ms, and the last one ends
    `REMOVE_WAIT_S` after the first such raise, as `ctx.clock` reads it. A raise at or
    past that deadline raises the `OSError` that `remove` raised, with the note `retried
    for <s> s, and <entry> was still present`, where `<entry>` is `_first_left(root)`.
    Any other exception propagates at once."""
    pause_ns = 50_000_000
    deadline_ns: int | None = None
    while True:
        try:
            remove(root)
            return
        except OSError as err:
            # An NFS client keeps a removed file that is still open under a .nfs name in
            # its directory and refuses to remove that name again until the last close
            # (fs/nfs/unlink.c, nfs_sillyrename).
            if err.errno not in (errno.ENOTEMPTY, errno.EBUSY):
                raise
            now_ns = ctx.clock.now_ns()
            if deadline_ns is None:
                deadline_ns = now_ns + round(REMOVE_WAIT_S * 10**9)
            if now_ns >= deadline_ns:
                vars(err).setdefault("__notes__", []).append(
                    f"retried for {REMOVE_WAIT_S:g} s, and "
                    f"{_first_left(root)} was still present"
                )
                raise
            ctx.sleep(min(pause_ns, deadline_ns - now_ns))
            pause_ns *= 2


def _first_left(root: Path) -> str:
    """Return the path of the first entry that a listing of `root` gives, or `root`
    itself when the listing is empty or raises."""
    try:
        with os.scandir(root) as entries:
            entry = next(entries, None)
    except OSError:
        entry = None
    return os.fspath(root) if entry is None else entry.path


def remove_empty(*dirs: str) -> None:
    """Remove each of `dirs` in order, and stop at the first that is gone, which an
    NFS client may report as ESTALE, or still holds another rank's files. Each rank
    calls it once its own files are gone, so the last rank to get there finds them
    empty and no rank waits for another."""
    for directory in dirs:
        try:
            os.rmdir(directory)
        except OSError as err:
            if err.errno not in (errno.ENOENT, errno.ESTALE, errno.ENOTEMPTY):
                raise
            return


def make_root(root: str) -> bool:
    """Create `root` and any missing parents.
    Return True only when this call's mkdir creates `root`. A rank that gets True
    passes `root` to `remove_roots`. If mkdir raises EEXIST, EACCES, or EROFS,
    return False for an existing directory, since a filesystem can report EACCES
    or EROFS before EEXIST. Propagate other creation errors as `OSError`, even
    for an existing directory, since the call may have created it.
    """
    parent = os.path.dirname(root)
    if parent and not os.path.exists(parent):
        with suppress(FileExistsError):
            os.makedirs(parent, exist_ok=True)
    try:
        os.mkdir(root)
    except OSError as err:
        existing = err.errno in (errno.EEXIST, errno.EACCES, errno.EROFS)
        if existing and os.path.isdir(root):
            return False
        raise
    return True


def remove_roots(ctx: RunContext, roots: Iterable[str], *, count: bool = False) -> None:
    """Meet every rank once, then remove each root this rank created outside
    `ctx.workdir`, with everything under it and its parent when that is empty.
    Every rank calls this after removing its own files by name, even if it made
    no roots or its removals raised.
    Each removal starts over while it fails with ENOTEMPTY or EBUSY, as
    `retry_removal` says. A removal that still fails raises `IoError` (kind
    `io_error`, exit 4) as `cannot remove <dir>: <error>`, or with `count` writes
    `prism: rank <r> teardown left <dir>: <error>` on stderr and goes on, and every
    root is tried. After a lost rank the meeting raises `RankLost`, and no rank
    removes anything, since the lost rank may still be in a root."""

    def remove(root: str) -> None:
        path = root
        try:
            retry_removal(ctx, remove_tree, Path(path))
            path = os.path.dirname(root)
            remove_empty(path)
        except OSError as err:
            if not count:
                raise IoError(f"cannot remove {path}: {err}") from err
            say(f"prism: rank {ctx.rank.rank} teardown left {path}: {err}")

    met = False
    with suppress(RankLost):
        ctx.comm.barrier()
        met = True
    if met:
        call_each(partial(remove, root) for root in roots)


def _discard(workdir: Path) -> None:
    """Remove `workdir` after a failed run, ignoring any `OSError`. After a lost
    rank, a survivor learns of the loss only at its next collective, so it may still
    be creating files there, and the rank that removes the workdir cannot wait for
    it. After another failure, what the scenario could not delete is still there."""
    with suppress(OSError):
        remove_tree(workdir)


def _hist_json(h: FioHistogram) -> dict[str, Any]:
    # JSON object keys are strings, so the int bin values travel as pairs.
    return {**asdict(h), "bins": list(h.bins.items())}


def _hist(doc: dict[str, Any]) -> FioHistogram:
    return FioHistogram(**{**doc, "bins": dict(doc["bins"])})


def _phase_head(
    phase: RankPhase,
    raw: Any,
    scans: ScanTally | None,
    revisit: RevisitTally | None,
    child: ChildRecord | None,
    fold_wall_ns: int | None,
) -> tuple[dict[str, Any], Any, Any]:
    """Split `phase` into the JSON head that carries `raw`, `scans`, `revisit`, and
    `child`, its sample array, and its op end array, or with `fold_wall_ns` its
    samples and op ends folded on the intervals of a phase of that wall."""
    # A frame carries JSON and at most one int64 array, so sample latencies and op
    # ends travel in gathers of their own, and fio histograms in the JSON head.
    head = {f.name: getattr(phase, f.name) for f in fields(RankPhase)}
    samples = head.pop("latencies_ns")
    ends = head.pop("op_ends_ns")
    if fold_wall_ns is not None:
        head["folded"] = asdict(fold_ops(samples, ends, fold_wall_ns))
        samples, ends = head["folded"].pop("cells"), None
    if isinstance(samples, FioHistogram):
        head["latencies_ns"], samples = _hist_json(samples), None
    if phase.directions is not None:
        head["directions"] = {
            d: {**asdict(s), "latencies": _hist_json(s.latencies)}
            for d, s in phase.directions.items()
        }
    head.update(
        kind=phase.kind.value,
        bytes_per_s=list(phase.bytes_per_s),
        raw=raw,
        scans=None if scans is None else scans.model_dump(),
        revisit=None if revisit is None else revisit.model_dump(),
        child=None if child is None else child.model_dump(),
    )
    return head, samples, None if ends is None else array("q", ends)


def _rank_phase(head: dict[str, Any], samples: Any, ends: Any) -> RankPhase:
    """Return the phase that `_phase_head` split into `head`, `samples`, and
    `ends`."""
    h = {**head, "kind": SpanKind(head["kind"])}
    del h["raw"], h["scans"], h["revisit"], h["child"]
    if h["folded"] is not None:
        f = h["folded"]
        h["folded"] = FoldedOps(**{**f, "seconds": tuple(f["seconds"])}, cells=samples)
        samples = h["folded"].histogram()
    elif samples is None:
        samples = _hist(h.pop("latencies_ns"))
    if h["directions"] is not None:
        h["directions"] = {
            d: DirectionShare(s["bytes"], s["ops"], _hist(s["latencies"]))
            for d, s in h["directions"].items()
        }
    if h["slow_ops"] is not None:
        h["slow_ops"] = tuple(SlowOp(*op) for op in h["slow_ops"])
    h["errors"] = tuple((at, name) for at, name in h["errors"])
    return RankPhase(**h, latencies_ns=samples, op_ends_ns=ends)


def _fold_wall(comm: Comm, phase: RankPhase | None, role: Role) -> int | None:
    """Return the wall on whose intervals this rank folds the ops of `phase`, or
    None when it sends them whole. Rank 0 reduces the ranks of each role as one, so
    the ranks of a role fold when they pool more than `HISTOGRAM_THRESHOLD` latency
    samples, where that reduction's latency is a log histogram, on the intervals of
    their longest wall. Rank 0 then holds latencies of a size set by the ranks,
    intervals, and buckets rather than every sample."""
    mine = None
    if phase is not None and isinstance(phase.latencies_ns, array):
        mine = (role, phase.t1_ns - phase.t0_ns, len(phase.latencies_ns))
    got = comm.gather(mine)
    walls = None
    if got is not None:
        samples: Counter[str] = Counter()
        longest: dict[str, int] = {}
        for its_role, wall_ns, n in filter(None, got):
            samples[its_role] += n
            longest[its_role] = max(longest.get(its_role, 0), wall_ns)
        walls = {
            r: longest[r]
            for r, n in samples.items()
            if choose_method(n) == "log_histogram"
        }
    walls = comm.broadcast(walls)
    return None if mine is None else walls.get(role)


def _gather_phase(
    comm: Comm,
    phase: RankPhase | None,
    role: Role,
    raw: Any,
    scans: ScanTally | None,
    revisit: RevisitTally | None,
    child: ChildRecord | None,
    client: list[ClientCounters] | None,
    node: NodeCounters | None,
    mount: MountState | None,
    cached: CacheInfo | None,
) -> (
    tuple[
        list[RankPhase],
        list[Any],
        list[ScanTally | None],
        list[RevisitTally | None],
        list[ChildRecord | None],
        list[ClientCounters],
        list[NodeCounters],
        list[MountState],
        list[CacheInfo | None],
    ]
    | None
):
    """Return on rank 0 every rank's phase, raw output, scan and revisit tallies,
    child record, client and node counters, mount state, and cache prep. `role`
    is this rank's role."""
    wall_ns = _fold_wall(comm, phase, role)
    head, samples, ends = (
        (None, None, None)
        if phase is None
        else _phase_head(phase, raw, scans, revisit, child, wall_ns)
    )
    heads = comm.gather(head)
    latencies = comm.gather(samples)
    op_ends = comm.gather(ends)
    counters = comm.gather(_dumped(client, node, mount))
    caches = comm.gather(None if cached is None else cached.model_dump())
    if (
        heads is None
        or latencies is None
        or op_ends is None
        or counters is None
        or caches is None
    ):
        return None
    return (
        [
            _rank_phase(h, lat, end)
            for h, lat, end in zip(heads, latencies, op_ends)
            if h is not None
        ],
        [None if h is None else h["raw"] for h in heads],
        [
            None
            if h is None or h["scans"] is None
            else ScanTally.model_validate(h["scans"])
            for h in heads
        ],
        [
            None
            if h is None or h["revisit"] is None
            else RevisitTally.model_validate(h["revisit"])
            for h in heads
        ],
        [
            None
            if h is None or h["child"] is None
            else ChildRecord.model_validate(h["child"])
            for h in heads
        ],
        *_loaded(counters),
        [None if c is None else CacheInfo.model_validate(c) for c in caches],
    )


_Readings = tuple[
    list[dict[str, Any]] | None, dict[str, Any] | None, dict[str, Any] | None
]
"""One rank's client counters, node counters, and mount state of one step, as it
sends them to rank 0."""

_Share = tuple[PhaseSpec, Any, _Readings]
"""One rank's share of one phase of a window, as `_shares` gives it."""


def _dumped(
    client: list[ClientCounters] | None,
    node: NodeCounters | None,
    mount: MountState | None,
) -> _Readings:
    """Return this rank's readings of one step as it sends them to rank 0."""
    return (
        None if client is None else [c.model_dump() for c in client],
        None if node is None else node.model_dump(),
        None if mount is None else mount.model_dump(),
    )


def _loaded(
    readings: list[_Readings],
) -> tuple[list[ClientCounters], list[NodeCounters], list[MountState]]:
    """Return the readings that rank 0 gathered from every rank, each kind in rank
    order."""
    return (
        [
            ClientCounters.model_validate(c)
            for cs, _, _ in readings
            if cs is not None
            for c in cs
        ],
        [NodeCounters.model_validate(n) for _, n, _ in readings if n is not None],
        [MountState.model_validate(m) for _, _, m in readings if m is not None],
    )


def _utc(ns: int) -> datetime:
    whole, frac = divmod(ns, 10**9)
    return datetime.fromtimestamp(whole, timezone.utc) + timedelta(
        microseconds=frac // 1000
    )


class _Told(NamedTuple):
    """How a rank's custody settles once an agreement told a failure: `first`, the
    first failure that an agreement decided, `rest`, each one decided after it, in
    order, and `basis`, the one this rank decides the run from (`_decide`), with
    `closed`, its custody's `held` as it was when `basis` was told, and `counted`,
    the number of tallies its store held then (`_since`). The basis is the first
    failure on rank 0, which holds what every agreement carried, and the last on
    any other rank, which rank 0 decided from all it held then (`_Custody.settle`).
    Every `_Told` has a `first`, so a told settlement holds at least one failure."""

    first: Failure
    rest: tuple[Failure, ...]
    basis: Failure
    closed: Held
    counted: int

    @property
    def failures(self) -> tuple[Failure, ...]:
        """Each failure that an agreement decided, in order, `first` included."""
        return (self.first, *self.rest)


@dataclass
class _Custody:
    """What a rank holds of every rank's findings and failures, which
    `verdict.outcome` decides the run from: `held`, every rank's store as each
    agreement carried it, by `verdict.merge`, and `failed`, each rank's failure in
    the step that ended the run. A step's `_Outcome` keeps this rank's own failure
    there as it catches it, so a lost rank that interrupts the step leaves it
    known, rank 0 adds each other rank's failure that an agreement carried
    (`_agreement`), and at the end of the run each failure that another rank's
    custody held of a rank it holds none of (`_collected`). `settlement` says what
    this rank knows of how the run ended: `active` while it knows nothing, `ended`
    once it met a loss or the end of the run with no failure told (`end`), and a
    `_Told` once an agreement told a failure (`settle`). Only an active custody's
    `keep` adds to `failed`. `told` holds each failure that an agreement decided,
    in order. The first is the failure the ranks agreed the run ended with, which
    is final (`_decide`). On rank 0 `later` holds each rank's failure that an
    agreement carried after the first, other than one it told, and `torn` each
    such failure of the teardown stage, whose agreements carry its raises and its
    steps' failures. Once a failure was told, `own` holds this rank's own failure
    in each step after it that no agreement told, by the `_Outcome` of the step
    that caught it, so a lost rank that keeps it from every later agreement leaves
    it known (`keep`). Ended with no failure told, `keep` keeps nothing, since
    `_close` carries this rank's failure in `_Ending.torn`. Rank 0 alone gathers,
    so another rank holds only its own store and failures, which it decides from
    after a loss and hands rank 0 at the end of the run (`_end_doc`). A
    `RunContext` holds it only in its private `_custody`, which `RunContext.step`
    hands to `agree_step`, and nothing in it shrinks."""

    held: Held = field(default_factory=dict)
    failed: dict[int, Failure] = field(default_factory=dict)
    settlement: Literal["active", "ended"] | _Told = "active"
    later: dict[int, Failure] = field(default_factory=dict)
    torn: dict[int, Failure] = field(default_factory=dict)
    own: dict["_Outcome", tuple[Failure, bool]] = field(default_factory=dict)

    @property
    def told(self) -> tuple[Failure, ...]:
        """Each failure an agreement decided, in order, and none until one did."""
        return self.settlement.failures if isinstance(self.settlement, _Told) else ()

    def settle(self, rank: int, failure: Failure, store: Store) -> None:
        """Keep `failure`, which an agreement decided, as told on job rank `rank`,
        whose store is `store`. When it is the failure this rank decides from, the
        first on rank 0 and each on any other rank, it becomes the basis, with
        `held` as it is once `store` joins it and the number of tallies `store`
        holds, so a later decision tells what came after (`_decide`)."""
        if isinstance(self.settlement, _Told) and rank == 0:
            told = self.settlement
            self.settlement = told._replace(rest=(*told.rest, failure))
            return
        merge(self.held, rank, store.doc())
        counted = len(store.tallied())
        first, *rest = (*self.told, failure)
        self.settlement = _Told(first, tuple(rest), failure, dict(self.held), counted)

    def end(self) -> None:
        """End custody with no failure told, as a loss or the end of the run does,
        unless an agreement told one, so `keep` adds no failure to `failed` from
        then on."""
        if self.settlement == "active":
            self.settlement = "ended"

    def keep(
        self,
        rank: int,
        failure: Failure,
        step: "_Outcome | None" = None,
        torn: bool = False,
    ) -> None:
        """Keep `failure` as job rank `rank`'s failure in the step it is in while
        custody is active. Once a failure was told, a failure that `step`, the
        `_Outcome` of this rank that caught it, holds, and that no agreement
        told, is kept in `own` under `step` instead, with `torn` when the step is
        of the teardown stage, so a later failure of that step that replaces it
        (`_Outcome.capture`) takes its place. Ended with no failure told, it keeps
        nothing."""
        if self.settlement == "active":
            self.failed[rank] = failure
        elif (
            isinstance(self.settlement, _Told)
            and step is not None
            and failure not in self.settlement.failures
        ):
            self.own[step] = (failure, torn)

    def note(self, rank: int, failure: Failure, torn: bool = False) -> None:
        """Keep `failure`, job rank `rank`'s failure after the agreed end, after the
        one held of that rank as a note (`_noted`), in `torn` when it is one of
        the teardown stage, else in `later`."""
        _add_note(self.torn if torn else self.later, rank, failure)

    def notes(
        self, rank: int, agreed: Failure
    ) -> tuple[dict[int, Failure], dict[int, Failure]]:
        """Return `later` and `torn` with each failure of `own`, job rank `rank`'s,
        added as `note` adds one, unless the words of `agreed`, the failure that
        `rank` decides from, hold its words, as when an agreement carried it to
        rank 0 before that failure was told."""
        later, torn = dict(self.later), dict(self.torn)
        for failure, last in self.own.values():
            if failure.message not in agreed.message:
                _add_note(torn if last else later, rank, failure)
        return later, torn


def _add_note(notes: dict[int, Failure], rank: int, failure: Failure) -> None:
    """Keep `failure` in `notes` as job rank `rank`'s, after the one held of that
    rank as a note (`_noted`)."""
    held = notes.get(rank)
    notes[rank] = failure if held is None else _noted(held, failure)


class _Outcome:
    """One rank's failure in one step of a run, as the record's `error` block, which
    `custody` keeps as job rank `rank`'s as it changes (`_Custody.keep`), and
    `raised`, the exception it came from, which a later failure of the step may
    follow, or None while the step has not failed or when its failure is a
    step's agreed failure (`StepFailed`), which no later failure follows. With
    `ctx`, `stage` names the step's stage as `ctx.store` records it, a phase
    name, `setup`, `verify`, `judge`, `after_verify`, or `teardown`, or "" for a
    step that runs no scenario code, as the record step and a phase that the
    rank sits out."""

    def __init__(
        self,
        rank: int,
        custody: _Custody,
        ctx: RunContext | None = None,
        stage: str = "",
    ) -> None:
        self._rank = rank
        self._custody = custody
        self._ctx = ctx
        self._stage = stage
        self.error: ErrorInfo | None = None
        self.raised: Exception | None = None

    @contextmanager
    def capture(self) -> Iterator[None]:
        """Keep an exception the block raises as `error`, instead of raising it, so
        this rank still reaches the collectives every other rank is waiting in.
        Once the step failed, a later exception replaces the first only when it
        is that exception or follows it, as `faults.close_failed` raises a close
        fault behind it, or when the first is a step's agreed failure, which is
        final, so nothing joins it and any later failure replaces it. With
        `ctx`, the block runs with `stage` as the store's stage, and each
        `verify_mismatch` of every exception it catches, and of the errors that
        exception follows, whether or not it replaced `error`, is kept in
        `ctx.store` by `keep`, so a scenario that raises a finding keeps it as
        one that records it with `ctx.check` does. `RankLost` propagates, since a
        rank that lost the hub cannot report, after its chain is kept too, and a
        failure raised from a `RankLost` follows from the loss, so `custody`
        keeps none (`_from_loss`)."""
        if self._ctx is not None:
            self._ctx.store._stage = self._stage
        try:
            yield
        except RankLost as err:
            self.keep(err)
            raise
        except Exception as err:  # noqa: BLE001, any scenario failure ends the run
            if self.raised is None or _raised_from(err, self.raised):
                self.error = error_info(err, self._rank)
                self.raised = None if isinstance(err, StepFailed) else err
                if not _from_loss(err):
                    torn = self._stage == "teardown"
                    self._custody.keep(self._rank, self.error, self, torn)
            self.keep(err)

    def unkept(self) -> "_Outcome":
        """Return an outcome of the same rank, context, stage, and failure whose
        custody is its own, so a failure that it catches reaches no record, while
        each `verify_mismatch` still reaches `ctx.store` (`keep`)."""
        other = _Outcome(self._rank, _Custody(), self._ctx, self._stage)
        other.error, other.raised = self.error, self.raised
        return other

    def keep(self, err: BaseException) -> None:
        """With `ctx`, keep each `verify_mismatch` of `err` and of its chain in
        `ctx.store` by `Store._keep_raised`, as `capture` does for what it catches.
        The deferred calls of a step hand it every error they catch, so a mismatch
        that `_call_all` joins to another as a note is still kept."""
        if self._ctx is not None:
            self._ctx.store._keep_raised(err, self._ctx.rank.rank)


def _from_loss(err: BaseException) -> bool:
    """Return whether `err` was raised from a `RankLost`, directly or through the
    errors it was raised from (`__cause__`), as a scenario wraps the loss it met.
    An error raised while the rank handles a loss, such as a raw doc check after
    one, follows it only as its `__context__`, and is its own."""
    seen: list[BaseException] = []
    cause = err.__cause__
    while cause is not None and all(cause is not e for e in seen):
        if isinstance(cause, RankLost):
            return True
        seen.append(cause)
        cause = cause.__cause__
    return False


def _raised_from(err: BaseException, first: BaseException) -> bool:
    """Return whether `first` is `err` or in its chain (`errors.error_chain`)."""
    return any(cause is first for cause in error_chain(err))


def error_info(err: Exception, rank: int) -> ErrorInfo:
    """Return the record's `error` block for `err`, raised on `rank`.

    A `PrismError` keeps its kind and capability, and its own rank when it names
    one, and a `CollectiveMismatch` or a `StepFailed` keeps its own rank even when
    None. A
    `NestedSpanError` is kind `internal`, and any other exception is kind
    `scenario_error` with `str(err)` as its message. Both are unexpected, so their
    traceback goes to stderr, an `OSError`'s only under `--log-level debug`, as for
    one that reaches `cli.main`. Each note of the exception and of the errors it was
    raised from, such as the `close of <path> raised EIO` that `faults.close_failed`
    adds, follows the message after `; `, as `errors.error_notes` gives them. An
    EMFILE or ENFILE, raised or the cause of an
    `io_error`, is kind `scenario_error` with the words of `errors.fd_exhaustion`
    after the message, unless its words with its notes hold them already, since a
    process out of file descriptors meets a client limit and not a storage error.
    An `agent.session` agent process calls it, so its failure reaches the record
    as the runner would report it in the rank.
    """
    spent = fd_exhaustion(err)
    notes = error_notes(err)
    limit = "" if spent is None or spent in error_words(err) else f"; {spent}"
    if isinstance(err, PrismError):
        if spent is not None and err.kind is ErrorKind.IO_ERROR:
            return ErrorInfo(
                kind=ErrorKind.SCENARIO_ERROR,
                message=f"{err.message}{notes}{limit}",
                rank=rank if err.rank is None else err.rank,
            )
        if isinstance(err, (CollectiveMismatch, StepFailed)):
            # None says that no single rank's failure is known to have caused it,
            # and a step's agreed failure keeps the rank the ranks agreed on.
            rank_of: int | None = err.rank
        else:
            rank_of = rank if err.rank is None else err.rank
        return ErrorInfo(
            kind=err.kind,
            message=f"{err.message}{notes}",
            rank=rank_of,
            capability=err.capability,
        )
    if not isinstance(err, OSError) or log.isEnabledFor(logging.DEBUG):
        traceback.print_exception(err)
    if spent is not None:
        return ErrorInfo(
            kind=ErrorKind.SCENARIO_ERROR, message=f"{err}{notes}{limit}", rank=rank
        )
    if isinstance(err, NestedSpanError):
        return ErrorInfo(
            kind=ErrorKind.INTERNAL, message=f"NestedSpanError: {err}", rank=rank
        )
    return ErrorInfo(kind=ErrorKind.SCENARIO_ERROR, message=f"{err}{notes}", rank=rank)


_Stage = Literal["setup", "prepare", "deferred", "verify", "teardown"]
"""An untimed stage of a run, whose time the record keeps as `<stage>_ns`."""


class _Stages:
    """This rank's time in each untimed stage of a run, summed over passes and
    phases, as `ns`, and on rank 0 every rank's `ns`, and in `writeback` every
    rank's writeback errors as `_writeback_doc` gives them, as last gathered. Each stage
    logs one stderr line as it starts and one as it ends. A stage that `Terminated`
    interrupts logs no end, and the `release` step that `Terminated` runs logs
    nothing, so a killed rank's last stage line is `<stage> start` for the stage it
    was killed in, or `<stage> end` for the one it was killed after."""

    def __init__(self, rank: int, clock: Clock) -> None:
        self._rank = rank
        self._clock = clock
        self._t0_ns = 0
        self.ns: dict[str, int] = {}
        self.gathered: list[dict[str, int]] | None = None
        self.writeback: list[list[list[str]]] | None = None

    def start(self, stage: _Stage) -> None:
        say(f"prism: rank {self._rank} {stage} start")
        self._t0_ns = self._clock.now_ns()

    def end(self, stage: _Stage) -> None:
        took = self._clock.now_ns() - self._t0_ns
        self.ns[stage] = self.ns.get(stage, 0) + took
        say(f"prism: rank {self._rank} {stage} end {took / 10**9:.3f} s")

    @contextmanager
    def timed(self, stage: _Stage) -> Iterator[None]:
        """Time the block as `stage`. A block that raises an `Exception` still ends
        the stage, and one that raises `Terminated` leaves it without an end."""
        self.start(stage)
        try:
            yield
        except Exception:
            self.end(stage)
            raise
        self.end(stage)

    def gather(self, comm: Comm, writeback: list[list[str]]) -> None:
        """Gather every rank's `ns` and `writeback`, its `_writeback_doc`, on rank 0,
        as a collective. Raises `RankLost` (kind `rank_lost`) when a rank is gone."""
        got: list[Any] | None = comm.gather([self.ns, writeback])
        if got is not None:
            self.gathered = [ns for ns, _ in got]
            self.writeback = [doc for _, doc in got]

    def max_ns(self, stage: _Stage) -> int | None:
        """Return the most time any rank spent in `stage` as last gathered, or None
        when no rank started it or nothing was gathered."""
        return max(
            (ns[stage] for ns in self.gathered or [] if stage in ns), default=None
        )


def say(line: str) -> None:
    """Write `line` and a newline to stderr in one write. Raises what the write
    raises."""
    # One write per line keeps lines whole on the stderr the ranks share; print()
    # writes the newline separately.
    sys.stderr.write(line + "\n")


class _CachePlan(NamedTuple):
    """What one rank prepares before a phase. `files` is its share of the files
    its node brings to the phase's policy, empty when it sits the phase out.
    `node` holds all of those files on the rank that measures them for its node
    and role, and is None on the others. `trees` holds that node and role's trees
    on the measuring rank and is None on the others. `drops` says it runs the
    node-wide drop hook first, for every rank of its node. `lead` is the rank that
    measures its node and role, None when it sits the phase out."""

    files: list[str]
    node: list[str] | None
    trees: list[str] | None
    drops: bool
    lead: int | None


def _cache_plan(
    comm: Comm,
    rank: RankContext,
    role: Role,
    policy: CachePolicy | None,
    named: list[str] | None,
    trees: list[str] | None,
) -> _CachePlan:
    """Return this rank's part of preparing the page cache for a phase. `policy`,
    `named`, the list its scenario named with `ctx.cache_files`, and `trees`,
    the directories it stands for, are None when it sits the phase out. The page
    cache belongs to the node, so the ranks that share a node and a role and run
    the phase split the union of their file lists, in rank order without repeats,
    into one contiguous share each, whose sizes differ by at most one, the empty
    ones on the highest ranks, and the lowest of them measures the whole union,
    together with the union of their trees. When any of them runs the phase
    `cold`, the lowest preparing rank of the node drops it. Every rank of the
    job calls it, as a collective. Raises `RankLost` (kind `rank_lost`) when a
    rank is gone."""
    # Alone on its node, a rank prepares for itself without a round trip to rank 0.
    if rank.local_world_size == 1:
        lead = None if policy is None else rank.rank
        return _CachePlan(named or [], named, trees, policy is CachePolicy.COLD, lead)
    entry = (
        None if policy is None else [rank.node_rank, role, policy.value, named, trees]
    )
    gathered: list[Any] | None = comm.gather(entry)
    if gathered is None:
        files, node, roots, drops, lead = comm.recv(0)
        return _CachePlan(files, node, roots, drops, lead)
    members: dict[tuple[int, str], list[int]] = {}
    union: dict[tuple[int, str], dict[str, None]] = {}
    tree_union: dict[tuple[int, str], dict[str, None]] = {}
    first: dict[int, int] = {}
    cold: set[int] = set()
    for r, got in enumerate(gathered):
        if got is not None:
            node, its_role, its_policy, names, roots = got
            members.setdefault((node, its_role), []).append(r)
            union.setdefault((node, its_role), {}).update(dict.fromkeys(names))
            tree_union.setdefault((node, its_role), {}).update(dict.fromkeys(roots))
            first.setdefault(node, r)
            if its_policy == CachePolicy.COLD.value:
                cold.add(node)
    droppers = {first[node] for node in cold}
    plans = [_CachePlan([], None, None, False, None)] * rank.world_size
    for group, ranks in members.items():
        files = list(union[group])
        n, k = len(files), len(ranks)
        for i, r in enumerate(ranks):
            # Ceiling bounds put the empty shares of a union shorter than the
            # group on the last ranks, so the lead, whose first_pass_ns and
            # cold_after_ns the record keeps, advises a file when there is one.
            share = files[-(-i * n // k) : -(-(i + 1) * n // k)]
            node_files = files if i == 0 else None
            node_trees = list(tree_union[group]) if i == 0 else None
            plans[r] = _CachePlan(
                share, node_files, node_trees, r in droppers, ranks[0]
            )
    for r in range(1, rank.world_size):
        comm.send(list(plans[r]), r)
    return plans[0]


def _node_sizes(
    comm: Comm,
    rank: RankContext,
    plan: _CachePlan,
    sizes: Sequence[int | None],
    unread: str | None,
    absent: dict[str, str],
) -> tuple[list[int | None], str | None, dict[str, str]] | None:
    """Return, on the rank that measures its node and role, the byte sizes of the
    files it measures, which are the `sizes` that the ranks of its node and role
    read of their shares, with its own first and the rest joined in rank order by
    rank 0. Also return the first `unread` of those ranks in rank order, the storage
    error that kept a rank from reading a size, and their missing paths in the same
    order with the first fault per path. Return None on every other rank. Every rank
    of the job calls it, as a collective. Raises `RankLost` (kind `rank_lost`) when a
    rank is gone."""
    if rank.local_world_size == 1:
        return None if plan.node is None else (list(sizes), unread, absent)
    gathered: list[Any] | None = comm.gather(
        [plan.lead, sizes if plan.node is None else [], unread, absent]
    )
    if gathered is None:
        if plan.node is None:
            return None
        node_sizes, first, missing_paths = comm.recv(0)
        return [*sizes, *node_sizes], first, missing_paths
    joined: dict[int, tuple[list[int | None], str | None, dict[str, str]]] = {}
    for lead, share, missed, missing_paths in gathered:
        if lead is not None:
            known, first, merged = joined.get(lead, ([], None, {}))
            known.extend(share)
            for path, fault in missing_paths.items():
                merged.setdefault(path, fault)
            joined[lead] = known, first or missed, merged
    for lead, got in joined.items():
        if lead != 0:
            comm.send(list(got), lead)
    local = joined.get(0)
    return None if local is None else ([*sizes, *local[0]], local[1], local[2])


class _Listed(NamedTuple):
    """One entry of a directory listing: its path and what `is_dir` and `is_file`,
    without following symlinks, returned or raised for it."""

    path: str
    is_dir: bool | OSError
    is_file: bool | OSError


def _listing(path: str) -> list[_Listed] | OSError:
    """Return the entries of directory `path` in `scandir` order, or the error of the
    `scandir` that failed."""
    try:
        entries = list(os.scandir(path))
    except OSError as err:
        return err
    listed = []
    for entry in entries:
        is_dir = _tested(entry.is_dir)
        is_file = _tested(entry.is_file)
        listed.append(_Listed(entry.path, is_dir, is_file))
    return listed


def _tested(test: Callable[..., bool]) -> bool | OSError:
    """Return what the `DirEntry` test `test` gives without following symlinks, or
    the error it raised."""
    try:
        return test(follow_symlinks=False)
    except OSError as err:
        return err


def _regular_files(*roots: str | Path) -> tuple[list[str], str | None, dict[str, str]]:
    """Return the sorted distinct paths of the regular files under `roots`, or
    none and the storage error of the listing that failed, as `listdir of <path>
    raised ESTALE`. Also return the missing paths and their faults in walk order.
    It lists each directory once, one depth at a time with `pmap`,
    and lists roots through `retry_listed`. Then it reads the listings root by
    root in the order of a serial walk, each directory's entries in `scandir`
    order, each subdirectory read before its entry's own test, so the error is
    the first one that walk would meet. Unlike that walk, it lists the
    other directories too before it returns the error."""

    def lookup(path: str) -> list[_Listed] | OSError:
        entries = _listing(path)
        if isinstance(entries, FileNotFoundError):
            raise entries
        return entries

    def list_root(path: str) -> list[_Listed] | OSError:
        try:
            return retry_listed(lookup, path)
        except FileNotFoundError as err:
            return err

    depth = list(dict.fromkeys(map(str, roots)))
    listed = pmap(list_root, depth)
    listings: dict[str, list[_Listed] | OSError] = {}
    while depth:
        listings.update(zip(depth, listed))
        depth = [
            e.path
            for entries in listed
            if not isinstance(entries, OSError)
            for e in entries
            if e.is_dir is True and e.path not in listings
        ]
        listed = pmap(_listing, depth)
    files: set[str] = set()
    absent: dict[str, str] = {}
    for root in roots:
        try:
            _read_listings(str(root), listings, files, absent)
        except OSError as err:
            return [], classify(err, "listdir", err.filename or root).text, absent
    files.difference_update(absent)
    return sorted(files), None, absent


def _read_listings(
    path: str,
    listings: dict[str, list[_Listed] | OSError],
    files: set[str],
    absent: dict[str, str],
) -> None:
    """Add to `files` the regular files under directory `path` from `listings`,
    in the order of a serial walk. Keep missing paths in `absent` and raise the
    first other error that walk meets."""
    if path in absent:
        return
    entries = listings[path]
    if isinstance(entries, OSError):
        if entries.errno == errno.ENOENT:
            absent[path] = classify(entries, "listdir", path).text
            return
        raise entries
    for entry in entries:
        is_dir = _passed(entry.is_dir)
        if is_dir:
            _read_listings(entry.path, listings, files, absent)
        if _passed(entry.is_file):
            files.add(entry.path)


def _passed(test: bool | OSError) -> bool:
    """Return the result of a `DirEntry` test, or raise the error it met."""
    if isinstance(test, OSError):
        raise test
    return test


def _stat_sizes(
    paths: Sequence[str],
) -> tuple[list[int | None], str | None, dict[str, str]]:
    """Return the size of each of `paths` that `stat` reads, 0 for one whose `stat`
    fails with a storage error, or None when the file is missing. Also return the
    first storage error, as `stat of <path> raised ESTALE`, and each missing path
    with its fault. The
    stats run on `pmap`'s threads, each through `retry_listed`, since another node
    may have just created the file."""
    stats = pmap(partial(retry_listed, stat_size), paths)
    fault = next((n for n in stats if isinstance(n, Fault) and not missing(n)), None)
    sizes = [n if isinstance(n, int) else None if missing(n) else 0 for n in stats]
    return (
        sizes,
        None if fault is None else fault.text,
        {n.path: n.text for n in stats if missing(n)},
    )


def _first_on_node(comm: Comm, rank: RankContext, path: str | Path) -> bool:
    """Return whether this rank is the lowest of the ranks on its node whose path is
    `path`. Every rank of the job calls it, as a collective. Raises `RankLost` (kind
    `rank_lost`) when a rank is gone."""
    keys = comm.gather((rank.node_rank, str(path)))
    firsts = None
    if keys is not None:
        seen: set[tuple[int, str]] = set()
        firsts = []
        for node, its_path in keys:
            key = (node, its_path)
            firsts.append(key not in seen)
            seen.add(key)
    return comm.scatter(firsts)


def _make_workdir(workdir: Path) -> bool:
    """Create `workdir` and return True, or return False when another rank created
    it first, as on a shared filesystem. Raises `IoError` (kind `io_error`) on any
    other failure."""
    try:
        os.mkdir(workdir)
    except FileExistsError:
        return False
    except OSError as err:
        raise IoError(f"cannot create {workdir}: {err}") from err
    return True


Judge = Callable[[list[Json]], ErrorInfo | None]
"""Rank 0's call of a scenario's `judge` with every rank's verify doc in rank
order, which returns rank 0's failure in it, or None (`_judged`)."""


class _Agreed(NamedTuple):
    """How every rank ends a step, as rank 0 broadcasts it: `outcome`, the failure
    the ranks agreed on, None when the step passed, and `raised`, whether a
    rank's own part of the step failed, rank 0's `judge` included. An outcome
    that only the findings rank 0 holds decided leaves `raised` False."""

    outcome: ErrorInfo | None
    raised: bool


def _agree(
    ctx: RunContext,
    custody: _Custody,
    rank: int,
    mine: ErrorInfo | None,
    settle: bool = False,
    doc: Json = None,
    judge: Judge | None = None,
    torn: bool = False,
) -> ErrorInfo | None:
    """Return the outcome every rank ends a step with, as `_agreement` gives it."""
    return _agreement(ctx, custody, rank, mine, settle, doc, judge, torn).outcome


def _agreement(
    ctx: RunContext,
    custody: _Custody,
    rank: int,
    mine: ErrorInfo | None,
    settle: bool = False,
    doc: Json = None,
    judge: Judge | None = None,
    torn: bool = False,
) -> _Agreed:
    """Return how every rank ends a step, as rank 0 gathers and broadcasts it. Job
    rank `rank` failed the step with `mine`, and sends its whole `ctx.store` and
    `doc`, its verify doc, in the same gather. Rank 0 keeps every rank's store in
    `custody.held` by `verdict.merge`, and each rank's failure by
    `custody.keep`, which keeps none once custody has ended. With `judge`, when
    no rank failed, so every rank sent its doc, rank 0 calls it with every doc,
    and its failure is rank 0's. The step fails when a rank failed, and with
    `settle`, as from verify on, also when what rank 0 holds fails the run. Its
    outcome is then the failure rank 0 decides from everything it holds
    (`_decide`), which every rank ends the step with and keeps as told in its
    custody (`_Custody.settle`). Once a failure was told, rank 0 keeps each
    failure a rank sends that it did not tell, as every rank sends back a step's
    agreed failure that it raised, as a note (`_Custody.note`), in
    `custody.torn` when the step is of the teardown stage, `torn`, and in
    `custody.later` otherwise. Nothing clears a store or `custody`. A
    `CollectiveMismatch` it meets names this rank's own failure after its words,
    and that failure's rank, since it most likely put the ranks out of step.

    A loss that ends the gather still leaves rank 0 the store and the failure of
    each frame that it read there. Each rank gathers its frame with `keep_late`
    and its `torn` in it, so a frame that reaches rank 0 only at the end of the
    run, as after a loss that rank 0 met in another call, still joins then
    (`_keep_late`)."""
    try:
        return _agreed_failure(ctx, custody, rank, mine, settle, doc, judge, torn)
    except CollectiveMismatch as err:
        if mine is None:
            raise
        own = f"before it, rank {mine.rank} failed, {mine.kind.value}: {mine.message}"
        raise CollectiveMismatch(err.lost, f"{err.message}; {own}", mine.rank) from err


def _agreed_failure(
    ctx: RunContext,
    custody: _Custody,
    rank: int,
    mine: ErrorInfo | None,
    settle: bool,
    doc: Json,
    judge: Judge | None,
    torn: bool,
) -> _Agreed:
    # The gather, judgment, and broadcast of `_agreement`.
    sent = None if mine is None else mine.model_dump(mode="json")
    frame = [sent, ctx.store.doc(), doc, torn]
    try:
        gathered: list[Any] | None = ctx.comm.gather(frame, keep_late=True)
    except RankLost as err:
        if err.received is not None:
            _keep_sent(custody, _received(custody, err.received), torn)
        raise
    decided: list[Any] | None = None
    if gathered is not None:
        failures = _received(custody, dict(enumerate(gathered)))
        judged = None
        if judge is not None and not failures:
            judged = judge([d for _, _, d, _ in gathered])
        if judged is not None:
            failures[rank] = judged
        _keep_sent(custody, failures, torn)
        outcome = _decide(ctx, custody, rank) if failures or settle else None
        decided = [
            None if outcome is None else outcome.model_dump(mode="json"),
            bool(failures),
        ]
    agreed, raised = ctx.comm.broadcast(decided)
    if agreed is None:
        return _Agreed(None, raised)
    failure = ErrorInfo.model_validate(agreed)
    custody.settle(rank, failure, ctx.store)
    return _Agreed(failure, raised)


def _received(custody: _Custody, frames: Mapping[int, Any]) -> dict[int, ErrorInfo]:
    """Keep the store that each rank's frame of an agreement in `frames`, by job
    rank, carried in `custody.held` by `verdict.merge`, and return the failure
    that each rank's frame carried, by job rank."""
    failures: dict[int, ErrorInfo] = {}
    for r, (failed, store, *_) in frames.items():
        merge(custody.held, r, store)
        if failed is not None:
            failures[r] = ErrorInfo.model_validate(failed)
    return failures


def _keep_sent(
    custody: _Custody, failures: Mapping[int, ErrorInfo], torn: bool
) -> None:
    """Keep each failure of `failures`, by job rank, that an agreement carried to
    rank 0, by `custody.keep`, and once a failure was told, each that was not
    told as a note (`_Custody.note`), with `torn` for a step of the teardown
    stage."""
    for r, failure in failures.items():
        custody.keep(r, failure)
        if custody.told and failure not in custody.told:
            custody.note(r, failure, torn)


def _keep_late(custody: _Custody, late: Mapping[int, Sequence[Any]]) -> None:
    """Keep the store and the failure of each agreement frame of `late`, by job
    rank in the order each came, which reached rank 0 only at the end of the run
    (`Comm.finish`), as `_keep_sent` keeps those that an agreement's gather read,
    although custody has ended: until a failure was told, its failure joins
    `custody.failed` for a rank that it holds no failure of, and after one, it
    follows as a note unless it was told, one of the teardown stage when the
    frame's `torn` says so."""
    for r, frames in sorted(late.items()):
        for failed, store, _, torn in frames:
            merge(custody.held, r, store)
            if failed is None:
                continue
            failure = ErrorInfo.model_validate(failed)
            if not custody.told:
                custody.failed.setdefault(r, failure)
            elif failure not in custody.told:
                custody.note(r, failure, torn)


def _decide(
    ctx: RunContext,
    custody: _Custody,
    rank: int,
    loss: ErrorInfo | None = None,
) -> ErrorInfo | None:
    """Return the failure that job rank `rank` decides the run with once it adds its
    own store to `custody.held`. Until an agreement decided a failure, it is
    `verdict.outcome` of `custody.failed`, `custody.held`, the tallies of its
    store, `ctx.promises`, and `loss`. After one, the run's failure is final.
    It decides from its settlement's basis (`_Told`), the first failure told on
    rank 0 and the last on any other rank, which rank 0 decided from all it held
    then. That failure keeps its kind, rank, and words,
    and what came after it follows as one note (`_noted`), `verdict.outcome` of
    each rank's failure after it (`custody.later`, with its own of `custody.own`
    that the failure's words do not hold, `_Custody.notes`) and of the findings
    and tallies kept after it (`_since`), unless wrong data leads that while the
    failure it decides from is not wrong data, when that wrong data leads with
    the failure as its note, so a defect found after the end fails the record
    as wrong data. Each failure of the teardown stage after it
    (`custody.torn`, with its own of that stage) then follows as a note in rank
    order, unless it is wrong data, which `_Outcome.capture` keeps in the
    store."""
    merge(custody.held, rank, ctx.store.doc())
    tallied = ctx.store.tallied()
    settlement = custody.settlement
    if not isinstance(settlement, _Told):
        return outcome(custody.failed, custody.held, tallied, ctx.promises, loss)
    agreed = settlement.basis
    later, torn_down = custody.notes(rank, agreed)
    since, tallies = _since(custody.held, settlement, tallied)
    after = outcome(later, since, tallies, ctx.promises)
    wrong = ErrorKind.VERIFY_MISMATCH
    known = agreed
    if after is not None and after.kind is wrong and agreed.kind is not wrong:
        known = _noted(after, agreed)
    elif after is not None:
        known = _noted(agreed, after)
    for _, torn in sorted(torn_down.items()):
        if torn.kind is not wrong:
            known = _noted(known, torn)
    return known


_COUNTS = frozenset({"violation", "witnessed", "late", "judged"})
"""The kinds of a finding whose counts word a check's violations."""


def _since(
    held: Held, told: _Told, tallied: Sequence[Tallied]
) -> tuple[Held, list[Tallied]]:
    """Return the findings of `held` and the tallies of `tallied` that came after
    `told.basis`, the failure that `_decide` decides from, was told, when `told.closed`
    was held and the first `told.counted` tallies were kept: each count above
    the one held then, with every mark of `verdict.MARKS` and every judged read,
    which count no event alone and decide which properties are promised
    (`verdict.outcome`), with every read of a stage, which names a unit of the
    words of its storage error (`verdict.Kind`), and each later tally. Of a
    property in a pass that a violation, recorded or tallied, came after that,
    every count of its violations, waits, and judged reads and every tally count
    whole, so the words of that violation give the counts of the property's check
    in the record (`verdict.fold`)."""
    grown: dict[tuple[int, int, Finding], int] = {}
    for key, kept in held.items():
        old = told.closed.get(key)
        grown[key] = kept.n - (0 if old is None else old.n)
    later = list(tallied[told.counted :])
    grew: set[tuple[Pass | None, Property | None]] = {
        (p, t.property) for p, _, t in later if t.violations
    }
    for (_, _, f), n in grown.items():
        if n > 0 and f.kind in ("violation", "witnessed"):
            grew.add((f.pass_, f.prop))
    since: Held = {}
    for key, kept in held.items():
        f, n = key[2], grown[key]
        if (f.pass_, f.prop) in grew and f.kind in _COUNTS:
            since[key] = kept
        elif n > 0 or f.kind in ("judged", "read") or f.kind in MARKS:
            since[key] = kept._replace(n=n)
    whole = [t for t in tallied[: told.counted] if (t[0], t[2].property) in grew]
    return since, [*whole, *later]


def _noted(lead: ErrorInfo, then: ErrorInfo) -> ErrorInfo:
    """Return `lead` with `then` after its words as a note, as `errors.noted` words
    it, unless the words of `lead` already hold those of `then`."""
    err = PrismError(lead.kind, lead.message, lead.rank)
    noted(err, [PrismError(then.kind, then.message, then.rank)])
    return lead.model_copy(update={"message": error_words(err)})


def _wired(value: Json, what: str) -> Json:
    """Return `value`, `what` a scenario's step sends to other ranks, as the hub
    delivers it, a JSON round trip, so a tuple comes back as a list. Raises
    `PrismError` with kind `internal` (exit 70), a bug in the scenario, worded
    `<what> that JSON cannot encode: <why>`, when JSON cannot encode it."""
    try:
        return json.loads(json.dumps(value))
    except (TypeError, ValueError) as err:
        raise PrismError(
            ErrorKind.INTERNAL, f"{what} that JSON cannot encode: {err}"
        ) from err


STEP_PER_RANK = (
    "step in a scenario of PER_RANK_SCENARIOS, which a target list, a neighbor, or "
    "node_sweep runs on only some of the job's ranks"
)
"""The words of the failure of a step in a scenario of `PER_RANK_SCENARIOS`."""


def bounded_call_running() -> bool:
    """Return whether a bounded step's call still runs in its thread in this
    process, as a call that never returned before its wait ended does."""
    return any(thread.is_alive() for thread in _RUNNING_CALLS)


def _bounded(ctx: RunContext, fn: Callable[[], Json], bound: str) -> Json:
    """Run `fn` in a daemon thread named `bound` and store its value or exception.
    A failure before the wait ends, such as a thread that cannot start, still
    reaches the gather and broadcast. A lost rank or an interrupt propagates
    without reaching them.
    The rank waits at most `PRISM_RDZV_TIMEOUT_S` from the start, checking every
    second and after the last join that every rank is alive. If the thread still
    runs when the wait ends, even on a loss or interrupt, keep it visible to
    `bounded_call_running`. After the wait, each rank sends its innermost
    Python frame, as a function, base filename, and line number, or `an unknown
    frame` if its thread still runs but the frame lookup fails or finds no frame,
    or None if its thread ended or never started. Rank 0 groups the waiting ranks
    by frame (`_late_words`) and broadcasts the words to every rank, or None when
    every thread ended. Each rank whose call was still running raises
    `ScenarioError` with kind `scenario_error`, naming the stage, call, limit,
    and those ranks and frames. The call goes on in its thread and the runner
    ignores its later value or error. Otherwise the rank raises any failure it
    kept before the wait ended, returns the call's value, or raises the call's
    exception."""
    result: dict[str, tuple[Json, BaseException | None]] = {}

    def call() -> None:
        try:
            result["call"] = fn(), None
        except BaseException as err:  # noqa: BLE001, the rank thread re-raises it
            result["call"] = None, err

    wait_error: Exception | None = None
    late: threading.Thread | None = None
    try:
        limit = rdzv_timeout_s()
        thread = threading.Thread(target=call, name=bound, daemon=True)
        deadline = time.monotonic() + limit
        try:
            thread.start()
            while thread.is_alive() and (remaining := deadline - time.monotonic()) > 0:
                thread.join(min(1.0, remaining))
                ctx.comm.check_alive()
        finally:
            if thread.is_alive():
                late = thread
                _RUNNING_CALLS.append(thread)
    except RankLost:
        raise
    except Exception as err:  # noqa: BLE001, every rank must still reach the gather
        wait_error = err

    where = None
    if late is not None:
        try:
            ident = late.ident
            assert ident is not None
            frame = sys._current_frames()[ident]
            code = frame.f_code
            filename = os.path.basename(code.co_filename)
            where = f"{code.co_name} ({filename}:{frame.f_lineno})"
        except Exception:  # noqa: BLE001, a frame lookup failure cannot skip the gather
            where = "an unknown frame"
    frames = ctx.comm.gather(where)
    words = (
        _late_words(frames)
        if frames is not None and any(frame is not None for frame in frames)
        else None
    )
    words = ctx.comm.broadcast(words)
    if where is not None:
        raise ScenarioError(
            ErrorKind.SCENARIO_ERROR,
            f"{ctx.store._stage}'s {bound} did not finish within {limit:g} s "
            f"on {words}, PRISM_RDZV_TIMEOUT_S",
        )
    if wait_error is not None:
        raise wait_error
    value, error = result["call"]
    if error is not None:
        raise error
    return value


def _late_words(frames: Sequence[str | None]) -> str:
    """Name the ranks in each of the first four frames, in lowest rank order,
    and count the ranks and frames beyond those. Each group names at most eight
    ranks or ranges of ranks, then counts its other ranks."""
    grouped: dict[str, list[int]] = {}
    for rank, frame in enumerate(frames):
        if frame is not None:
            grouped.setdefault(frame, []).append(rank)

    groups = list(grouped.items())
    words = []
    for frame, ranks in groups[:4]:
        runs = []
        named = 0
        for _, group in groupby(enumerate(ranks), key=lambda pair: pair[1] - pair[0]):
            run = [rank for _, rank in group]
            if len(run) >= 3:
                runs.append(f"{run[0]}-{run[-1]}")
            else:
                run = run[: 8 - len(runs)]
                runs.extend(map(str, run))
            named += len(run)
            if len(runs) == 8:
                break
        numbers = ", ".join(runs)
        if named < len(ranks):
            numbers += f" and {len(ranks) - named} more"
        rank_word = "rank" if len(ranks) == 1 else "ranks"
        words.append(f"{rank_word} {numbers} in {frame}")
    rest = groups[4:]
    if rest:
        count = sum(len(ranks) for _, ranks in rest)
        rank_word = "rank" if count == 1 else "ranks"
        frame_word = "frame" if len(rest) == 1 else "frames"
        words.append(f"{count} more {rank_word} in {len(rest)} {frame_word}")
    return " and ".join(words)


def agree_step(
    ctx: RunContext,
    fn: Callable[[], Json],
    combine: Callable[[list[Json]], Json] | None,
    bound: str | None = None,
) -> tuple[ErrorInfo | None, Json]:
    """Run `fn` as this rank's part of a scenario's own step, `RunContext.step`,
    under the capture of the stage that `ctx.store` is in, and agree on it as the
    runner agrees on its own steps (`_agree`), with what `fn` returned as this
    rank's doc. Return the failure that the ranks agreed on and None, or None and
    every rank's result in rank order, or what rank 0's `combine` made of them,
    each as the hub delivers it. A result that JSON cannot encode fails this
    rank's part, and a `combine` that raises, or makes what JSON cannot encode,
    fails rank 0's part (`_wired`). The agreement keeps every rank's store and
    failure in the custody of the run that built `ctx` (`RunContext._custody`),
    or in a custody of its own for a context that no run built, a part's failure
    of the teardown stage after the agreed end as one of that stage
    (`_Custody.note`). Every rank raises the agreed failure as a `StepFailed`,
    which the agreement of the runner's step then carries from every rank
    again, and which adds nothing there, since rank 0 told it (`_Custody.told`).

    With `bound` set, `_bounded` runs `fn` in a thread of its own and agrees on
    which ranks still wait, inside the same capture and before `_wired` checks
    the result. With `bound` None, `fn` runs on the calling thread with no extra
    collectives.

    Raises `PrismError` with kind `internal` (exit 70), a bug in the scenario,
    before it meets any rank, in a scenario of `PER_RANK_SCENARIOS`
    (`RunContext.per_rank`), which a target list, a neighbor, or `node_sweep`
    runs on only some of the job's ranks. Every other scenario sees the whole
    job as its group, so `ctx.rank` is the job's rank and world here."""
    if ctx.per_rank:
        raise PrismError(ErrorKind.INTERNAL, STEP_PER_RANK)
    custody = _Custody() if ctx._custody is None else ctx._custody
    rank, stage = ctx.rank.rank, ctx.store._stage
    part = _Outcome(rank, custody, ctx, stage)
    result: Json = None
    with part.capture():
        result = _wired(
            fn() if bound is None else _bounded(ctx, fn, bound), "a result of step"
        )
    made: list[Json] = []

    def joined(results: list[Json]) -> ErrorInfo | None:
        own = _Outcome(rank, custody, ctx, stage)
        with own.capture():
            if combine is None:
                first = json.dumps(results[0], separators=(",", ":"))
                same = all(
                    json.dumps(result, separators=(",", ":")) == first
                    for result in results[1:]
                )
                made.append({"same": results[0]} if same else results)
            else:
                made.append(
                    _wired(combine(results), "what combine made of step's results")
                )
        return own.error

    torn = stage == "teardown"
    agreed = _agree(ctx, custody, rank, part.error, doc=result, judge=joined, torn=torn)
    if agreed is not None:
        return agreed, None
    told: Json = ctx.comm.broadcast(made[0] if made else None)
    if combine is None and isinstance(told, dict):
        encoded = json.dumps(told["same"], separators=(",", ":"))
        told = [json.loads(encoded) for _ in range(ctx.rank.world_size)]
    return None, told


SCHEDULER_NODE_VAR = "SLURMD_NODENAME"
"""The variable in which Slurm gives a job step the name of its node, which
`RanksInfo.node_names` records because a site can name nodes otherwise than
their hostnames (sbatch(1) and srun(1), OUTPUT ENVIRONMENT VARIABLES)."""


class _JobLayout(NamedTuple):
    """What this rank runs in a job, settled before it connects. `templates` are the
    distinct targets of both roles in `RunRecord.targets` order and `paths` their
    expansions on this rank. `phases` are the phases of `scenario` for `params`.
    `mine` and `my_params` are the neighbor's on a neighbor rank and the job's
    otherwise, `nb_phase` is the neighbor's measured phase, and `node_name` is this
    rank's `SCHEDULER_NODE_VAR`, None when unset or empty, and `policy_lead_ns` is
    the lead its `launch.sh` waited, as `_policy_lead_ns` reads it. After the rank
    connects, the runner reads its phases only from `phases` and `nb_phase`."""

    scenario: Scenario[Any]
    params: ParamsBase
    phases: Sequence[PhaseSpec]
    rank: RankContext
    slot: Slot
    neighbor: NeighborSpec | None
    victim_targets: list[str]
    neighbor_targets: list[str]
    templates: list[str]
    paths: list[str]
    mine: Scenario[Any]
    my_params: BaseModel
    nb_phase: PhaseSpec | None
    drop_hook: list[str] | None
    declared: frozenset[Property]
    node_name: str | None
    policy_lead_ns: int | None

    @property
    def victim(self) -> bool:
        return self.slot.role == "victim"

    @property
    def leads(self) -> bool:
        return self.slot.group_rank == 0

    @property
    def template(self) -> str:
        return self.templates[self.slot.target_index]

    @property
    def describes(self) -> bool:
        # A target both roles use is described once, by the victim's lead.
        return self.leads and (self.victim or self.template not in self.victim_targets)

    @property
    def target_path(self) -> str:
        return self.paths[self.slot.target_index]

    @property
    def per_rank_target(self) -> int | None:
        # A one-target job records no target index.
        return self.slot.target_index if len(self.templates) > 1 else None

    @property
    def sweep(self) -> int | None:
        return getattr(self.params, "node_sweep", None)

    @property
    def passes(self) -> tuple[Pass | None, ...]:
        return (None,) if self.neighbor is None else get_args(Pass)

    @property
    def lead_ns(self) -> int:
        return 0 if self.neighbor is None else round(self.neighbor.lead_s * 10**9)

    @property
    def qos_cap_bps(self) -> float | None:
        if self.neighbor is None or len(set(self.neighbor_targets)) > 1:
            return None
        return self.neighbor.qos_cap_bps

    @property
    def windows(self) -> list[tuple[list[PhaseSpec], list[int] | None]]:
        """Each phase window of a pass, its lead phase then the lead's co-phases,
        with the nodes whose ranks run it, None for all."""
        # Under node_sweep each measured phase runs once per run of `sweep`
        # consecutive nodes, and the other nodes sit it out. Only scenarios of
        # PER_RANK_SCENARIOS, which declare no co-phase, run under node_sweep.
        n, k = self.rank.num_nodes, self.sweep
        windows: list[tuple[list[PhaseSpec], list[int] | None]] = []
        for spec in self.phases:
            if spec.window is not None:
                windows[-1][0].append(spec)
            elif k is None or spec.kind is not SpanKind.MEASURED:
                windows.append(([spec], None))
            else:
                windows += [
                    ([spec], list(range(g, min(g + k, n)))) for g in range(0, n, k)
                ]
        return windows

    def own_phase(
        self, spec: PhaseSpec, nodes: list[int] | None, contended: bool
    ) -> PhaseSpec | None:
        """Return the phase this rank runs for `spec`, or None when it sits it out."""
        if not self.victim:
            return self.role_phase(self.slot.role, spec) if contended else None
        if nodes is not None and self.rank.node_rank not in nodes:
            return None
        return spec

    def role_phase(self, role: Role | None, spec: PhaseSpec) -> PhaseSpec:
        """Return the phase that ranks of `role` run for `spec` when they run one:
        `nb_phase` for the neighbor and `spec` otherwise."""
        return (self.nb_phase or spec) if role == "neighbor" else spec

    def context(
        self,
        comm: Comm,
        clock: Clock,
        sleep: Callable[[int], None],
        run_id: str,
        placed: list[Any],
        custody: _Custody,
        cursor: Cursor | None,
    ) -> RunContext:
        """Return what this rank's scenario sees of run `run_id`, with each distinct
        mount of the job's ranks once, in the order of the lowest job rank that holds
        it, and their `common_promises`, less what the scenario's optional `unpromised`
        takes from them for its params, its group's rank, the mounts, and those
        promises, from `placed`, those distinct `[fs_type, mount_options]` pairs,
        whether the scenario is one of `PER_RANK_SCENARIOS`, the run's `custody`, which
        only `RunContext.step` reads, and `cursor`, the rank's `syncfs` fd of its
        target."""
        # The scenario sees its group as the job, so it keeps its files apart from
        # other targets' groups and reads peers only on its own target. The
        # neighbor's run id suffix keeps its files apart from the victim's.
        group = replace(
            self.rank, rank=self.slot.group_rank, world_size=self.slot.group_size
        )
        own_id = run_id if self.victim else run_id + "-nb"
        # The record keeps one check per property for the whole job, so every
        # group's promises come from every job rank's mount.
        mounts = tuple((fs_type, options) for fs_type, options in placed)
        promises = common_promises(mounts, declared=self.declared)
        unpromised = getattr(self.mine, "unpromised", None)
        if unpromised is not None:
            promises -= unpromised(self.my_params, group, mounts, promises)
        return RunContext(
            group,
            comm,
            clock,
            sleep,
            Path(self.target_path),
            own_id,
            promises,
            mounts,
            self.mine.name in PER_RANK_SCENARIOS,
            self.declared,
            _custody=custody,
            cursor=cursor,
        )


def _job_layout(
    scenario_name: str,
    target: str | list[str],
    params_input: Mapping[str, Any],
    environ: Mapping[str, str],
    job: JobSpec | None,
    declared: Collection[Property] = (),
) -> _JobLayout:
    """Return this rank's layout of the job, with the declared promises of `job`,
    or `declared` without one. Raises every error `run_job` raises before any rank
    connects."""
    scenario = load_scenario(scenario_name)()
    given = {"params": params_input}
    if job is not None:
        given |= job.model_dump(exclude={"params", "target"})
    require_utf8(given)
    params = validate_model(
        scenario.Params, params_input, f"params for {scenario.name}"
    )
    nb_run = check_job(scenario, params, target, job)
    phases = scenario.phases(params)
    _check_co_phases(phases)
    rank = RankContext.resolve(environ)
    if job is not None:
        # A rank of another job file is refused even where the launcher gives no
        # token, as under the plain env contract.
        rank = replace(rank, job_token=f"{rank.job_token or ''}/{job.job_id}")
    _check_placement(rank, job)
    nb = None if job is None else job.neighbor
    victim_targets, neighbor_targets = _role_targets(target, nb)
    templates = list(dict.fromkeys(victim_targets + neighbor_targets))
    paths = [expand_target(t, environ) for t in templates]
    nb_phase = None
    if nb_run is not None:
        nb_phase = next(
            s for s in nb_run[0].phases(nb_run[1]) if s.kind is SpanKind.MEASURED
        )
    slot = rank_layout(rank, job)
    victim = slot.role == "victim"
    mine, my_params = (scenario, params) if nb_run is None or victim else nb_run
    return _JobLayout(
        scenario=scenario,
        params=params,
        phases=phases,
        rank=rank,
        slot=slot,
        neighbor=nb,
        victim_targets=victim_targets,
        neighbor_targets=neighbor_targets,
        templates=templates,
        paths=paths,
        mine=mine,
        my_params=my_params,
        nb_phase=nb_phase,
        drop_hook=None if job is None else job.cache_drop,
        declared=frozenset(declared if job is None else job.promises or ()),
        node_name=environ.get(SCHEDULER_NODE_VAR) or None,
        policy_lead_ns=_policy_lead_ns(environ),
    )


def _check_co_phases(phases: Sequence[PhaseSpec]) -> None:
    """Raise `PrismError` with kind `internal` (exit 70), a bug in the scenario, at
    the first co-phase of `phases` that breaks a rule of `PhaseSpec`."""
    lead: PhaseSpec | None = None
    for spec in phases:
        if spec.window is None:
            lead = spec
            continue
        if lead is None or spec.window != lead.name:
            raise PrismError(
                ErrorKind.INTERNAL,
                f"phase {spec.name!r} shares the window of {spec.window!r}, which "
                "is not the lead phase before it",
            )
        fields = [
            ("kind", spec.kind.value, lead.kind.value),
            ("cache", spec.cache.value, lead.cache.value),
            ("stonewall_ns", spec.stonewall_ns, lead.stonewall_ns),
        ]
        for name, mine, its in fields:
            if mine != its:
                raise PrismError(
                    ErrorKind.INTERNAL,
                    f"co-phase {spec.name!r} has {name} {mine}, its lead "
                    f"{lead.name!r} has {its}",
                )
        if spec.iterations != 0:
            raise PrismError(
                ErrorKind.INTERNAL,
                f"co-phase {spec.name!r} has iterations {spec.iterations}, a co-phase "
                "has 0",
            )


def _policy_lead_ns(environ: Mapping[str, str]) -> int | None:
    """Return the CPU policy lead in ns that `LEAD_VAR` gives, 0 when it is unset,
    since then no `launch.sh` waited one, and None when it holds no whole number."""
    value = environ.get(LEAD_VAR)
    if value is None:
        return 0
    return int(value) if re.fullmatch(r"[0-9]{1,18}", value) else None


class _Gathered(NamedTuple):
    """One phase of one step as rank 0 gathered it from every rank, or, with no rank
    phases, the raw docs and readings of a phase that failed or that a lost rank
    kept rank 0 from gathering, or under a phase named `verify` the raw docs of the
    verify stage. `failed` marks the lead of such a window once it started, whose
    readings the record keeps as `failed_phase`."""

    spec: PhaseSpec
    pass_: Pass | None
    nodes: list[int] | None
    ranks: list[RankPhase]
    raws: list[Any]
    scans: list[ScanTally | None]
    revisits: list[RevisitTally | None]
    children: list[ChildRecord | None]
    counters: list[ClientCounters]
    node_counters: list[NodeCounters]
    mount_state: list[MountState]
    prepared: list[CacheInfo | None]
    failed: bool = False


class _Ending(NamedTuple):
    """What a rank knows of how its run ended beside its custody, which `_ended`
    decides the run's failure from: `torn`, each failure of a last teardown stage
    or a workdir removal that a lost rank kept from every agreement, this rank's
    own, and on rank 0 at the end of the run every other rank's too (`_close`,
    `_collected`); `unwritten`, each failure of rank 0's writes of the record and
    of the print of its path; and `lost`, each lost rank or collective mismatch,
    in the order this rank met them."""

    torn: tuple[ErrorInfo, ...] = ()
    unwritten: tuple[ErrorInfo, ...] = ()
    lost: tuple[ErrorInfo, ...] = ()


class _Run(NamedTuple):
    """What a rank's run of a job ended with. `peers`, `facts`, `idles`, `saved`,
    `infos`, and `gathered` are what rank 0 gathered, and None or empty on the other
    ranks. `owns_workdir` says this rank removes its workdir: it created it and did
    not leave the run on its own (`_passes`). `teardown` is the record's `teardown`
    state, `stages` the time in each untimed stage, `ending`
    what this rank knows of how the run ended, which `failure` was decided from
    (`_ended`), and `custody` what the rank holds of every rank's findings and
    failures. `findings_complete` is the record's, which only rank 0's end of
    the run sets (`_collected`)."""

    run_id: str
    ctx: RunContext
    start: Calibration
    end: Calibration | None
    anchor_wall_ns: int
    anchor_ns: int
    peers: list[Any] | None
    facts: list[Any] | None
    idles: list[Any] | None
    saved: list[Any] | None
    infos: list[Any] | None
    gathered: list[_Gathered]
    failure: ErrorInfo | None
    owns_workdir: bool
    teardown: TeardownState
    stages: _Stages
    ending: _Ending
    custody: _Custody
    findings_complete: bool = False


def _node_clock_ns(run: _Run, peers: list[Any]) -> list[tuple[int, int]] | None:
    """Return, for each node of `peers` in node order, the least and the greatest
    that its wall clock minus the record's clock can have been at either of rank
    0's calibrations, or None without an end calibration. A rank's wall clock is
    its clock plus its `walls_ns` entry, its clock is rank 0's plus its offset
    within `offset_err_ns`, and the record's clock is rank 0's clock plus
    `anchor_wall_ns - anchor_ns`. Every rank of a node reads one wall clock, so
    a node's range covers each of its ranks'."""
    if run.end is None:
        return None
    to_wall = run.anchor_wall_ns - run.anchor_ns
    found: dict[int, tuple[int, int]] = {}
    for rank, (_, node, *_) in enumerate(peers):
        for cal in (run.start, run.end):
            err, (least, most) = cal.offset_err_ns(rank), cal.walls_ns[rank]
            lo = cal.offsets_ns[rank] - err + least - to_wall
            hi = cal.offsets_ns[rank] + err + most - to_wall
            old = found.get(node, (lo, hi))
            found[node] = (min(old[0], lo), max(old[1], hi))
    return [found[node] for node in sorted(found)]


def _run(
    layout: _JobLayout,
    comm: Comm,
    clock: Clock,
    sleep: Callable[[int], None],
    prepare_cache: PrepareCache,
    measured: Callable[[_Run], None],
    synced: tuple[Cursor | None, Fault | None],
) -> _Run:
    """Run the job on this rank, from the start calibration to the workdir removal,
    with `synced`, what `baseline_sync` gave for the rank's target. Every rank calls
    `measured` with the run so far once the last pass verified, before teardown,
    and a failure it raises fails the run. After a failure that every rank agreed
    on, every rank calls it with the failed run before teardown, and an `IoError`
    it raises then comes after the failure, by `_ended`."""
    domain = clock_domain() if clock is _MONOTONIC else None
    start = calibrate(comm, clock, domain=domain)
    # The least offset, so started_at is never later than the work it starts.
    anchor_ns = clock.now_ns()
    anchor_wall_ns = anchor_ns + wall_offset(clock)[0]
    cursor, prior = synced
    # Each rank's baseline error rides with the first gather after it, which
    # every rank reaches, so the record keeps it however the run ends.
    peers = comm.gather(
        (
            socket.gethostname(),
            layout.rank.node_rank,
            layout.per_rank_target,
            layout.slot.role,
            layout.node_name,
            None if prior is None else [prior.errno, prior.path],
        )
    )
    # Before the idle window, since resolving each target's mount, running a tool's
    # version flag, and hashing the tool may send RPCs.
    node_reader = layout.rank.local_rank == 0
    mine = (
        node_facts(layout.rank.node_rank, layout.paths).model_copy(
            update=node_tools(layout.params.tools())._asdict()
        )
        if node_reader
        else None
    )
    nfs_mounts = nfs_mount_points(layout.paths) if node_reader else []
    # mountstats counts every process on the node, so one rank per node and
    # mount reads it, and the others hold off the target until rank 0 has every
    # verdict.
    mount = mount_entry(host_listing(MOUNTINFO), os.path.realpath(layout.target_path))
    known = (
        known_target(layout.target_path, layout.template, mount)
        if layout.describes
        else None
    )
    slot = layout.slot
    described: list[list[Any]] | None = comm.gather(
        [
            None if known is None else [slot.target_index, known.model_dump()],
            [mount.fs_type, mount.options],
        ]
    )
    saved = _saved(layout, None if described is None else [k for k, _ in described])
    watched = mount if _first_on_node(comm, layout.rank, mount.mount_point) else None
    idles = comm.gather(
        None if watched is None else _idle_window(watched.mount_point, sleep)
    )
    # Once every idle window has ended, so no RPC of the capability probes, such as
    # a server-side copy that completes after the probe returns, counts as use.
    comm.barrier()
    if mine is not None:
        caps = probe_mounts(layout.paths, clock)
        mounts = [
            None if m is None else m.model_copy(update={"capabilities": c})
            for m, c in zip(mine.mounts, caps, strict=True)
        ]
        mine = mine.model_copy(update={"mounts": mounts})
    facts = comm.gather(None if mine is None else mine.model_dump())
    notice: list[Any] | None = None
    if described is not None:
        distinct: dict[str, list[Any]] = {}
        for _, entry in described:
            distinct.setdefault(json.dumps(entry, sort_keys=True), entry)
        notice = [new_run_id(layout.scenario.name), list(distinct.values())]
    run_id, placed = comm.broadcast(notice)
    custody = _Custody()
    ctx = layout.context(comm, clock, sleep, run_id, placed, custody, cursor)
    if layout.rank.rank == 0:
        ctx.calibrations.append(start)
    stages = _Stages(layout.rank.rank, clock)
    run = partial(
        _Run,
        run_id=run_id,
        ctx=ctx,
        start=start,
        anchor_wall_ns=anchor_wall_ns,
        anchor_ns=anchor_ns,
        peers=peers,
        facts=facts,
        idles=idles,
        saved=saved,
        stages=stages,
        custody=custody,
    )

    def verified(
        infos: list[Any] | None,
        gathered: list[_Gathered],
        end: Calibration | None,
        owns: bool,
        failure: ErrorInfo | None,
    ) -> None:
        measured(
            run(
                end=end,
                infos=infos,
                gathered=gathered,
                failure=failure,
                owns_workdir=owns,
                teardown="pending",
                ending=_Ending(),
            )
        )

    infos, gathered, end, failure, owns, teardown, ending = _passes(
        layout,
        ctx,
        custody,
        prepare_cache,
        watched,
        nfs_mounts,
        verified,
        stages,
        start,
        domain,
    )
    return run(
        end=end,
        infos=infos,
        gathered=gathered,
        failure=failure,
        owns_workdir=owns,
        teardown=teardown,
        ending=ending,
    )


def _passes(
    layout: _JobLayout,
    ctx: RunContext,
    custody: _Custody,
    prepare_cache: PrepareCache,
    mount: MountEntry | None,
    nfs_mounts: list[str],
    verified: Callable[
        [
            list[Any] | None,
            list[_Gathered],
            Calibration | None,
            bool,
            ErrorInfo | None,
        ],
        None,
    ],
    stages: _Stages,
    start: Calibration,
    domain: str | None,
) -> tuple[
    list[Any] | None,
    list[_Gathered],
    Calibration | None,
    ErrorInfo | None,
    bool,
    TeardownState,
    _Ending,
]:
    """Describe the target, create the workdirs, run every pass, call `verified`
    as one agreed step once the last pass verified, tear down, and remove the
    workdirs of a passing run, returning `_Run`'s fields. After an agreed failure
    it calls `verified` with the failure before teardown, keeps any `Exception` that
    `verified` raises, such as an `IoError` of the write, as a failed write of the
    record (`_Ending.unwritten`) with the kind that `error_info` gives it, and
    leaves the workdir of the failed run to the caller. When `verified` raises
    `Terminated`, the rank runs only the scenario's `release` step (`_tear_down`)
    before `Terminated` propagates. Rank 0 gathers `stages` before `verified`. The
    ranks agree how the run ended once the last pass verified and `verified` ran,
    or once they agreed on a failure. A rank that meets
    `RankLost`, `Terminated`, or another exception it does not catch before then
    leaves the run on its own (`alone`), also in the deferred work that it runs
    alone after a loss ends a phase window (`_measure_phase`). It runs only the
    scenario's `release` step
    (`_tear_down`), or no further step when it was in a victim's teardown between
    passes, and it gives up the removal of the workdir it created, rank 0 included,
    since other ranks may still verify there or run their deferred work there alone.
    On `Terminated` the rank removes the workdir it created, best effort, when it is
    rank 0 or has not left the run on its own, and lets `Terminated` propagate. So
    rank 0 removes its workdir when SIGTERM stops it before its teardown stage ends,
    also after a loss, and after the agreement any rank that SIGTERM stops in the
    teardown stage removes the workdir it created. Rank 0's removal on `Terminated`
    reaches no record, since rank 0 writes none after SIGTERM. Another exception it
    does not catch propagates with the workdir left in place. The
    failure it returns is what `_ended` decides from the `_Ending` it returns."""
    # A rank lost in any step lands in the except clause below, and the record keeps
    # what the passes reached, so the loop stays in this frame.
    comm, r = ctx.comm, layout.rank.rank
    infos: list[Any] | None = None
    gathered: list[_Gathered] = []
    end: Calibration | None = None
    failure: ErrorInfo | None = None
    owns = owes_teardown = killed = alone = torn_before = False
    # The lost rank or collective mismatch this rank met, the failure the run then
    # ended with on this rank, and rank 0's failed write of the failed record.
    lost: tuple[ErrorInfo, ...] = ()
    decided: ErrorInfo | None = None
    unwritten: tuple[ErrorInfo, ...] = ()
    try:
        try:
            # A per-rank target can name a node-local directory, so after each group's
            # lead creates its workdir, the first rank of each node and path creates any
            # it cannot see yet. Whichever rank creates a workdir removes it.
            first = _first_on_node(comm, layout.rank, ctx.workdir)
            begun = _Outcome(r, custody)
            info = None
            with begun.capture():
                if layout.describes:
                    info = target_info(layout.target_path, layout.template)
                owns = layout.leads and _make_workdir(ctx.workdir)
            failure = _agree(ctx, custody, r, begun.error)
            if failure is None:
                with begun.capture():
                    owns = owns or (first and _make_workdir(ctx.workdir))
                failure = _agree(ctx, custody, r, begun.error)
            infos = comm.gather(
                None if info is None else [layout.slot.target_index, info.model_dump()]
            )
            # A neighbor sets up before the first pass and verifies and tears down
            # after the last. The victim does all three in every pass, so a
            # mutating victim starts every pass from the same state.
            for i, pass_ in enumerate(layout.passes if failure is None else ()):
                last = i == len(layout.passes) - 1
                owes_teardown = True
                ctx.store._pass = pass_
                failure = _agreed(
                    ctx,
                    custody,
                    r,
                    "setup",
                    partial(_set_up, layout, ctx, i == 0, stages),
                )
                if failure is None:
                    failed = _run_phases(
                        layout,
                        ctx,
                        custody,
                        prepare_cache,
                        mount,
                        nfs_mounts,
                        pass_,
                        gathered,
                        stages,
                        start,
                    )
                    if failed is not None:
                        # Kept before the raw docs are gathered, so a rank lost in
                        # that gather adds to the failure and never replaces it.
                        failure = failed.error
                        _gather_failed(comm, failed, pass_, gathered, r)
                if failure is not None:
                    break
                if last:
                    end = calibrate(comm, ctx.clock, domain=domain)
                    if r == 0:
                        ctx.calibrations.append(end)
                verifies = last or layout.victim
                failure = _verify_step(layout, ctx, custody, r, stages, verifies)
                if failure is None and last:
                    # Only here has every rank's verify passed, so every rank
                    # meets this gather. _reduce skips an entry without rank
                    # phases, and _save reads only the spec's name.
                    _gather_verified(
                        comm, r, ctx.raw_docs.pop("verify", None), gathered
                    )
                if failure is None:
                    failure = _agreed(
                        ctx,
                        custody,
                        r,
                        "after_verify",
                        partial(_call_verified, ctx),
                        True,
                    )
                if failure is None and last:
                    stages.gather(comm, _writeback_doc(ctx))
                    done = partial(verified, infos, gathered, end, owns, None)
                    failure = _agreed(ctx, custody, r, "", done, True)
                if failure is not None or last:
                    break
                owes_teardown = not layout.victim
                torn = _Outcome(r, custody, ctx, "teardown")
                if layout.victim:
                    with stages.timed("teardown"):
                        _tear_down(layout, ctx, torn, False)
                between = _agreement(ctx, custody, r, torn.error, settle=True)
                failure, torn_before = between.outcome, between.raised
                if failure is not None:
                    break
        except RankLost as err:
            # Set first, so a SIGTERM that lands while this rank decides the loss
            # leaves a rank other than rank 0 removing nothing, and that SIGTERM
            # counts as one.
            alone = True
            try:
                lost = (error_info(err, r),)
                decided = _ended(ctx, custody, r, _Ending(lost=lost))
            except Terminated:
                killed = True
                raise
        except BaseException as err:
            # SIGTERM, or an exception that nothing handles, such as
            # KeyboardInterrupt, also one met in the deferred work that
            # _measure_phase runs alone after a loss, before the loss reaches the
            # handler above. Alone first, as above.
            alone = True
            killed = isinstance(err, Terminated)
            raise
        finally:
            # A scheduler may kill the job while teardown or the removal of the
            # failed run's workdir hangs on the storage that failed it, so the
            # failed record is written first, as a passing run's is.
            decided = decided or failure
            stopped: Terminated | None = None
            if decided is not None and not killed:
                try:
                    verified(infos, gathered, end, owns, decided)
                except Terminated as err:
                    killed, stopped = True, err
                except Exception as err:  # noqa: BLE001, teardown must still run
                    unwritten = (error_info(err, r),)
            # The last teardown stage runs on to the end of the workdir removal. A
            # killed rank runs its release step unlogged, so its last stage line
            # still names the stage it was killed in or after.
            if not killed:
                stages.start("teardown")
            down = _Outcome(r, custody, ctx, "teardown")
            if owes_teardown:
                # The comm stays broken after a loss, so the meeting below raises
                # the RankLost that a teardown collective saw again.
                with suppress(RankLost):
                    _tear_down(layout, ctx, down, alone or killed)
            if stopped is not None:
                raise stopped
        ending = _Ending(unwritten=unwritten, lost=lost)
        ending, teardown_state = _close(
            layout, ctx, custody, ending, down.error, torn_before, owns
        )
        stages.end("teardown")
    except Terminated:
        if owns and (r == 0 or not alone):
            _discard(ctx.workdir)
        raise
    # After a loss another survivor may still run its deferred work alone there.
    owns = owns and not alone
    failure = _ended(ctx, custody, r, ending)
    return infos, gathered, end, failure, owns, teardown_state, ending


def _end_doc(run: _Run) -> dict[str, Any]:
    """Return what this rank hands rank 0 through `Comm.finish`: its whole
    `ctx.store`, as each agreement carries it (`_agree`), each failure that its
    custody holds by job rank, as its own in a step that a lost rank interrupted
    (`_Custody.failed`), its own failure in each step after a told failure that
    no agreement told, with whether the step is of the teardown stage
    (`_Custody.own`), each failure of its last teardown stage or its workdir
    removal that a lost rank kept from every agreement (`_Ending.torn`), its
    time in each untimed stage, and its writeback errors (`_writeback_doc`)."""
    failed = sorted(run.custody.failed.items())
    return {
        "store": run.ctx.store.doc(),
        "failed": [[r, f.model_dump(mode="json")] for r, f in failed],
        "own": [[f.model_dump(mode="json"), t] for f, t in run.custody.own.values()],
        "torn": [t.model_dump(mode="json") for t in run.ending.torn],
        "stages": run.stages.ns,
        "writeback": _writeback_doc(run.ctx),
    }


def _writeback_doc(ctx: RunContext) -> list[list[str]]:
    """Return each writeback error of `ctx.writeback` as `[stage, errno, path]`,
    in order, the form that crosses the hub."""
    return [[stage, fault.errno, fault.path] for stage, fault in ctx.writeback]


def _writeback_errors(run: _Run, peers: list[Any]) -> list[WritebackError]:
    """Return the record's `writeback_errors`: for each rank in rank order, the
    error of its baseline `syncfs`, which `peers` holds, then the errors of its
    doc as rank 0 last held it, or before rank 0 held any, its own
    `ctx.writeback` alone."""
    docs = run.stages.writeback or [_writeback_doc(run.ctx)]
    entries = []
    for r, (_, node, *_, prior) in enumerate(peers):
        later = docs[r] if r < len(docs) else []
        for stage, err, path in ([["start", *prior]] if prior else []) + later:
            entries.append(
                WritebackError.model_validate(
                    {
                        "rank": r,
                        "node": node,
                        "stage": stage,
                        "errno": err,
                        "path": path,
                    }
                )
            )
    return entries


def _collected(
    layout: _JobLayout,
    run: _Run,
    docs: dict[int, Any],
    gone: set[int],
    late: dict[int, list[Any]],
) -> _Run:
    """Return `run` as rank 0 ends it once `Comm.finish` collected `docs`, each
    rank's `_end_doc` by job rank, its own included, `gone`, the ranks whose link
    closed before theirs arrived, and `late`, by job rank, each of its frames of an
    agreement that reached rank 0 only then. Each frame of `late` joins first, as an
    agreement's gather would have kept it (`_keep_late`), so a rank that left the
    run after it sent the frame still fails the run with the findings and the
    failure that the frame carried. Each rank's stage times are those of its doc,
    else those rank 0 last gathered. Each doc's store joins what rank 0 holds by
    `verdict.merge`, as an agreement's does, each failure that another rank's
    custody held joins rank 0's custody for each rank that it holds no failure of,
    each other rank's own failure after a told failure joins rank 0's as a note of
    that rank (`_Custody.note`), each other rank's teardown failures join rank 0's
    in rank order, and each rank in `gone` follows the losses rank 0 met, so
    `_ended` decides the run's failure again from all of them, and a rank whose
    findings or failures no agreement carried, as after a lost rank, still fails the
    run with them. The teardown is `failed` when `gone` holds a rank. The findings
    are complete when every rank's doc came, rank 0 met no lost rank, and no store
    held counts an `unsent` finding of a worker that died before it sent its own.
    Each rank's writeback errors are those of its doc, else those rank 0 last
    gathered, else none."""
    _keep_late(run.custody, late)
    old = run.stages.gathered or []
    run.stages.gathered = [
        docs[r]["stages"] if r in docs else old[r] if r < len(old) else {}
        for r in range(layout.rank.world_size)
    ]
    held = run.stages.writeback or []
    run.stages.writeback = [
        docs[r]["writeback"] if r in docs else held[r] if r < len(held) else []
        for r in range(layout.rank.world_size)
    ]
    torn = list(run.ending.torn)
    for r, doc in sorted(docs.items()):
        merge(run.custody.held, r, doc["store"])
        if r:
            for k, failed in doc["failed"]:
                run.custody.failed.setdefault(k, ErrorInfo.model_validate(failed))
            for own, last in doc["own"]:
                run.custody.note(r, ErrorInfo.model_validate(own), last)
            torn += [ErrorInfo.model_validate(t) for t in doc["torn"]]
    lost = [*run.ending.lost, *(error_info(RankLost(r), 0) for r in sorted(gone))]
    ending = run.ending._replace(torn=tuple(torn), lost=tuple(lost))
    complete = (
        len(docs) == layout.rank.world_size
        and all(e.kind is not ErrorKind.RANK_LOST for e in lost)
        and all(f.kind != "unsent" for _, _, f in run.custody.held)
    )
    return run._replace(
        failure=_ended(run.ctx, run.custody, 0, ending),
        teardown="failed" if gone else run.teardown,
        ending=ending,
        findings_complete=complete,
    )


def _tear_down(
    layout: _JobLayout, ctx: RunContext, down: _Outcome, alone: bool
) -> None:
    """Run this rank's part of the teardown stage, keeping the first failure in
    `down`: the scenario's optional `release` step, which stops its worker
    processes and threads and closes what it holds open, and then, unless the rank
    leaves the run `alone`, its `teardown`, which removes its files. `teardown` also
    runs after a `release` that raised, since its collectives meet the other
    ranks'. A rank leaves alone when it met `RankLost`, `Terminated`, or another
    exception the runner does not catch before every rank agreed how the run ended,
    and then its files stay, since rank 0 may still read them in verify. A raw doc
    that JSON cannot encode fails it last (`_raws_crossing`). The runner skips
    `release` when a bounded step's call still runs, since release could wait on it."""
    release = getattr(layout.mine, "release", None)
    if release is not None and not bounded_call_running():
        with down.capture():
            release(ctx, layout.my_params)
    if not alone:
        with down.capture():
            layout.mine.teardown(ctx, layout.my_params)
    with down.capture():
        _raws_crossing(ctx)


def _agreed(
    ctx: RunContext,
    custody: _Custody,
    rank: int,
    stage: str,
    action: Callable[[], object],
    settle: bool = False,
) -> ErrorInfo | None:
    """Run `action` as job rank `rank`'s part of a step of stage `stage`, and agree
    on the outcome, settling what rank 0 holds with `settle` (`_agree`)."""
    step = _Outcome(rank, custody, ctx, stage)
    with step.capture():
        action()
    return _agree(ctx, custody, rank, step.error, settle)


def _crossing(value: Json, what: str) -> Json:
    """Return `value`, `what` a scenario hands the runner to send to other ranks,
    once `json` encodes it, as the hub does. Raises `PrismError` with kind
    `internal` (exit 70), a bug in the scenario, worded `<what> that JSON cannot
    encode: <why>`, when it cannot, as for bytes, a set, or a `Path`, so the
    step that made it fails on its rank under the step's capture, and the rank
    still meets every other rank with its store."""
    try:
        json.dumps(value)
    except (TypeError, ValueError) as err:
        raise PrismError(
            ErrorKind.INTERNAL, f"{what} that JSON cannot encode: {err}"
        ) from err
    return value


def _verify_step(
    layout: _JobLayout,
    ctx: RunContext,
    custody: _Custody,
    rank: int,
    stages: _Stages,
    verifies: bool,
) -> ErrorInfo | None:
    """Run job rank `rank`'s part of the verify step of a pass and agree on it,
    settling what rank 0 holds. A rank that `verifies` calls the scenario's
    optional `exchange`, whose shares every rank then gets in rank order in
    `ctx.shared`, None for a rank whose `exchange` failed, and then, unless its
    `exchange` failed, its `verify`, both under the step's capture with the stage
    `verify`, where a share, a doc, or a raw doc that JSON cannot encode fails
    the rank's step (`_crossing`, `_raws_crossing`). The agreement carries the doc
    that `verify` returned, and rank 0 calls the scenario's optional `judge`
    there only when no rank failed, so with every rank's doc (`_agree`,
    `_judged`)."""
    step = _Outcome(rank, custody, ctx, "verify")
    scenario, params = layout.mine, layout.my_params
    exchange = getattr(scenario, "exchange", None)
    doc: Json = None
    if verifies:
        with stages.timed("verify"):
            if exchange is not None:
                share: Json = None
                with step.capture():
                    share = _crossing(exchange(ctx, params), "a share of exchange")
                shares = ctx.comm.gather(share)
                ctx.shared[:] = ctx.comm.broadcast(shares)
            if step.error is None:
                with step.capture():
                    try:
                        doc = _crossing(scenario.verify(ctx, params), "a doc of verify")
                        _raws_crossing(ctx)
                    finally:
                        _check_hazards(layout, ctx)
    judge = getattr(scenario, "judge", None)
    judged = None
    if judge is not None:
        judged = partial(_judged, layout, ctx, custody, stages, judge)
    return _agree(ctx, custody, rank, step.error, True, doc, judged)


def _judged(
    layout: _JobLayout,
    ctx: RunContext,
    custody: _Custody,
    stages: _Stages,
    judge: Callable[[RunContext, Any, list[Json]], None],
    docs: list[Json],
) -> ErrorInfo | None:
    """Call `judge`, the scenario's, on rank 0 with `docs`, every rank's verify
    doc in rank order, timed as a second part of the stage `verify` in `stages`,
    under a capture with the store stage `judge`, where a raw doc that JSON
    cannot encode fails it (`_raws_crossing`), and return rank 0's failure in
    it, or None."""
    step = _Outcome(0, custody, ctx, "judge")
    with stages.timed("verify"), step.capture():
        try:
            judge(ctx, layout.my_params, docs)
            _raws_crossing(ctx)
        finally:
            _check_hazards(layout, ctx)
    return step.error


def _check_hazards(layout: _JobLayout, ctx: RunContext) -> None:
    """Raise `PrismError` with kind `internal` (exit 70), a bug in the scenario,
    when `ctx.hazards` names a phase that no measured phase of this rank's role
    has, of `layout.phases` or on a neighbor rank `layout.nb_phase`. The runner
    calls it after `verify` and after `judge`, also when either raised, so wrong
    data that either kept still leads it."""
    measured = {
        layout.role_phase(layout.slot.role, p).name
        for p in layout.phases
        if p.kind is SpanKind.MEASURED
    }
    unknown = [name for name in ctx.hazards if name not in measured]
    if unknown:
        raise PrismError(
            ErrorKind.INTERNAL,
            f"hazards of phase {unknown[0]!r} recorded, but no measured phase has "
            "that name",
        )


def _call_verified(ctx: RunContext) -> None:
    while ctx.verified_calls:
        ctx.verified_calls.pop(0)()
    _raws_crossing(ctx)


def _set_up(layout: _JobLayout, ctx: RunContext, first: bool, stages: _Stages) -> None:
    if not (first or layout.victim):
        return
    with stages.timed("setup"):
        if first:
            check_requirements(layout.mine.requires, layout.target_path, ctx.comm)
        layout.mine.setup(ctx, layout.my_params)
    _raws_crossing(ctx)


class _Failed(NamedTuple):
    """A phase window that every rank agreed failed: the agreed `error`, the
    window's `nodes`, what this rank `kept` of each of its phases, as `_shares`
    gives it, and whether the window `started`, passing its agreement before
    `t0`, rather than failing before it, as in cache preparation."""

    error: ErrorInfo
    nodes: list[int] | None
    kept: list[_Share]
    started: bool


def _gather_failed(
    comm: Comm,
    failed: _Failed,
    pass_: Pass | None,
    gathered: list[_Gathered],
    rank: int,
) -> None:
    """Gather on rank 0 the raw docs that each rank kept in each phase of the
    `failed` window, with no rank phase, so the record keeps them as side files
    beside the failure, and with the lead's docs each rank's readings of the
    window, which become the record's `failed_phase` when the window started.
    Raises `RankLost` (kind `rank_lost`) when a rank is gone, once job rank
    `rank` kept its share of each phase that it had not gathered
    (`_gather_shares`)."""
    gathers = [
        partial(
            _gather_raws,
            comm,
            spec,
            pass_,
            failed.nodes,
            raw,
            gathered,
            read,
            failed.started and spec.window is None,
        )
        for spec, raw, read in failed.kept
    ]
    _gather_shares(
        rank, failed.kept, gathers, pass_, failed.nodes, gathered, failed.started
    )


def _ended(
    ctx: RunContext, custody: _Custody, rank: int, ending: _Ending
) -> ErrorInfo | None:
    """Return the failure that job rank `rank` knows its run ended with, from
    `ending`, or None when it knows of none, and end `custody` (`_Custody.end`),
    so no later step keeps a failure in `failed` (`_Custody.keep`). First comes the
    failure it decides from what it holds (`_decide`): until the ranks agreed on a
    failure, rank 0 decides from every rank's failure that an agreement carried,
    its own failure in a step that a lost rank interrupted, and at the end of the
    run each other rank's failure in that step that `Comm.finish` carried
    (`_collected`), and any other rank from its own failure in that step, which
    `_Outcome.capture` keeps in `custody` as it catches it, each with the
    findings it holds, those of the deferred work that it ran alone after a loss
    included (`_drain_alone`). Once the ranks agreed on a failure, that failure
    leads with its words and what came after it follows as a note, unless wrong
    data found after it leads while the agreed failure is no wrong data, with
    the agreed failure as its note (`_decide`). Then each failure of
    `ending.torn` is the failure when there was none and otherwise follows it as
    a note, as `errors.noted` words one, unless it is wrong data, which
    `_Outcome.capture` keeps in the store. Then each failure of
    `ending.unwritten` follows what came before as `verdict.outcome` ranks two
    failures in the order met, so it leads a skip and follows wrong data and any
    failure that ran. Each lost rank or collective mismatch of `ending.lost`
    comes last, as `verdict.outcome`'s loss, so a lost rank follows anything
    else, and a collective mismatch, a runner bug, leads all but wrong data.
    When the ranks agreed on no failure and `ending` holds no failure of `torn`
    or `unwritten`, the first of them is the loss of the first decision instead,
    so the faults of the teardown stage follow it there (`verdict.outcome`). It
    never judges what a lost rank did not report."""
    custody.end()
    lost = list(ending.lost)
    joins = not custody.told and not (ending.torn or ending.unwritten)
    first = lost.pop(0) if lost and joins else None
    known = _decide(ctx, custody, rank, first)
    for torn in ending.torn:
        if torn.kind is not ErrorKind.VERIFY_MISMATCH:
            known = torn if known is None else _noted(known, torn)
    for failed in ending.unwritten:
        known = outcome(
            {1: failed} if known is None else {0: known, 1: failed},
            {},
            (),
            frozenset(),
        )
    for loss in lost:
        known = outcome({} if known is None else {0: known}, {}, (), frozenset(), loss)
    return known


def _run_phases(
    layout: _JobLayout,
    ctx: RunContext,
    custody: _Custody,
    prepare_cache: PrepareCache,
    mount: MountEntry | None,
    nfs_mounts: list[str],
    pass_: Pass | None,
    gathered: list[_Gathered],
    stages: _Stages,
    start: Calibration,
) -> _Failed | None:
    """Run the phase windows of `pass_`, append what rank 0 gathers of each phase,
    and return the window that every rank agreed failed, if any, with what this
    rank kept of it for `_gather_failed`. A window that a lost rank ended from
    `t0` through its agreement, or whose gather a lost rank cut, leaves rank 0
    its own share of what it had not gathered (`_keep_own`), and the `RankLost`
    propagates."""
    for specs, nodes in layout.windows:
        contended = pass_ == "contended" and specs[0].kind is SpanKind.MEASURED
        own = layout.own_phase(specs[0], nodes, contended)
        co = specs[1:]
        watched = None if own is None else mount
        release = start if specs[0].aligned_start else None
        mine = [None] * len(specs) if own is None else [own, *co]
        lost = partial(
            _keep_lost, layout.rank.rank, ctx, specs, mine, pass_, nodes, gathered
        )
        failure, started, cached, phases, client, node, mount_state = _measure_phase(
            layout,
            ctx,
            custody,
            prepare_cache,
            own,
            co,
            watched,
            nfs_mounts,
            contended,
            stages,
            release,
            lost,
        )
        raws = _raws(ctx, mine)
        shares = _shares(specs, raws, _dumped(client, node, mount_state))
        if failure is not None:
            return _Failed(failure, nodes, shares, started)
        gathers = [
            partial(
                _gather_ran,
                layout,
                ctx,
                spec,
                phase,
                raw,
                own is not None,
                (client, node, mount_state, cached),
                pass_,
                nodes,
                gathered,
            )
            for spec, phase, raw in zip(specs, phases, raws)
        ]
        _gather_shares(layout.rank.rank, shares, gathers, pass_, nodes, gathered, True)
    return None


def _gather_ran(
    layout: _JobLayout,
    ctx: RunContext,
    spec: PhaseSpec,
    phase: RankPhase | None,
    raw: Any,
    ran: bool,
    readings: tuple[
        list[ClientCounters] | None,
        NodeCounters | None,
        MountState | None,
        CacheInfo | None,
    ],
    pass_: Pass | None,
    nodes: list[int] | None,
    gathered: list[_Gathered],
) -> None:
    """Gather from every rank its `phase` of `spec`, a phase of a window that
    passed, with its raw doc `raw`, the tallies it kept of the phase when it
    `ran` it, and the window's `readings` and cache prep, and append them to
    `gathered` on rank 0."""
    scans = revisit = child = None
    if ran:
        scans = ctx.scan_tallies.pop(spec.name, None)
        revisit = ctx.revisit_tallies.pop(spec.name, None)
        child = ctx.child_records.pop(spec.name, None)
    got = _gather_phase(
        ctx.comm, phase, layout.slot.role, raw, scans, revisit, child, *readings
    )
    if got is not None:
        gathered.append(_Gathered(spec, pass_, nodes, *got))


def _gather_shares(
    rank: int,
    shares: Sequence[_Share],
    gathers: Sequence[Callable[[], None]],
    pass_: Pass | None,
    nodes: list[int] | None,
    gathered: list[_Gathered],
    started: bool,
) -> None:
    """Call each of `gathers`, the gather of one phase of `shares` each, a window's
    or the verify stage's, which appends to `gathered` on rank 0 what it gathered
    from every rank. A `RankLost` that cuts them leaves job rank `rank`, when 0,
    its own share of the phase whose gather it cut and of each later one, kept by
    `_keep_own`, the window's lead marked failed when the window `started`, and
    propagates. Every gather of a phase's raw docs runs here."""
    for i, gather in enumerate(gathers):
        try:
            gather()
        except RankLost:
            _keep_own(rank, shares[i:], pass_, nodes, gathered, started)
            raise


_VERIFY_SPEC = PhaseSpec("verify", SpanKind.MEASURED, CachePolicy.AS_IS, 0)
"""The phase under which `gathered` keeps each rank's raw doc of the verify
stage."""


def _gather_verified(
    comm: Comm, rank: int, raw: Any, gathered: list[_Gathered]
) -> None:
    """Gather each rank's raw doc `raw` of the verify stage and keep them in
    `gathered` on rank 0, or on a loss rank 0's own (`_gather_shares`)."""
    no_readings: _Readings = (None, None, None)
    gather = partial(_gather_raws, comm, _VERIFY_SPEC, None, None, raw, gathered)
    _gather_shares(
        rank, [(_VERIFY_SPEC, raw, no_readings)], [gather], None, None, gathered, False
    )


def _raws(ctx: RunContext, mine: Sequence[PhaseSpec | None]) -> list[Any]:
    """Return, and drop from `ctx.raw_docs`, the raw doc that this rank kept of each
    phase of `mine`, a window's phases, None for a phase it sat out or kept none
    of."""
    return [None if s is None else ctx.raw_docs.pop(s.name, None) for s in mine]


def _shares(
    specs: Sequence[PhaseSpec], raws: Sequence[Any], readings: _Readings
) -> list[_Share]:
    """Return this rank's share of each phase of the window of `specs`: the spec,
    its raw doc in `raws`, and its readings, which are the window's `readings`
    under the lead, so the window keeps them once, under the lead's name, and
    none under a co-phase."""
    rest: list[_Readings] = [(None, None, None)] * (len(specs) - 1)
    return list(zip(specs, raws, [readings, *rest]))


def _keep_lost(
    rank: int,
    ctx: RunContext,
    specs: Sequence[PhaseSpec],
    mine: Sequence[PhaseSpec | None],
    pass_: Pass | None,
    nodes: list[int] | None,
    gathered: list[_Gathered],
    readings: _Readings,
) -> None:
    """Keep by `_keep_own` job rank `rank`'s share of the window of `specs`, which
    a lost rank ended between `t0` and the end of its agreement, once the
    window's deferred work ran: its raw doc of each phase of `mine` that it ran,
    and under the lead its own `readings` of the window."""
    _keep_own(rank, _shares(specs, _raws(ctx, mine), readings), pass_, nodes, gathered)


def _keep_own(
    rank: int,
    shares: Sequence[_Share],
    pass_: Pass | None,
    nodes: list[int] | None,
    gathered: list[_Gathered],
    started: bool = True,
) -> None:
    """When job rank `rank` is 0, keep in `gathered` its own `shares` of the phases
    of a window that a lost rank kept it from gathering, by `_keep_raws`, the
    window's lead marked failed when the window `started`, so `_record` makes
    rank 0's readings of it the record's `failed_phase`, also when it kept none,
    as when it sat the window out."""
    if rank != 0:
        return
    for spec, raw, read in shares:
        lead = started and spec.window is None
        _keep_raws(gathered, spec, pass_, nodes, [(raw, read)], lead)


def _keep_raws(
    gathered: list[_Gathered],
    spec: PhaseSpec,
    pass_: Pass | None,
    nodes: list[int] | None,
    got: list[tuple[Any, _Readings]],
    failed: bool,
) -> None:
    """Append to `gathered` the raw docs and readings `got` of `spec`, each rank's in
    rank order, with no rank phases, when it is `failed`, the lead of a window
    that failed after it started, which it marks so, or when a rank kept a doc or
    a reading."""
    docs = [doc for doc, _ in got]
    client, node, mount = _loaded([r for _, r in got])
    if failed or any(doc is not None for doc in docs) or client or node or mount:
        kept = _Gathered(
            spec, pass_, nodes, [], docs, [], [], [], client, node, mount, [], failed
        )
        gathered.append(kept)


def _gather_raws(
    comm: Comm,
    spec: PhaseSpec,
    pass_: Pass | None,
    nodes: list[int] | None,
    raw: Any,
    gathered: list[_Gathered],
    readings: _Readings = (None, None, None),
    failed: bool = False,
) -> None:
    """Gather each rank's raw doc `raw` of `spec` and its `readings`, and on rank 0
    keep them in `gathered` by `_keep_raws`, `failed` for the lead of a window
    that failed after it started."""
    got = comm.gather((raw, readings))
    if got is not None:
        _keep_raws(gathered, spec, pass_, nodes, got, failed)


def _measure_phase(
    layout: _JobLayout,
    ctx: RunContext,
    custody: _Custody,
    prepare_cache: PrepareCache,
    own: PhaseSpec | None,
    co: list[PhaseSpec],
    watched: MountEntry | None,
    nfs_mounts: list[str],
    contended: bool,
    stages: _Stages,
    release: Calibration | None,
    on_lost: Callable[[_Readings], None],
) -> tuple[
    ErrorInfo | None,
    bool,
    CacheInfo | None,
    Sequence[RankPhase | None],
    list[ClientCounters] | None,
    NodeCounters | None,
    MountState | None,
]:
    """Prepare the cache and run `own` and its co-phases `co` between counter
    readings, as one agreed step, and return its agreed failure, whether the step
    passed its agreement before `t0`, its cache prep, the `RankPhase` of each
    phase, None when the rank sits `own` out or the step failed, and its
    readings. The rank reads its mount's client counters and its target's statfs
    when it watches one, and its node's counters, with the `DELEGRETURN` counts
    of `nfs_mounts`, when it is the node's local rank 0 and runs `own`. With
    `release`, the start calibration of a phase whose spec sets `aligned_start`,
    every rank waits for `_await_release` before `t0`. Once every node has read
    its closing counters, every rank meets at a barrier and then calls what its
    phase passed to `ctx.defer_next`, timed as the stage `deferred`, whose
    failures join the phase's own as those of its other deferred work do
    (`_call_all`). A raw doc that JSON cannot encode then fails the step
    (`_raws_crossing`). A `RankLost` met from `t0` through the step's agreement
    ends the step. The rank then runs alone the work that its phase deferred and
    that has not run (`_drain_alone`), checks its raw docs so, calls `on_lost`
    with its readings of the step so far, and lets the loss propagate."""
    comm = ctx.comm
    # A rank that sits the phase out runs no scenario code in this step.
    step = _Outcome(layout.rank.rank, custody, ctx, "" if own is None else own.name)
    before: ClientReading | None = None
    phases: Sequence[RankPhase | None] = [None] * (1 + len(co))
    client = node = mount = None
    with stages.timed("prepare"):
        cached = _prepare_node_cache(layout, ctx, custody, prepare_cache, own, step)
    # Each node's cache preparation sends RPCs on the mount, so the first reading
    # waits until every node's has finished, and the other ranks of a node wait
    # here for its preparing rank.
    comm.barrier()
    if watched is not None and step.error is None:
        with step.capture():
            # statvfs of an NFS mount may send an FSSTAT or STATFS RPC, so it
            # comes before the first counter reading and after the second.
            statfs = read_statfs(layout.target_path)
            before = read_client(watched)._replace(
                at_ns=ctx.clock.now_ns(), statfs=statfs
            )
    # The first CPU and node snapshots come before the agreement, so the ranks'
    # differing read times do not widen start_spread_ns. The agreement is the
    # last collective before t0 except in an `aligned_start` phase, where
    # `_await_release` follows it and these snapshots also hold its wait.
    reads_node = own is not None and layout.rank.local_rank == 0
    node_before = read_node(nfs_mounts, ctx.clock.now_ns()) if reads_node else None
    cpu_before = None if own is None else _proc_stat()
    counters_before = {} if own is None else _read_counters(ctx)
    # Last, so the before reads' own IO stays out of the children's.
    io_before = None if own is None else read_proc_io()
    # A scenario may call collectives in its phase, so a rank that failed so far
    # must not sit the phase out alone.
    failure = _agree(ctx, custody, layout.rank.rank, step.error)
    if failure is not None:
        return failure, False, cached, phases, None, None, None
    if release is not None:
        _await_release(layout, ctx, release)
    try:
        if own is not None:
            phases = _timed_phase(
                layout,
                ctx,
                [own, *co],
                contended,
                step,
                (cpu_before, counters_before, io_before),
                stages,
            )
        comm.barrier()
        if watched is not None and before is not None:
            with step.capture():
                after = read_client(watched)._replace(at_ns=ctx.clock.now_ns())
                after = after._replace(statfs=read_statfs(layout.target_path))
                place = (layout.rank.node_rank, layout.per_rank_target)
                client = client_delta(before, after, *place)
                mount = mount_state_delta(before, after, *place)
        if node_before is not None:
            node = node_delta(
                node_before,
                read_node(nfs_mounts, ctx.clock.now_ns()),
                layout.rank.node_rank,
            )
        # Work that readies a later phase, such as a herd warmup, waits until every
        # node has read its closing counters, so they hold this phase alone.
        comm.barrier()
        if ctx.next_calls:
            with step.capture(), stages.timed("deferred"):
                _call_all(ctx.next_calls, step.raised, step.keep)
        if own is not None:
            with step.capture():
                _raws_crossing(ctx)
        agreed = _agree(ctx, custody, layout.rank.rank, step.error)
    except RankLost:
        _drain_alone(ctx, step, stages)
        if own is not None:
            with step.capture():
                _raws_crossing(ctx)
        on_lost(_dumped(client, node, mount))
        raise
    return agreed, True, cached, phases, client, node, mount


def _drain_alone(ctx: RunContext, step: _Outcome, stages: _Stages) -> None:
    """Run the work that the phase of `step` deferred and that has not run, on a
    rank whose step a lost rank ended. Close each fd and call each function that
    the phase passed to `ctx.defer_close` and `ctx.defer_call`, by
    `drain_deferred`, then call each function that it passed to `ctx.defer_next`,
    timed as the stage `deferred` when there is any. Each runs under the capture
    of `step.unkept()`, so a finding that the work records, or a
    `verify_mismatch` that it raises, stays in `ctx.store`. The rank meets no
    other rank here, since once a loss broke the comm every collective raises
    `RankLost` at once (`TcpHubComm`), which ends the call that made it and no
    other. A failure of the work other than a finding reaches no record, since
    the loss ends the run, so no custody keeps it."""
    if not (ctx.deferred_fds or ctx.deferred_calls or ctx.next_calls):
        return
    alone = step.unkept()
    with stages.timed("deferred"):
        with suppress(RankLost), alone.capture():
            drain_deferred(ctx, alone.raised, alone.keep)
        with suppress(RankLost), alone.capture():
            _call_all(ctx.next_calls, keep=alone.keep)


def _raws_crossing(ctx: RunContext) -> None:
    """Raise as `_crossing` does for the first raw doc that `ctx.raw_docs` holds
    and that JSON cannot encode, after dropping each such doc, so a gather sends
    None in its place. Every step that runs scenario code, setup, each phase,
    verify, rank 0's judge, the work after verify, and teardown, ends with it
    under its capture, outside every phase window, so the step that kept a raw
    doc fails for it."""
    failed: PrismError | None = None
    for name, doc in list(ctx.raw_docs.items()):
        what = "verify" if name == "verify" else f"phase {name}"
        try:
            _crossing(doc, f"a raw doc of {what}")
        except PrismError as err:
            del ctx.raw_docs[name]
            failed = failed or err
    if failed is not None:
        raise failed


def _await_release(layout: _JobLayout, ctx: RunContext, start: Calibration) -> None:
    """Return at one instant of run rank 0's clock on every rank, the last collective
    before `t0`. The instants and the calibration offsets are indexed by the rank in the
    whole run, `layout.rank.rank`, not by `ctx.rank`, the rank in its group, which
    differs in a run with a target list or a neighbor. Rank 0 picks the instant
    `_RELEASE_LEAD_NS` plus twice the start calibration's `barrier_spread_ns` ahead of
    its clock, and sends each rank its own instant on that rank's own clock, through the
    offset the calibration measured. A rank that gets its instant after the instant has
    passed returns at once, and the phase's `start_spread_ns` and `skew_bound_ns` show
    how late it started."""
    comm, clock, r = ctx.comm, ctx.clock, layout.rank.rank
    instants = None
    if r == 0:
        at = clock.now_ns() + _RELEASE_LEAD_NS + 2 * start.barrier_spread_ns
        instants = [at + offset for offset in start.offsets_ns]
    mine = comm.scatter(instants)
    ctx.sleep(max(0, mine - clock.now_ns()))


def _prepare_node_cache(
    layout: _JobLayout,
    ctx: RunContext,
    custody: _Custody,
    prepare_cache: PrepareCache,
    own: PhaseSpec | None,
    step: _Outcome,
) -> CacheInfo | None:
    """Return this rank's cache preparation for `own`, or None on a rank that does
    not measure its node; a collective on every rank. Before cache planning, each
    rank that runs `own` syncs the files it named with `ctx.write_back`, under any
    policy. Every named write-back ends before any node's drop hook starts. After
    the drop comes each rank's preparation of its share of its role's files, the
    measuring rank's share also holding the regular files under its node's trees
    without repeats, then, when no rank failed, the measuring rank's residency
    measurement over the files that preparation found, a barrier apart, so no
    rank's step undoes another's after it measured.
    Only that measurement is held to the policy's limit, and the record keeps it
    (docs/timing-protocol.md). A storage error that keeps a rank from listing a
    tree, reading a size, or measuring leaves an `as-is` residency unknown, with
    the error in `residency_unknown`, and fails a `cold` or `warm` phase with
    `IoError` (kind `io_error`). Before preparing a `cold` share, each rank also
    writes back the filesystems of its share. For both write-backs the rank calls
    `sync_filesystems` through `ctx.cursor` and keeps each `syncfs` fault in
    `ctx.writeback` with the stage `prepare`."""
    comm = ctx.comm
    if own is not None and (paths := ctx.phase_writeback.get(own.name)):
        with step.capture():
            sync_filesystems(
                paths, ctx.cursor, partial(ctx.record_writeback, "prepare")
            )
    if layout.rank.local_world_size == 1:
        # With several ranks per node, _cache_plan's gather already waits.
        comm.barrier()
    plan = _cache_plan(
        comm,
        layout.rank,
        layout.slot.role,
        None if own is None else own.cache,
        None if own is None else ctx.phase_files.get(own.name, []),
        None if own is None else ctx.phase_trees.get(own.name, [str(ctx.workdir)]),
    )
    hook = layout.drop_hook
    if plan.drops and hook is not None:
        with step.capture():
            run_drop_hook(hook)
    comm.barrier()
    node: list[str] = []
    prepared = None
    sizes: Sequence[int | None] = []
    unread: str | None = None
    absent: dict[str, str] = {}
    if own is not None and step.error is None:
        with step.capture():
            files = plan.files
            if plan.node is not None:
                assert plan.trees is not None
                walked, unread, absent = _regular_files(*plan.trees)
                named = set(plan.node)
                walked = [path for path in walked if path not in named]
                files, node = walked + files, walked + plan.node
            share = files
            if absent:
                files = [p for p in files if p not in absent]
            if own.cache is CachePolicy.AS_IS:
                sizes, missed, missing_stats = _stat_sizes(files)
                unread = unread or missed
                for path, text in missing_stats.items():
                    absent.setdefault(path, text)
            elif unread is not None:
                raise IoError(f"{own.cache.value} preparation: {unread}")
            else:
                if own.cache is CachePolicy.COLD:
                    keep = partial(ctx.record_writeback, "prepare")
                    missing_sync = sync_filesystems(files, ctx.cursor, keep)
                    if missing_sync:
                        for path, missing_fault in missing_sync.items():
                            absent.setdefault(path, missing_fault.text)
                        files = [
                            p
                            for p in files
                            if p not in missing_sync
                            and os.path.dirname(p) not in missing_sync
                        ]
                result = prepare_cache(own.cache, files, None)
                prepared, sizes = result.cache, result.sizes
                for missing_fault in result.missing:
                    absent.setdefault(missing_fault.path, missing_fault.text)
                # The node's drop hook ran before every cold preparation on it.
                if own.cache is CachePolicy.COLD and hook is not None:
                    prepared = prepared.model_copy(update={"drop_method": "hook"})
            if files is not share:
                by_path = dict(zip(files, sizes))
                sizes = [by_path.get(p) for p in share]
    # A rank whose share failed left part of the node unprepared, so the measuring
    # rank skips its measurement, and the record keeps that rank's own failure.
    if _agree(ctx, custody, layout.rank.rank, step.error) is not None:
        return None
    joined = _node_sizes(comm, layout.rank, plan, sizes, unread, absent)
    cached = None
    if joined is not None:
        node_sizes, unread, absent = joined
        files, known = [], []
        for path, size in zip(node, node_sizes):
            if size is not None and path not in absent:
                files.append(path)
                known.append(size)
        with step.capture():
            measured = CacheInfo(
                policy=CachePolicy.AS_IS.value,
                drop_method="none",
                residency_before_pct=None,
                residency_unknown=unread,
            )
            fault = None
            if unread is None:
                got = prepare_cache(CachePolicy.AS_IS, files, known)
                measured, fault = got.cache, got.fault
            cached = (
                measured
                if prepared is None
                else revalidate(prepared, fault or measured, files, known)
            )
            cached = cached.model_copy(
                update={
                    "missing": len(absent),
                    "missing_first": next(iter(absent.values()), None),
                }
            )
    return cached


def _timed_phase(
    layout: _JobLayout,
    ctx: RunContext,
    mine: list[PhaseSpec],
    contended: bool,
    step: _Outcome,
    before: tuple[str | None, dict[str, int | None], bytes | None],
    stages: _Stages,
) -> list[RankPhase]:
    """Run the lead phase of `mine` in the phase window, with a `Recorder` for each
    of its co-phases in `ctx.co_recorders`, and return one `RankPhase` per phase,
    each ending at the one `t1`. Then store the `/proc/self/io` text of `before`
    and a read of `/proc/self/io` first after the window in `ctx.proc_io`, the
    `/proc/stat` text of `before` and a read of `/proc/stat` after that in
    `ctx.proc_stat`, and the counter values of `before` and those `_read_counters`
    gives after the window in `ctx.counter_reads`, each under the lead's name,
    then run the deferred work, timed as the stage `deferred` in `stages` when the
    phase deferred any, keeping the first failure of either in `step`, or the
    deferred work's when the phase raised a step's agreed failure, which no
    failure joins (`_Outcome.capture`). The lead is `indexed` when its name is in
    `ctx.indexed`, which then drops it."""
    clock = ctx.clock
    own, *co = mine
    if contended and layout.victim:
        ctx.sleep(layout.lead_ns)
    t0 = clock.now_ns()
    rec = Recorder(clock, rank=layout.rank.rank, name=own.name, kind=own.kind, t0_ns=t0)
    ctx.co_recorders.update((s.name, rec.co(s.name)) for s in co)
    with step.capture():
        layout.mine.run_phase(own, ctx, layout.my_params, rec)
    t1 = clock.now_ns()
    phases = [r.finish(t1) for r in (rec, *ctx.co_recorders.values())]
    ctx.co_recorders.clear()
    cpu_before, counters_before, io_before = before
    ctx.proc_io[own.name] = (io_before, read_proc_io())
    ctx.proc_stat[own.name] = (cpu_before, _proc_stat())
    after = _read_counters(ctx)
    ctx.counter_reads[own.name] = {k: (counters_before[k], after[k]) for k in after}
    if ctx.deferred_fds or ctx.deferred_calls:
        with step.capture(), stages.timed("deferred"):
            drain_deferred(ctx, step.raised, step.keep)
    phases[0] = replace(phases[0], indexed=own.name in ctx.indexed)
    ctx.indexed.discard(own.name)
    root = str(ctx.target)
    return [
        phase
        if phase.slow_ops is None
        else replace(
            phase,
            slow_ops=tuple(
                op._replace(path=_below(op.path, root)) for op in phase.slow_ops
            ),
        )
        for phase in phases
    ]


def _proc_stat() -> str | None:
    """Return the text of `/proc/stat`, or None where it cannot be read, as off
    Linux."""
    try:
        return host_value("/proc/stat")
    except OSError:
        return None


def _read_counters(ctx: RunContext) -> dict[str, int | None]:
    """Return the value of each read that the scenario passed to
    `ctx.read_around`, by its name."""
    return {name: read() for name, read in ctx.counters.items()}


def _below(path: str | None, root: str) -> str | None:
    """Return `path` relative to `root` when it lies below it, else unchanged."""
    if path is not None and path.startswith(f"{root}/"):
        return path[len(root) + 1 :]
    return path


def _mismatch(err: Exception) -> bool:
    """Return whether `err` is a `verify_mismatch`."""
    return isinstance(err, PrismError) and err.kind is ErrorKind.VERIFY_MISMATCH


def drain_deferred(
    ctx: RunContext,
    failed: Exception | None = None,
    keep: Callable[[BaseException], None] | None = None,
) -> None:
    """Close every fd and then run every call the phase deferred, even after one
    fails, and raise the first failure by `_call_all`, with an `io_error` behind
    `failed`, the phase's own error, joined to it, handing `keep` each error a
    call raises. A failed close is `IoError` (kind `io_error`) as `close of
    <path> raised <errno>`, by `posix.close_deferred`."""
    work: list[Callable[[], None]] = [
        partial(close_deferred, fd) for fd in ctx.deferred_fds
    ]
    work += ctx.deferred_calls
    ctx.deferred_fds.clear()
    ctx.deferred_calls.clear()
    _call_all(work, failed, keep)


def _call_all(
    work: list[Callable[[], None]],
    failed: Exception | None = None,
    keep: Callable[[BaseException], None] | None = None,
) -> None:
    """Call each of `work`, even after one fails, empty it, and raise the first
    failure, handing `keep`, when given, each error a call raises before it joins
    any to another. An `io_error` of a call that fails behind `failed`, the phase's own
    error, or behind an earlier failure here, joins it by
    `faults.storage_failed`, so the run reports both and the storage error decides
    its kind, unless that failure is a `verify_mismatch`, which stays one. A
    `verify_mismatch` of a call behind an earlier failure here leads it, with that
    failure in its notes by `errors.strongest`, and one behind `failed` alone is
    raised as it is, since the step keeps `failed` and the runner's judgment of
    the mismatch that `_Outcome.capture` witnesses puts the mismatch first, so a
    failed deferred close never hides wrong data that a deferred check found. Any
    other error of a call behind a failure joins that failure's notes by
    `errors.strongest`, so a bug in a deferred call never hides behind a storage
    error. A `RankLost` of a call, such as a deferred barrier meets once a rank is
    gone, joins nothing, and is raised only when no call failed otherwise, so
    `_Outcome.capture` keeps the work's own failure as the rank's failure in the
    step, and the step's next collective meets the loss again, since once a loss
    broke the comm every collective raises `RankLost` (`TcpHubComm`). A
    `StepFailed` of a call, the agreed failure of a step that the call took, is
    final: it joins nothing and nothing joins it, and it is raised only when no
    call failed otherwise."""
    calls = list(work)
    work.clear()
    first, grew = failed, False
    lost: RankLost | None = None
    agreed: StepFailed | None = None
    for call in calls:
        try:
            call()
        except RankLost as err:
            if keep is not None:
                keep(err)
            lost = lost or err
        except StepFailed as err:
            if keep is not None:
                keep(err)
            agreed = agreed or err
        except Exception as err:  # noqa: BLE001, the rest must still be released
            if keep is not None:
                keep(err)
            if first is None:
                first, grew = err, True
            elif _mismatch(err) and not _mismatch(first):
                first = err if first is failed else strongest([first, err])
                grew = True
            elif isinstance(err, PrismError) and err.kind is ErrorKind.IO_ERROR:
                joined = storage_failed(first, error_words(err))
                assert isinstance(joined, Exception)
                first, grew = joined, True
            else:
                first, grew = strongest([first, err]), True
    if grew and first is not None:
        raise first
    if lost is not None:
        raise lost
    if agreed is not None:
        raise agreed


def _close(
    layout: _JobLayout,
    ctx: RunContext,
    custody: _Custody,
    ending: _Ending,
    torn_down: ErrorInfo | None,
    torn_before: bool,
    owns: bool,
) -> tuple[_Ending, TeardownState]:
    """Meet after teardown and remove the workdir of a passing run if this rank
    `owns` it, where `ending` is what this rank knew of how the run ended beside
    its custody, `torn_down` its failure in its last teardown stage, and
    `torn_before` says that a rank's teardown between passes raised. Return
    `ending` with what the meetings added, and the teardown state, `failed` when
    a rank was lost, a rank's teardown raised, here or between passes, or the
    removal failed, else `done`. The meeting after teardown settles what rank 0
    holds, so a finding recorded in the last `release` or `teardown` fails a run
    that passed until then as one recorded in verify does. Once the ranks agreed
    on a failure, before teardown or at this meeting, the run has ended: a
    teardown's raise fails the teardown state and, as a finding of the teardown
    does, follows the agreed failure as a note, and wrong data found there leads
    unless the agreed failure is wrong data too (`_decide`). When a rank was lost
    before the meeting after teardown, at it, or at the meeting after the
    removal, this rank's failure that no agreement carried, `torn_down` or its
    failure to remove the workdir, joins `ending.torn`, which only `Comm.finish`
    carries to rank 0 (`_end_doc`), unless `torn_down` is a failure that an
    agreement told, as a step's agreed failure that the teardown raised. A loss
    met here joins `ending.lost`. A failed run's workdir stays for `run_job` to
    remove once rank 0 has written the record."""
    r = layout.rank.rank
    # This rank's failure that no meeting has carried yet.
    unagreed = None if torn_down in custody.told else torn_down
    if ending.lost:
        # The lost rank never tore down, and no meeting can check the others.
        kept = ending.torn if unagreed is None else (*ending.torn, unagreed)
        return ending._replace(torn=kept), "failed"
    try:
        # Every rank meets after teardown, so a teardown failure reaches rank 0
        # and each workdir's creator removes it once no rank is still in it.
        torn = _agreement(ctx, custody, r, torn_down, settle=True, torn=True)
        unagreed = None
        failed = torn_before or torn.raised
        state: TeardownState = "failed" if failed else "done"
        if custody.told:
            return ending, state
        removal = _Outcome(r, custody)
        if owns:
            with removal.capture():
                try:
                    retry_removal(ctx, remove_tree, ctx.workdir)
                except OSError as err:
                    raise IoError(f"cannot remove {ctx.workdir}: {err}") from err
        unagreed = removal.error
        removed = _agree(ctx, custody, r, unagreed)
    except RankLost as err:
        kept = ending.torn if unagreed is None else (*ending.torn, unagreed)
        return ending._replace(torn=kept, lost=(error_info(err, r),)), "failed"
    return ending, "done" if removed is None else "failed"


def _node_names(peers: list[Any]) -> list[str]:
    """Return the scheduler's name of each node of `peers`, in node order, or an
    empty list when some rank's environment gave none."""
    names = {node: name for _, node, _, _, name, _ in peers}
    if None in names.values():
        return []
    return [name for _, name in sorted(names.items())]


def _reduce(
    layout: _JobLayout, run: _Run, peers: list[Any]
) -> list[tuple[PhaseResult, PhaseRecord, list[RankPhase]]]:
    """Return each gathered phase reduced per role, with the ranks that ran it."""
    places = [(node, t) for _, node, t, *_ in peers]
    roles = [role for _, _, _, role, *_ in peers]
    reduced: list[tuple[PhaseResult, PhaseRecord, list[RankPhase]]] = []
    for g in run.gathered:
        for role in (None,) if layout.nb_phase is None else get_args(Role):
            ranks = [r for r in g.ranks if role is None or roles[r.rank] == role]
            if not ranks:
                continue
            result, record = _phase_record(layout, run, g, role, ranks, places)
            if record.window is not None:
                # The stonewall cuts the lead's loop, which runs the co-phase's
                # ops, so the co-phase takes the count of the phase before it,
                # its lead or a co-phase that took the lead's.
                exhausted = reduced[-1][1].exhausted_ranks
                record = record.model_copy(update={"exhausted_ranks": exhausted})
            reduced.append((result, record, ranks))
    return reduced


def _phase_record(
    layout: _JobLayout,
    run: _Run,
    g: _Gathered,
    role: Role | None,
    ranks: list[RankPhase],
    places: Sequence[tuple[int, int | None]],
) -> tuple[PhaseResult, PhaseRecord]:
    """Return phase `g` reduced over `ranks`, the ranks of `role` that ran it."""
    # The counters and the cache cover the whole step, so they sit on the victim
    # phase and on the lead of a window.
    neighbor = role == "neighbor"
    spec = layout.role_phase(role, g.spec)
    lead = spec.window is None
    start_spread_ns, skew_bound_ns = _skew(ranks, run.start, run.end)
    t0s_ns = [on_rank0(r.t0_ns, r.rank, run.start, run.end) for r in ranks]
    result, exhausted = _stonewall(
        reduce_phase(ranks, skew_bound_ns, t0s_ns), ranks, spec.stonewall_ns
    )
    if run.end is None and len(ranks) > 1:
        # Without an end calibration the skew bound assumes the clocks did not
        # drift, which no reading checked (docs/timing-protocol.md).
        result = replace(result, timing_quality="degraded")
    # The earliest instant any rank can have started its measured work, so every
    # rank's work lies within wall_ns + skew_bound_ns of it.
    started_ns = (
        run.anchor_wall_ns
        - run.anchor_ns
        + min(lo + (r.start_lag_min_ns or 0) for r, (lo, _) in zip(ranks, t0s_ns))
    )
    per_rank = [
        PerRankRecord(
            rank=r.rank,
            duration_ns=r.t1_ns - r.t0_ns,
            bytes=r.bytes,
            ops=r.ops,
            start_lag_ns=r.start_lag_ns,
            exit_lag_ns=r.exit_lag_ns,
            node=places[r.rank][0],
            target=places[r.rank][1],
        )
        for r in ranks
    ]
    client = g.counters if lead and not neighbor else None
    scans = None
    if tallies := [t for r in ranks if (t := g.scans[r.rank]) is not None]:
        scans = _scan_record(tallies, result.wall_ns, client)
        if client is not None:
            client = _per_call(client, g, ranks, places)
    revisit = None
    if revisits := [v for r in ranks if (v := g.revisits[r.rank]) is not None]:
        revisit = _revisit_record(revisits)
    child = None
    if kept := [(r.rank, c) for r in ranks if (c := g.children[r.rank]) is not None]:
        child = _child_record(kept)
    offload = None
    if client is not None and g.spec.name in run.ctx.offload_phases:
        offload = copy_offload(client, per_rank)
    # A contended pass's counters also hold the neighbor's RPCs, and a lead's
    # those of its co-phases' ops, which its `ops` leave out.
    shared = g.pass_ == "contended" or any(
        h.spec.window == spec.name for h in run.gathered
    )
    wire_per_op = None if shared else _wire_per_op(client, result.ops)
    return result, PhaseRecord.from_result(
        result,
        per_rank,
        started_at=_utc(started_ns),
        start_spread_ns=start_spread_ns,
        cache=_node_residency([g.prepared[r.rank] for r in ranks]) if lead else None,
        stonewall_ns=spec.stonewall_ns,
        exhausted_ranks=exhausted,
        client=client,
        node_counters=g.node_counters if lead and not neighbor else None,
        mount_state=g.mount_state if lead and not neighbor else None,
        wire_per_op=wire_per_op,
        sweep_nodes=g.nodes,
        window=spec.window,
        role=role,
        pass_=g.pass_,
        slow_ops=_slow_ops(run, ranks),
        errno_counts=_errno_counts(ranks),
        scans=scans,
        revisit=revisit,
        child=child,
        copy_offload=offload,
    )


def _wire_per_op(client: list[ClientCounters] | None, ops: int) -> float | None:
    """Return the `rpc_ops` of `client`, summed over its entries, per op of a
    phase of `ops` ops, None at 0 ops and unless every entry counts RPCs
    (`rpcs_counted`), since a node without a count also did ops. The entries
    leave out `STATE_OPS`, which the client sends on its own."""
    if not ops or not rpcs_counted(client):
        return None
    return sum(c.rpc_ops or 0 for c in client or []) / ops


def _child_record(kept: list[tuple[int, ChildRecord]]) -> ChildRecord:
    """Return the sum of the child records of the ranks that kept one, by rank.
    `io` is the sum of theirs when every rank's is known, and otherwise None, with
    `io_unknown` the reason of the lowest rank whose is not, prefixed `rank <r>: `."""
    records = [c for _, c in kept]
    known = [c.io for c in records if c.io is not None]
    unknown = next((f"rank {r}: {c.io_unknown}" for r, c in kept if c.io is None), None)
    io = None
    if unknown is None:
        io = ChildIo(
            **{k: sum(getattr(i, k) for i in known) for k in ChildIo.model_fields}
        )
    return sum_children(records, io, unknown)


def sum_children(
    records: Sequence[ChildRecord], io: ChildIo | None, io_unknown: str | None
) -> ChildRecord:
    """Return the children of `records` counted together, with `io` their IO, or
    None and the reason in `io_unknown`. `groups_live` is None when one record's
    is None."""
    exits: Counter[str] = Counter()
    groups_live: int | None = 0
    for c in records:
        exits.update(c.exit_codes)
        if c.groups_live is None:
            groups_live = None
        elif groups_live is not None:
            groups_live += c.groups_live
    return ChildRecord(
        children=sum(c.children for c in records),
        exit_codes=dict(exits),
        user_us=sum(c.user_us for c in records),
        system_us=sum(c.system_us for c in records),
        voluntary_switches=sum(c.voluntary_switches for c in records),
        involuntary_switches=sum(c.involuntary_switches for c in records),
        io=io,
        io_unknown=io_unknown,
        groups_live=groups_live,
    )


def _node_residency(measured: list[CacheInfo | None]) -> CacheInfo | None:
    """Return the first kept preparation from `measured`, the preparations of the
    ranks that ran the phase, of which each node's measuring rank holds one.
    Keep those whose `sample_files` is other than 0, or all preparations when
    every node measured no file. Add the lowest and highest residency over the
    kept preparations when all are known, and the missing count and first fault
    across all preparations. Return None when `measured` holds none."""
    preparations = [c for c in measured if c is not None]
    if not preparations:
        return None
    kept = [c for c in preparations if c.sample_files != 0] or preparations
    first = kept[0].model_copy(
        update={
            "missing": sum(c.missing or 0 for c in preparations),
            "missing_first": next(
                (c.missing_first for c in preparations if c.missing_first is not None),
                None,
            ),
        }
    )
    pcts = [c.residency_before_pct for c in kept]
    if None in pcts:
        return first
    known = [p for p in pcts if p is not None]
    return first.model_copy(
        update={"residency_min_pct": min(known), "residency_max_pct": max(known)}
    )


def _scan_record(
    tallies: list[ScanTally], wall_ns: int, client: list[ClientCounters] | None
) -> ScanRecord:
    """Return the `ScanRecord` of one phase from the tallies of the ranks that ran it,
    each percentile the nearest rank over every rank's scans pooled. `md_ops_per_s`
    sums, over the `metadata` entries of `client`, each entry's `rpc_ops` over
    its own `interval_ns`, the time between the two readings that counted them,
    None when no entry counts them with an interval or an entry counts no RPCs
    (`rpcs_counted`), since the sum would leave out that node's calls."""
    response = sorted(v for t in tallies for v in t.response_ns)
    per_entry = sorted(v for t in tallies for v in t.per_entry_ns)
    md = [
        c.rpc_ops * 10**9 / c.interval_ns
        for c in client or []
        if c.op_class == "metadata" and c.rpc_ops is not None and c.interval_ns
    ]
    if not rpcs_counted(client):
        md = []
    return ScanRecord(
        scan_rate=tallies[0].scan_rate,
        due=sum(t.due for t in tallies),
        done=len(response),
        entries=sum(t.entries for t in tallies),
        scans_per_s=len(response) * 10**9 / wall_ns,
        response=_scan_latency(response),
        per_entry=_scan_latency(per_entry),
        md_ops_per_s=sum(md) if md else None,
    )


def _revisit_record(tallies: list[RevisitTally]) -> RevisitRecord:
    """Return the `RevisitRecord` of one phase from the tallies of the ranks that ran
    it, each percentile the nearest rank over every rank's stats pooled, and
    `bridge_ns` the largest of the ranks' bridges."""
    response = sorted(v for t in tallies for v in t.response_ns)
    return RevisitRecord(
        interval_s=tallies[0].interval_s,
        rounds=tallies[0].rounds,
        due=sum(t.due for t in tallies),
        done=len(response),
        late=sum(t.late for t in tallies),
        response=_scan_latency(response),
        bridge_ns=max(
            (t.bridge_ns for t in tallies if t.bridge_ns is not None), default=None
        ),
    )


def _scan_latency(ordered: list[int]) -> ScanLatency:
    p50, p90, p99 = (nearest_rank(ordered, Fraction(p, 100)) for p in (50, 90, 99))
    return ScanLatency(p50_ns=p50, p90_ns=p90, p99_ns=p99)


def _per_call(
    client: list[ClientCounters],
    g: _Gathered,
    ranks: list[RankPhase],
    places: Sequence[tuple[int, int | None]],
) -> list[ClientCounters]:
    """Return `client` with each entry's `per_call` over the entries that the ranks
    of its node and target listed."""
    listed: Counter[tuple[int, int | None]] = Counter()
    for r in ranks:
        if (t := g.scans[r.rank]) is not None:
            listed[places[r.rank]] += t.entries
    return [with_per_call(c, listed[c.node, c.target]) for c in client]


def _slow_ops(run: _Run, ranks: list[RankPhase]) -> list[SlowOpRecord] | None:
    """Return the `SLOW_OPS_PER_PHASE` slowest ops of `ranks`, slowest first, then
    by rank and `op_index`, each start on the wall clock of the phase's `started_at`,
    or None when an external tool timed a rank's phase."""
    ops: list[tuple[RankPhase, SlowOp]] = []
    for r in ranks:
        if r.slow_ops is None:
            return None
        ops += [(r, op) for op in r.slow_ops]
    slowest = heapq.nsmallest(
        SLOW_OPS_PER_PHASE,
        ops,
        key=lambda rop: (-rop[1].latency_ns, rop[0].rank, rop[1].op_index),
    )
    to_wall = run.anchor_wall_ns - run.anchor_ns
    return [
        SlowOpRecord(
            rank=r.rank,
            op_index=op.op_index,
            latency_ns=op.latency_ns,
            started_at=_utc(
                to_wall
                + on_rank0(r.t0_ns + op.offset_ns, r.rank, run.start, run.end)[0]
            ),
            path=op.path,
            errno=op.errno,
        )
        for r, op in slowest
    ]


def _errno_counts(ranks: list[RankPhase]) -> dict[str, int] | None:
    """Return the sum of `ranks`' errno counts by errno name, or None when an
    external tool timed a rank's phase."""
    total: Counter[str] = Counter()
    for r in ranks:
        if r.errno_counts is None:
            return None
        total.update(r.errno_counts)
    return dict(sorted(total.items()))


def _skew(
    ranks: list[RankPhase], start: Calibration, end: Calibration | None
) -> tuple[int, int]:
    """Return `phase_skew` over the ranks that ran the phase."""

    def picked(c: Calibration) -> Calibration:
        return replace(
            c,
            offsets_ns=tuple(c.offsets_ns[r.rank] for r in ranks),
            rtt_min_ns=tuple(c.rtt_min_ns[r.rank] for r in ranks),
        )

    lags = [
        (hi if r.start_lag_min_ns is None else r.start_lag_min_ns, hi)
        for r in ranks
        if (hi := r.start_lag_ns) is not None
    ]
    return phase_skew(
        [r.t0_ns for r in ranks],
        picked(start),
        None if end is None else picked(end),
        lags if len(lags) == len(ranks) else None,
    )


def _stonewall(
    result: PhaseResult, ranks: list[RankPhase], stonewall_ns: int | None
) -> tuple[PhaseResult, int | None]:
    """Return `result` with its stonewall `straggler_ratio` and `exhausted_ranks`."""
    if stonewall_ns is None:
        return result, None
    # Only a rank that had work can run out, and it ran out when its ops ended
    # before the stonewall (docs/metrics.md, `exhausted_ranks`).
    exhausted = sum(
        (r.ops > 0 or r.indexed)
        and (r.t1_ns if r.ops_end_ns is None else r.ops_end_ns) - r.t0_ns < stonewall_ns
        for r in ranks
    )
    if result.wall_ns < stonewall_ns or exhausted == len(ranks):
        # Every rank did all its work, as in a fixed-work phase, so op counts say
        # nothing about speed and the duration ratio of `reduce_phase` stands. This
        # is the test of `fixed_work` in plan/evaluate.py.
        return result, exhausted
    # A rank worked to the stonewall, so a slow rank shows as fewer ops
    # (docs/timing-protocol.md, stonewall).
    straggler = max(stonewall_loads([r.ops for r in ranks]))
    return replace(result, straggler_ratio=straggler), exhausted


def _phases(
    layout: _JobLayout,
    run: _Run,
    reduced: list[tuple[PhaseResult, PhaseRecord, list[RankPhase]]],
) -> list[PhaseRecord]:
    """Return the record's phases, with `neighbor_effect` once every pass ran."""
    phases = [rec for _, rec, _ in reduced]
    measured = {
        (rec.role, rec.pass_): (i, res, rs)
        for i, (res, rec, rs) in enumerate(reduced)
        if rec.kind is SpanKind.MEASURED
    }
    if layout.neighbor is None or len(measured) != 4:
        return phases
    k, contended, victims = measured["victim", "contended"]
    _, nb_res, neighbors = measured["neighbor", "contended"]

    def at(r: RankPhase, t_ns: int) -> tuple[int, int]:
        return on_rank0(t_ns, r.rank, run.start, run.end)

    # Every neighbor window must hold every victim window on rank 0's clock,
    # whatever each reading's clock error (docs/timing-protocol.md).
    latest_nb_start = max(at(n, n.t0_ns)[1] for n in neighbors)
    earliest_nb_end = min(at(n, n.t1_ns)[0] for n in neighbors)
    covered = (
        run.end is not None
        and latest_nb_start <= min(at(v, v.t0_ns)[0] for v in victims)
        and earliest_nb_end >= max(at(v, v.t1_ns)[1] for v in victims)
    )
    effect = neighbor_effect(
        measured["victim", "quiet_pre"][1],
        contended,
        measured["victim", "quiet_post"][1],
        nb_res,
        layout.qos_cap_bps,
        covered,
    )
    update: dict[str, Any] = {"neighbor_effect": effect}
    if not covered:
        update["timing_quality"] = "degraded"
    phases[k] = phases[k].model_copy(update=update)
    return phases


def _saved(layout: _JobLayout, gathered: list[Any] | None) -> list[Any] | None:
    """Return, on rank 0, the target descriptions that the describing ranks
    `gathered` before the run id, with rank 0's own of each target no rank
    describes, as when the job has fewer nodes than its target list has paths."""
    if gathered is None:
        return None
    have = {i for i, _ in filter(None, gathered)}
    mountinfo = host_listing(MOUNTINFO)
    return gathered + [
        [
            i,
            known_target(
                p, t, mount_entry(mountinfo, os.path.realpath(p))
            ).model_dump(),
        ]
        for i, (p, t) in enumerate(zip(layout.paths, layout.templates))
        if i not in have
    ]


def _targets(run: _Run) -> list[TargetInfo]:
    """Return every distinct target's description, in `RunRecord.targets` order:
    the one its describing rank gave after the run id, else the one saved before
    it, whose `direct_io_supported` is None, as when that describe failed or a rank
    was lost before the describing ranks reported. No target is probed again, since
    the probe may be what failed the run."""
    found = dict(filter(None, (run.saved or []) + (run.infos or [])))
    return [TargetInfo.model_validate(found[i]) for i in sorted(found)]


def _measurement(
    layout: _JobLayout, run: _Run, peers: list[Any]
) -> tuple[list[PhaseRecord], RanksFile]:
    """Return the record's phases and its per-rank side file, reduced from the
    phases rank 0 gathered in `run`."""
    reduced = _reduce(layout, run, peers)
    phases = _phases(layout, run, reduced)
    return phases, _ranks_file(run.run_id, phases, [rs for *_, rs in reduced])


def _record(
    layout: _JobLayout,
    run: _Run,
    peers: list[Any],
    job: JobSpec | None,
    phases: list[PhaseRecord],
    tool: ToolInfo,
) -> RunRecord:
    """Return rank 0's record of `run` with the `phases` that `_measurement`
    reduced, each measured one with the hazards that rank 0's scenario recorded
    for it, and the checks that `verdict.fold` folds from what rank 0 holds of
    each pass, its own latest findings and tallies included."""
    ctx, custody = run.ctx, run.custody
    merge(custody.held, layout.rank.rank, ctx.store.doc())
    tallied = ctx.store.tallied()
    semantics = [
        check
        for pass_ in layout.passes
        for check in fold(tallied, custody.held, ctx.promises, pass_)
    ]
    targets = _targets(run)
    status: Literal["ok", "failed", "skipped"] = "ok"
    if run.failure is not None:
        status = "skipped" if run.failure.kind.exit_code == 3 else "failed"
    idles = run.idles or []
    idle_use = [
        ClientIdleUse(node=node, target=target, op_counts=ops)
        for (_, node, target, *_), ops in zip(peers, idles)
        if isinstance(ops, dict) and ops
    ]
    failed = next(
        (
            FailedPhase(
                name=g.spec.name,
                client=g.counters,
                node_counters=g.node_counters,
                mount_state=g.mount_state,
            )
            for g in run.gathered
            if g.failed
        ),
        None,
    )
    return RunRecord(
        schema_version="prism.record/v2",
        run_id=run.run_id,
        job_id=None if job is None else job.job_id,
        scenario=layout.scenario.name,
        scenario_version=layout.scenario.version,
        workload=workload_for(layout.scenario, layout.params, layout.phases),
        params=layout.params.model_dump(mode="json"),
        status=status,
        error=run.failure,
        started_at=_utc(run.anchor_wall_ns),
        finished_at=datetime.now(timezone.utc),
        tool=tool,
        ranks=RanksInfo(
            world_size=layout.rank.world_size,
            num_nodes=layout.rank.num_nodes,
            ranks_per_node=layout.rank.local_world_size,
            launcher=layout.rank.launcher,
            nodes=sorted({host for host, *_ in peers}),
            node_hosts=[h for _, h in sorted({n: h for h, n, *_ in peers}.items())],
            node_names=_node_names(peers),
        ),
        target=targets[0],
        targets=targets if len(targets) > 1 else None,
        target_list=layout.victim_targets,
        neighbor=layout.neighbor,
        neighbor_version=None
        if layout.neighbor is None
        else load_scenario(layout.neighbor.scenario).version,
        timing=TimingInfo(
            clock="perf_counter_ns",
            barrier_spread_ns=run.start.barrier_spread_ns,
            rtt_p99_ns=run.start.rtt_p99_ns,
            skew_bound_ns=run.start.skew_bound_ns,
            drift_err_ns=_drift_err_ns(run.start, run.end),
            node_clock_ns=_node_clock_ns(run, peers),
        ),
        durability=run.ctx.data_fields.get("durability"),
        io_mode=run.ctx.data_fields.get("io_mode"),
        data_pattern=run.ctx.data_fields.get("data_pattern"),
        phases=[
            p.model_copy(update={"hazards": run.ctx.hazards[p.name]})
            if p.kind is SpanKind.MEASURED and p.name in run.ctx.hazards
            else p
            for p in phases
        ],
        semantics=semantics,
        declared_promises=[p for p in get_args(Property) if p in layout.declared]
        or None,
        client_idle=False if idle_use else None if "unknown" in idles else True,
        client_idle_use=idle_use,
        node_facts=[NodeFacts.model_validate(f) for f in run.facts or [] if f],
        teardown=run.teardown,
        findings_complete=run.findings_complete,
        setup_ns=run.stages.max_ns("setup"),
        prepare_ns=run.stages.max_ns("prepare"),
        deferred_ns=run.stages.max_ns("deferred"),
        verify_ns=run.stages.max_ns("verify"),
        teardown_ns=run.stages.max_ns("teardown"),
        cpu_policy_lead_ns=layout.policy_lead_ns,
        writeback_errors=_writeback_errors(run, peers),
        failed_phase=failed,
    )


def _ranks_file(
    run_id: str, phases: list[PhaseRecord], ranks: list[list[RankPhase]]
) -> RanksFile:
    """Return the per-rank side file of `phases`, each reduced from its `ranks`."""
    return RanksFile(
        schema_version="prism.ranks/v1",
        run_id=run_id,
        phases=[
            RanksPhaseRecord(
                name=phase.name,
                ranks=[
                    RankDetailRecord(
                        rank=r.rank,
                        histogram=HistogramRecord.model_validate(
                            histogram, from_attributes=True
                        ),
                        intervals=None
                        if series is None
                        else IntervalRecord.model_validate(
                            series, from_attributes=True
                        ),
                    )
                    for r, (histogram, series) in zip(rs, rank_details(rs))
                ],
            )
            for phase, rs in zip(phases, ranks)
        ],
    )


class _DuplicateSideFile(PrismError):
    """Two raw outputs share a side file path."""


def _raw_side_files(
    run_id: str, scenario: str, gathered: list[_Gathered]
) -> Iterator[tuple[str, str, Any]]:
    """Yield the path, producer, and document of each raw output."""
    family = scenario.partition(".")[0]
    for g in gathered:
        for r, doc in enumerate(g.raws):
            if doc is not None:
                yield (
                    f"{run_id}-{family}/{raw_file_name(r, g.spec.name)}",
                    f"rank {r} phase {g.spec.name!r} pass {g.pass_!r}",
                    doc,
                )


def _duplicate_raw_path(
    run_id: str, scenario: str, gathered: list[_Gathered]
) -> _DuplicateSideFile | None:
    """Return an error for the first shared raw side file path, or None."""
    producers: dict[str, str] = {}
    for path, producer, _ in _raw_side_files(run_id, scenario, gathered):
        if path in producers:
            return _DuplicateSideFile(
                ErrorKind.INTERNAL,
                f"duplicate side file {path}: {producers[path]} and {producer}",
            )
        producers[path] = producer
    return None


def _save(
    record: RunRecord, ranks: RanksFile, gathered: list[_Gathered], out_dir: Path
) -> tuple[RunRecord, Path]:
    """Write `ranks` and the raw outputs in `gathered` beside `record`, then
    `record` naming them; return the record written and its path.
    Raises `PrismError` with kind `internal` (exit 70), before it writes any file,
    when two raw outputs of `gathered` share a path."""
    if (
        err := _duplicate_raw_path(record.run_id, record.scenario, gathered)
    ) is not None:
        raise err
    files: list[tuple[str, Literal["ranks", "raw"], bytes]] = []
    if ranks.phases:
        # mtime=0 keeps the bytes, and so the digest, equal in the record written
        # before teardown and the one after.
        data = gzip.compress(ranks.model_dump_json().encode(), mtime=0)
        files.append((f"{record.run_id}.ranks.json.gz", "ranks", data))
    for path, _, doc in _raw_side_files(record.run_id, record.scenario, gathered):
        files.append((path, "raw", json.dumps(doc).encode()))
    side = [write_side_file(out_dir, *f) for f in files]
    record = record.model_copy(update={"side_files": side})
    return record, write_record(record, out_dir)


def _unwritten(out_dir: Path, err: Exception) -> IoError:
    """Return the `IoError` of a record that rank 0 could not write to `out_dir`
    because of `err`, with `err` as its cause, so its message keeps the notes of
    `err`, such as a close that failed (`errors.chain_notes`)."""
    unwritten = IoError(f"cannot write the record to {out_dir}: {err}")
    unwritten.__cause__ = err
    return unwritten


def _write_failed(run: _Run, err: PrismError) -> _Run:
    """Add rank 0's write failure to the ending and return the updated run."""
    ending = run.ending._replace(unwritten=(*run.ending.unwritten, error_info(err, 0)))
    return run._replace(failure=_ended(run.ctx, run.custody, 0, ending), ending=ending)


def _record_lines(record: RunRecord, path: Path | None, as_json: bool) -> list[str]:
    """Render `record` as one JSON document, or its `path`, unless None, and one row
    per phase."""
    if as_json:
        return [record.model_dump_json()]
    lines = [] if path is None else [str(path)]
    for done in record.phases:
        gb, gib = format_rate(done.throughput_bps)
        name = done.name
        if done.sweep_nodes is not None:
            name += f" nodes {','.join(map(str, done.sweep_nodes))}"
        if done.pass_ is not None:
            name += f" {done.role} {done.pass_}"
        lines.append(f"{name}  {done.ops} ops  {done.bytes} bytes  {gb}  {gib}")
    return lines


@contextmanager
def _sigterm_raises() -> Iterator[None]:
    """Raise `Terminated` on SIGTERM inside the block, instead of the default
    action, which ends the process at once (signal(7)) and so skips teardown. Only
    in the main thread with SIGTERM at its default action, since a handler is per
    process."""
    if (
        threading.current_thread() is not threading.main_thread()
        or signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL
    ):
        yield
        return

    def raise_terminated(signum: int, frame: object) -> None:
        raise Terminated

    signal.signal(signal.SIGTERM, raise_terminated)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)


def run_job(
    scenario_name: str,
    target: str | list[str],
    params_input: Mapping[str, Any],
    out_dir: Path,
    *,
    environ: Mapping[str, str] = os.environ,
    clock: Clock = _MONOTONIC,
    sleep: Callable[[int], None] = precise_sleep,
    prepare_cache: PrepareCache = prepare,
    as_json: bool = False,
    job: JobSpec | None = None,
    declared: Collection[Property] = (),
) -> int:
    """Run scenario `scenario_name` with `params_input` against `target` on this rank,
    under docs/timing-protocol.md, and return the exit code. Every rank calls it, with
    the `job` file the arguments came from when there is one. Without one, `declared`
    holds the properties that every rank's `--promise` flags declare for the target,
    which a mount of class `other` promises, as `JobSpec.promises` does with one. Rank 0 writes the record
    to `<out_dir>/<run_id>.json`. After teardown, `Comm.finish`, and workdir removal,
    rank 0 prints the record as JSON when `as_json` is set, else its path if written
    and one row per phase. If stdout fails, rank 0 keeps a nonzero run exit code
    and reports the stdout error on stderr. With a zero run exit code, the
    `StdoutClosed` or `OSError` propagates. Before writing the record, rank 0
    writes the files that `side_files` lists beside it. Tests fake `environ`,
    `clock`, `sleep`, and `prepare_cache`. On a `clock` other than the default, every
    rank is a clock domain of its own.

    Once every rank verified the last pass, rank 0 writes the record with
    `teardown` `pending` so a job killed in teardown or workdir removal still leaves
    its measurement, also when the scenario used up rank 0's descriptors, since
    rank 0 holds one spare descriptor from the join until that write. Without
    `as_json`, rank 0 writes
    `prism: rank 0 wrote the record <path>` to stderr at that point. A failure to
    write the record fails the run with `IoError` (kind `io_error`). Two raw
    outputs that share a side file path fail it with kind `internal` instead,
    and rank 0 then writes the record after teardown without raw side files.
    After a failure that every rank agreed on, rank 0 writes the failed record
    with `teardown` `pending` before teardown in the same way. After teardown every
    rank ends the run with `Comm.finish`: each other rank hands rank 0 its stage
    times, its store of findings, and the failure of its last teardown stage or
    its workdir removal that a lost rank kept from every agreement (`_end_doc`),
    and rank 0 decides the run's failure again from what it then holds and writes
    the record again in place (`_collected`), with `teardown` `done`, or `failed`
    when a rank was lost, its link closed before its doc came, a rank's teardown
    raised, or a passing run's workdir removal failed. That record reuses the
    phases and per-rank side file that rank 0 reduced for the first, so rank 0
    reduces each phase once. A failure to write the failed record before
    teardown, or the record after teardown, comes after what rank 0 knew of the
    run, by `_ended`: a passing or skipped run ends `io_error`, and a run that
    wrong data failed keeps that error with the write failure as a note. The
    record written before teardown stays, and rank 0 prints the record it could
    not write after teardown. Rank 0 then answers every other rank with that
    record's error, and each rank whose answer names one returns its exit code,
    as rank 0 does, and prints the failure it knows itself, or the record's when
    it knows none. A failed run's workdir is removed best effort, unchecked, by
    each rank that created it, after `Comm.finish`, so that removal holds no other
    rank, or when SIGTERM stops the rank in `Comm.finish`. A rank that left the run
    on its own, as `_passes` says, removes it only if it is rank 0, since other
    ranks may still be in verify there.

    Before any rank connects, and writing no record, it raises `UsageError` with kind
    `unknown_scenario`, `validation`, or `usage`, or `ContextConflict` (kind
    `context_conflict`), as for a `PRISM_RDZV_TIMEOUT_S` that is not a finite
    positive number on any world size, all exit 2, and then, off Linux or without
    a readable `/proc/self/mountinfo`, `RequirementMissing` (kind
    `missing_dependency`, exit 3) from `require_mountinfo`. Once every rank joined
    the hub, and before any rank touches its target, every rank of an OpenMPI,
    MPICH, or PMIx job raises `ContextConflict` when the ranks' hosts break the
    placement that `placement_error` checks (`_check_hosts`). Rank 0 then raises
    the failure of its `tool_info` call, such as `IoError` (kind `io_error`) for
    a file of the package it cannot read, or of the open of its spare descriptor,
    such as an `OSError` with EMFILE, which `main` turns into exit 4 with kind
    `io_error`. Every other rank then raises `RankLost`, and no record is
    written. Up to the run id
    broadcast it raises `RankLost` (kind `rank_lost`, exit 4). After that a
    failure on any rank ends the run on every rank, which prints `prism: error:
    <message>` on stderr and returns the kind's exit code, and rank 0 writes a
    record with `error` set to `{kind, message, rank}` and status `skipped` for
    an exit 3 kind, else `failed`. Every other rank waits in
    `Comm.finish` until rank 0 has written the record after teardown, so a
    launcher that ends the job on the first nonzero exit cannot lose it. Each wait
    there lasts at most `finish_timeout_s()`, `PRISM_RDZV_TIMEOUT_S` capped at 20
    s, and a rank but 0 whose wait ends that way prints `prism: error: no
    confirmation within <s> s, PRISM_RDZV_TIMEOUT_S capped at 20 s, that rank 0
    wrote the record <path>` and ends with its own outcome, as it does when rank
    0's link closes before its answer. A
    `PrismError` keeps its kind, a target describe, workdir creation, or deferred close
    that fails and a workdir a passing run cannot remove are `io_error`,
    `NestedSpanError` is `internal` (exit 70), and any other exception is
    `scenario_error` (exit 4). Each target's describing rank reads its mount entry and
    statvfs before the run id, and rank 0 those of a target no rank describes. A target
    whose describe after the run id failed, or never reached rank 0, keeps that
    description in the record, with `direct_io_supported` None, since writing the record
    looks up and probes no target again.

    Each rank prints `prism: rank <r> <stage> start` on stderr as it starts setup,
    each cache preparation (`prepare`), the work each phase deferred past its
    window when it deferred any (`deferred`), verify, and teardown, and
    `prism: rank <r> <stage> end <seconds> s` as the stage ends. Under SIGTERM the
    interrupted stage logs no end and the `release` step that follows logs nothing,
    so a killed rank's last stage line is the start of the stage it was killed in,
    or the end of the one it was killed after. Rank 0 gathers every rank's time per
    stage before the record written before teardown and takes it again from each
    rank's doc in `Comm.finish`, and the record keeps each stage's largest as
    `setup_ns`, `prepare_ns`, `deferred_ns`, `verify_ns`, and `teardown_ns`.

    SIGTERM, when `run_job` runs in the main thread and SIGTERM has its default
    action, ends the run instead of the process. Until every rank agreed how the
    run ended, the rank leaves the run on its own, as a rank that met a lost rank
    does and as `_passes` says, so only rank 0 removes the workdir it created.
    After that, a rank that SIGTERM stops in the teardown stage or in
    `Comm.finish` stops there and removes the workdir it created. Either
    removal is best effort, and the rank then raises `Terminated`, which `main`
    turns into exit 143. It writes no record, so only a record written before
    teardown remains. SIGKILL, such as a scheduler's after its kill grace, still
    ends the process at once.
    """
    layout = _job_layout(scenario_name, target, params_input, environ, job, declared)
    # Read before setup on every world size, as a larger world's join reads it, so
    # a bad value never fails a world of one after its run.
    wait_s = finish_timeout_s()
    require_mountinfo("run")
    early: Path | None = None
    reduced: list[tuple[list[PhaseRecord], RanksFile]] = []
    tool: ToolInfo | None = None
    spare: int | None = None

    def free_spare() -> None:
        nonlocal spare
        if spare is not None:
            fd, spare = spare, None
            os.close(fd)

    def measured(run: _Run) -> None:
        nonlocal early
        if run.peers is None:
            return
        assert tool is not None, "only rank 0 writes the record in measured"
        phases, ranks = _measurement(layout, run, run.peers)
        reduced.append((phases, ranks))
        record = _record(layout, run, run.peers, job, phases, tool)
        free_spare()
        try:
            _, early = _save(record, ranks, run.gathered, out_dir)
        except (OSError, IoError) as err:
            raise _unwritten(out_dir, err) from err
        if not as_json:
            say(f"prism: rank 0 wrote the record {early}")

    with _sigterm_raises():
        comm = connect(layout.rank)
        saved: tuple[RunRecord, Path | None] | None = None
        synced: tuple[Cursor | None, Fault | None] = (None, None)
        try:
            if layout.rank.launcher in HOST_CHECKED:
                _check_hosts(comm, layout.rank)
            if layout.rank.rank == 0:
                tool = tool_info()
                spare = os.open(os.devnull, os.O_RDONLY | os.O_CLOEXEC)
            # Before the start calibration, so the job has written nothing and
            # the writeback that this syncfs waits for falls in no idle window.
            synced = baseline_sync(layout.target_path)
            run = _run(layout, comm, clock, sleep, prepare_cache, measured, synced)

            def write(
                docs: dict[int, Any], gone: set[int], late: dict[int, list[Any]]
            ) -> Any:
                nonlocal run, saved
                run = _collected(layout, run, docs, gone, late)
                peers = run.peers
                assert peers is not None, "only rank 0's Comm.finish calls write"
                assert tool is not None, "only rank 0 builds the tool block"
                phases, ranks = (
                    reduced[0] if reduced else _measurement(layout, run, peers)
                )
                gathered = run.gathered
                if (
                    duplicate := _duplicate_raw_path(
                        run.run_id, layout.scenario.name, gathered
                    )
                ) is not None:
                    run = _write_failed(run, duplicate)
                    gathered = []
                record = _record(layout, run, peers, job, phases, tool)
                try:
                    record, path = _save(record, ranks, gathered, out_dir)
                    saved = record, path
                except (OSError, IoError) as err:
                    run = _write_failed(run, _unwritten(out_dir, err))
                    saved = _record(layout, run, peers, job, phases, tool), early
                return (
                    None if run.failure is None else run.failure.model_dump(mode="json")
                )

            # A launcher may end every rank once one exits nonzero, as srun does
            # under --kill-on-bad-exit (srun(1)), so no rank exits before rank 0
            # has written the record again or the wait has passed. Rank 0 answers
            # with the record's error, whose exit code every rank then returns.
            ended = run.failure
            try:
                answer = comm.finish(_end_doc(run), write, wait_s)
            except TimeoutError:
                say(
                    f"prism: error: no confirmation within {wait_s:g} s, "
                    f"PRISM_RDZV_TIMEOUT_S capped at {FINISH_CAP_S:g} s, that rank 0 "
                    f"wrote the record {out_dir / f'{run.run_id}.json'}"
                )
            except RankLost:
                # Rank 0 closed its link without an answer, as it does when it
                # dies or its write raises, so this rank ends with its own outcome.
                pass
            except Terminated:
                # As `_passes` does on SIGTERM, this rank removes the workdir it
                # still owns.
                if run.owns_workdir:
                    _discard(run.ctx.workdir)
                raise
            else:
                if answer is not None:
                    ended = ErrorInfo.model_validate(answer)
        finally:
            free_spare()
            comm.close()
            if (cursor := synced[0]) is not None:
                # A read-only directory fd holds no file data to lose.
                close_fault(cursor.fd, cursor.path)

        code = 0 if ended is None else ended.kind.exit_code
        # A rank prints the failure it knows itself, whose words may hold more
        # than rank 0 learned, as its own failure before a collective mismatch.
        shown = run.failure or ended
        if shown is not None:
            print(f"prism: error: {printed_words(shown)}", file=sys.stderr)
            # A leftover that failed the run is still there, so the removal must
            # not replace the run's error with its own.
            if run.owns_workdir:
                _discard(run.ctx.workdir)
        if saved is not None:
            lines = _record_lines(*saved, as_json)
            with keep_code(code):
                for line in lines:
                    out(line)
                flush_out()
        return code
