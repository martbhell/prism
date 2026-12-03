# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""RunRecord v2, the JSON document one run writes: its pydantic models, which also
load v1 records, the `tool` block of this process, the run id that names it,
`RanksFile`, its per-rank side file, `write_record` and `write_side_file`, which
publish them atomically, and `read_side_file`, which checks a side file read back."""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import secrets
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple, Protocol

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PlainSerializer,
    PositiveInt,
    ValidationInfo,
    field_validator,
    model_validator,
)

import prism_bench
from prism_bench.errors import ErrorKind
from prism_bench.measure import SpanKind
from prism_bench.plan.model import NeighborSpec
from prism_bench.properties import Property as Property  # noqa: PLC0414, re-export
from prism_bench.source import source_digest
from prism_bench.stats import (
    FIO_TOP_BIN_EDGE_NS,
    FIO_TOP_BIN_KEY_NS,
    HistogramScheme,
    PhaseResult,
    SteadyBytesGap,
)
from prism_bench.storage.faults import (
    cleaning_up,
    close_failed,
    close_fault,
    close_named,
)


def _require_utc(t: datetime) -> datetime:
    if t.utcoffset() != timedelta(0):
        raise ValueError(f"timestamp must be UTC, got offset {t.utcoffset()}")
    return t


_UtcTime = Annotated[
    AwareDatetime,
    AfterValidator(_require_utc),
    PlainSerializer(lambda t: t.strftime("%Y-%m-%dT%H:%M:%S.%fZ"), return_type=str),
]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ErrorInfo(_Model):
    """Why a run failed: the `PrismError` fields, with `rank` None when no single
    rank failed, and `capability` None for a failure that names no filesystem
    feature and in a record written before PRISM recorded it. It is the error
    that `verdict.outcome` picks from every rank's failure and findings, by the
    rule of docs/timing-protocol.md ("Findings"): the lowest rank's wrong data
    as `verify_mismatch`, or without any the lowest failed rank's failure that
    is not a skip (exit 3), or else the lowest failed rank's skip, and its
    message then names the first three other failures that differ from it and
    how many more failed otherwise."""

    kind: ErrorKind
    message: str
    rank: int | None
    capability: Capability | None = None


class ToolInfo(_Model):
    """The PRISM build that ran. `python` is `sys.executable`, so a record names the
    interpreter that ran, and `platform` is `<sysname>-<release>-<machine>`.
    `source_digest` is the first 12 hex digits of the sha256 of the installed
    `prism_bench` tree, as `prism remote deploy` hashes it, so two builds that share
    `version` but not their source differ in it. `bundle_digest` is the digest of
    the deployed bundle that ran, null outside one. Both are null in a record
    written before PRISM recorded them."""

    version: str
    python: str
    platform: str
    torch_version: str | None
    source_digest: str | None = None
    bundle_digest: str | None = None


class RanksInfo(_Model):
    """How many ranks ran, on how many nodes, and which launcher started them.
    `nodes` holds the sorted distinct hostnames of the ranks, and `node_hosts[k]`
    the hostname of node `k`, so nodes that share a host repeat it. `node_hosts` is
    empty in a record written before PRISM recorded it. `node_names[k]` is the
    name the scheduler gives node `k`, `SLURMD_NODENAME` under Slurm, which can
    differ from its hostname, and `node_names` is empty when a node's
    environment names none, as under the `local` scheduler, or in a record
    written before PRISM recorded it."""

    world_size: int
    num_nodes: int
    ranks_per_node: int
    launcher: Literal["local", "env", "torchrun", "slurm", "openmpi", "mpich", "pmix"]
    nodes: list[str]
    node_hosts: list[str] = []
    node_names: list[str] = []


class TargetInfo(_Model):
    """The filesystem under test. `path_template` is the `--target` text before
    `${VAR}` expansion and `path` the resolved path. `mount_source` and
    `mount_options` come from the target's mountinfo entry, with a valueless option
    mapped to `""`. On FUSE, `direct_io_supported` means the daemon accepted
    `O_DIRECT`, which bypasses only the client page cache. It is None, unknown, when
    the probe failed or did not run, as on a target that denies create."""

    path_template: str
    path: str
    fs_type: str
    block_size: int
    direct_io_supported: bool | None
    mount_source: str
    mount_options: dict[str, str]


class TimingInfo(_Model):
    """The clock calibration of docs/timing-protocol.md, in ns. `drift_err_ns` is the
    largest change of a rank's clock offset between a run's start and end
    calibrations, None without an end calibration, as for `prism env`.
    `node_clock_ns[k]` is the least and the greatest that node k's wall clock
    minus the record's clock, the one that gives `started_at` and each phase's
    `started_at`, can have been at either calibration, None without an end
    calibration and in a record written before PRISM recorded it."""

    clock: Literal["perf_counter_ns"]
    barrier_spread_ns: int
    rtt_p99_ns: int
    skew_bound_ns: int
    drift_err_ns: int | None = None
    node_clock_ns: list[tuple[int, int]] | None = None


DropMethod = Literal["fadvise", "hook", "none"]
"""How the page cache was dropped before a phase: `fadvise` by `POSIX_FADV_DONTNEED`
alone, `hook` by the drop hook after it, and `none` not at all."""


class CacheInfo(_Model):
    """The page-cache state before one phase: the policy asked for, how the cache was
    dropped, and the percent of the target's bytes whose pages are resident,
    estimated over `sample_files` files, a seeded sample of up to 4,096 of the files
    prepared, drawn in proportion to their bytes, that holds every file of at least
    1/4,096 of their bytes.
    `residency_before_pct` and `sample_files` are None when the residency cannot be
    observed, and then `residency_unknown` says why. `first_pass_ns` is how long the
    first fadvise pass of a `cold` preparation took, and `cold_after_ns` how long
    after its first fadvise its retries ended, both None for other policies.
    `sample_files` and `first_pass_ns` are None in a record written before PRISM
    recorded them.
    Each node measures its own residency. The block comes from the first node, in
    rank order, that measured a file, or from the first node when all measured no
    file. A node whose `sample_files` is None counts as one that measured a file.
    `residency_min_pct` and `residency_max_pct` are the lowest and highest over the
    nodes that measured a file, or every node when all measured no file,
    so an `as-is` phase whose files are
    warm on one node and cold on the others shows it. Both are None when any of
    those nodes has unknown residency, and in a record written before PRISM
    recorded them. `missing` counts paths that cache preparation found missing,
    once per path, node, and role. It is 0 when none are missing and None in a
    record written before PRISM counted them. When the `cold` sync's `stat` finds a
    named file's directory missing, preparation counts the directory once and
    skips its named files. `as-is` and `warm` count each of those files.
    `missing_first` is the first missing-path fault in node rank order, with each
    node's walk before its shares in rank order. It is None when no missing path
    was recorded."""

    policy: Literal["cold", "warm", "as-is"]
    drop_method: DropMethod
    residency_before_pct: float | None
    residency_unknown: str | None = None
    cold_after_ns: int | None = None
    sample_files: int | None = None
    first_pass_ns: int | None = None
    residency_min_pct: float | None = None
    residency_max_pct: float | None = None
    missing: int | None = None
    missing_first: str | None = None


class HistogramRecord(_Model):
    """`stats.LatencyHistogram` as a record field: op latencies counted per bucket of
    `scheme`. `counts` maps each bucket index that holds a latency to its count, in
    bucket order, as a JSON object with the index as its key. Under
    `log2-linear-32`, latency v ns falls in bucket v when v < 64. From 64 up, with
    s = bit_length(v) - 6, it falls in bucket 32 * s + (v >> s), and bucket b holds
    the integers from m << s to ((m + 1) << s) - 1, where s = b // 32 - 1 and
    m = b - 32 * s. Histograms of one scheme pool by summing counts."""

    scheme: HistogramScheme
    counts: dict[NonNegativeInt, PositiveInt]


class LatencyRecord(_Model):
    """`stats.LatencySummary` as a record field. `histogram` is None in a record
    written before PRISM recorded it, and its counts sum to `n`, or validation
    fails. `open_from_ns` is fio's open top bin edge when it holds samples.
    Percentiles at or above it are lower bounds."""

    n: int
    min_ns: int | None
    max_ns: int | None
    mean_ns: float | None
    p50_ns: int | None
    p90_ns: int | None
    p99_ns: int | None
    p999_ns: int | None
    method: Literal["exact", "log_histogram", "fio_histogram"]
    relative_error: float
    histogram: HistogramRecord | None = None
    open_from_ns: int | None = None

    @model_validator(mode="after")
    def _histogram_counts_n(self) -> LatencyRecord:
        if self.histogram is not None and sum(self.histogram.counts.values()) != self.n:
            raise ValueError(f"histogram counts do not sum to n {self.n}")
        return self


def _old_fio_latency(latency: LatencyRecord) -> LatencyRecord:
    if latency.method != "fio_histogram":
        return latency
    update = {
        name: FIO_TOP_BIN_EDGE_NS
        for name in ("p50_ns", "p90_ns", "p99_ns", "p999_ns")
        if getattr(latency, name) == FIO_TOP_BIN_KEY_NS
    }
    if latency.max_ns is not None and latency.max_ns >= FIO_TOP_BIN_EDGE_NS:
        update["open_from_ns"] = FIO_TOP_BIN_EDGE_NS
    return latency.model_copy(update=update) if update else latency


def _old_fio_ops(phase: PhaseRecord) -> PhaseRecord:
    completed = phase.latency.n
    if phase.ops == completed:
        return phase
    wall_ns = phase.wall_ns
    if wall_ns <= 0:
        raise ValueError(
            f"phase {phase.name} has wall_ns {wall_ns}, "
            "so its completed IOs give no ops_per_s"
        )
    directions = phase.directions
    if directions is not None:
        directions = {
            key: direction.model_copy(
                update={
                    "ops": direction.latency.n,
                    "ops_per_s": direction.latency.n * 10**9 / wall_ns,
                }
            )
            for key, direction in directions.items()
        }
    wire_per_op = phase.wire_per_op
    return phase.model_copy(
        update={
            "ops": completed,
            "ops_per_s": completed * 10**9 / wall_ns,
            "wire_per_op": (
                wire_per_op * phase.ops / completed
                if wire_per_op is not None and completed
                else None
            ),
            "directions": directions,
        }
    )


class DirectionRecord(_Model):
    """`stats.DirectionResult` as a record field: one IO direction of a fio phase."""

    bytes: int
    ops: int
    throughput_bps: float
    ops_per_s: float
    latency: LatencyRecord


class PerRankRecord(_Model):
    """One rank's share of a phase: its own duration, bytes, and ops, for a fio
    phase its start and exit lags, its `node_rank` as `node`, and as `target` the
    index of its target in `RunRecord.targets`, None for a one-target job."""

    rank: int
    duration_ns: PositiveInt
    bytes: int
    ops: int
    start_lag_ns: int | None = None
    exit_lag_ns: int | None = None
    node: int
    target: int | None = None


OpClass = Literal["data", "metadata"]
"""The NFS op classes of `ClientCounters`: `data` is READ, WRITE, and COMMIT, and
`metadata` the other ops a client process causes."""


class NfsCalls(_Model):
    """One NFS op's calls on one node and mount over one phase, from the op's line in
    `/proc/self/mountstats`: the calls that completed, the bytes they sent and
    received, their round trip and execute times summed in ns, and the calls that
    ended in an error. The kernel counts the times in whole ms (net/sunrpc/stats.c),
    so each sum is a multiple of 10**6."""

    ops: int
    bytes_sent: int
    bytes_recv: int
    rtt_sum_ns: int
    execute_sum_ns: int
    errors: int


ScanOp = Literal["READDIRPLUS", "READDIR"]
"""The NFS ops that list a directory, whose `NfsPerCall` a scan phase records."""


class NfsPerCall(_Model):
    """One directory-listing op's `NfsCalls` per call, on one node and mount over one
    paced scan phase of `metadata.list`: its calls per second of the
    `interval_ns` of its `ClientCounters`, the two client readings that counted
    them, which hold more than the phase window, the entries the node's ranks listed over its calls, and its reply
    bytes, round trip, and execute time over its calls."""

    calls_per_s: float
    entries_per_call: float
    bytes_recv_per_call: float
    rtt_per_call_ns: float
    execute_per_call_ns: float


class LliteCount(_Model):
    """One counter of a Lustre client's llite stats over one phase: `samples`, the
    events it counted, and the sum of their sizes as `bytes` for a counter in bytes,
    or of their times as `time_ns` for a counter in usecs, else None."""

    samples: int
    bytes: int | None = None
    time_ns: int | None = None


class LdlmNamespace(_Model):
    """One Lustre client lock namespace after a phase, from its directory under
    `/sys/fs/lustre/ldlm/namespaces`: `lock_count`, the locks the client held,
    `lru_size`, the most it keeps unused, 0 when the client sizes its LRU itself,
    `lock_unused_count`, the unused locks in its LRU, and `lru_max_age_ns`, the
    age at which the client cancels an unused lock, each None when its file is
    unreadable and the last two also in a record written before PRISM recorded
    them (lustre/ldlm/ldlm_resource.c)."""

    lock_count: int | None
    lru_size: int | None
    lock_unused_count: int | None = None
    lru_max_age_ns: int | None = None


class ClientCounters(_Model):
    """One node's client counters for one target, and for NFS one op class, over one
    phase. `target` is the index into the job's targets, None for a one-target job.

    On NFS the counters come from `/proc/self/mountstats`, one entry per op class,
    and `calls` maps each op of the class whose calls rose to its `NfsCalls`, so
    their `ops` sum to `rpc_ops`. A target without per-op stats has one entry with
    `op_class` and every counter None, and so has a node and mount whose per-op
    counters fell between the readings, as after a remount. On Lustre that entry's
    `llite` maps each llite stats counter that rose to its `LliteCount`, and is None
    where the stats are unreadable, as for a user without root on Lustre 2.15, and
    then `llite_unreadable` says why, as `listdir of /sys/kernel/debug/lustre/llite
    raised EACCES (needs root)`. `ldlm` maps each lock namespace of the mount's
    filesystem to its `LdlmNamespace` after the phase, and `mdc_max_rpcs_in_flight`
    each metadata client of it to its `max_rpcs_in_flight` under
    `/sys/fs/lustre/mdc`, each None where that directory is unreadable. `calls`,
    `llite`, and the Lustre fields are None in a record written before PRISM
    recorded them. `per_call` maps each `ScanOp` in `calls` to its `NfsPerCall` on a
    phase with `scans`, and is None on every other phase. `interval_ns` is the
    monotonic time between the two client readings that counted every counter of the
    entry, read before the phase's agreement and after its closing barrier, so it
    holds more than the phase window; None in a record written before PRISM recorded
    it. `rpc_depth_mean` is the summed `execute_sum_ns` of `calls` over
    `interval_ns`, an estimate of the mean count of the class's RPCs in flight
    between the readings, None off NFS and in a record written before PRISM recorded
    it."""

    node: int
    target: int | None = None
    op_class: OpClass | None = None
    rpc_ops: int | None = None
    rpc_retrans: int | None = None
    queue_mean_ns: float | None = None
    rtt_mean_ns: float | None = None
    exe_mean_ns: float | None = None
    calls: dict[str, NfsCalls] | None = None
    llite: dict[str, LliteCount] | None = None
    llite_unreadable: str | None = None
    ldlm: dict[str, LdlmNamespace] | None = None
    mdc_max_rpcs_in_flight: dict[str, int | None] | None = None
    per_call: dict[ScanOp, NfsPerCall] | None = None
    interval_ns: int | None = None
    rpc_depth_mean: float | None = None


class TransportDelta(_Model):
    """One NFS transport of a mount over one phase, from its `xprt:` line in
    `/proc/self/mountstats`: the rises of its connects, sends, receives, and
    replies that matched no request, the requests outstanding, the backlog queue
    length, and the sending and pending queue lengths, each averaged over the
    sends, and `max_slots`, the most slots it ever had in use, read after the
    phase. A count is None when the line's protocol does not print it, as `udp`
    prints no connects, and a mean also at 0 sends."""

    proto: str
    connects: int | None
    sends: int | None
    recvs: int | None
    bad_xids: int | None
    slots_mean: float | None
    backlog_mean: float | None
    sending_mean: float | None
    pending_mean: float | None
    max_slots: int | None


class OscState(_Model):
    """One Lustre object storage client of a mount at the readings before and after
    a phase: `grant_bytes_*`, its `cur_grant_bytes`, the space its object storage
    target granted it for cached writes, and `avail_bytes_*`, the target's
    `kbytesavail` in bytes, its free space as the client last saw it, each None
    when its file is unreadable."""

    grant_bytes_before: int | None
    grant_bytes_after: int | None
    avail_bytes_before: int | None
    avail_bytes_after: int | None


class Statfs(_Model):
    """The statvfs(3) of a target: its inodes, `f_files`, its free inodes,
    `f_ffree`, the bytes an unprivileged process may still write, `f_bavail`
    times `f_frsize`, and its size, `f_blocks` times `f_frsize`."""

    inodes_total: int
    inodes_free: int
    avail_bytes: int
    total_bytes: int


class MountState(_Model):
    """One node's mount of one target over one phase, read with its
    `ClientCounters`. `statfs_before` and `statfs_after` are the `Statfs` of the
    reading rank's target just before the first counter reading and just after
    the second. On NFS, `state_calls` maps each op of `STATE_OPS` whose calls
    rose to its `NfsCalls`, `events` each counter of the block's `events:` line to
    its rise, and `transports` holds one `TransportDelta` per `xprt:` line, in
    print order. Off NFS they are None. On Lustre, `osc` maps each object storage
    client of the mount's filesystem to its `OscState`, and is None off Lustre.
    `unread` maps `statfs`, `state_calls`, `events`, `transports`, or `osc` to why
    it is None on its filesystem, such as `transport count changed from 2 to 1`,
    or `counter fell between readings` for `state_calls` after a remount."""

    node: int
    target: int | None = None
    statfs_before: Statfs | None = None
    statfs_after: Statfs | None = None
    state_calls: dict[str, NfsCalls] | None = None
    events: dict[str, int] | None = None
    transports: list[TransportDelta] | None = None
    osc: dict[str, OscState] | None = None
    unread: dict[str, str] = {}


def nfs_state(m: MountState) -> bool:
    """Whether `m` is the state of an NFS mount: it holds `state_calls`, or in
    `unread` why they are None, as when a per-op counter fell between the
    readings. Off NFS it holds neither."""
    return m.state_calls is not None or "state_calls" in m.unread


def rpcs_counted(client: Sequence[ClientCounters] | None) -> bool:
    """Whether every entry of `client`, the client counters of one phase, counts
    NFS RPCs. An entry without `rpc_ops`, as on a local or Lustre target or for a
    node and mount whose per-op counters fell between the readings, leaves that
    node's RPCs unknown, so a sum of the phase's RPCs over its entries would
    count too few."""
    return bool(client) and all(c.rpc_ops is not None for c in client or [])


class CopyOffload(_Model):
    """Whether the NFS server did the `copy_file_range` copies of one phase itself,
    judged from the `client` counters of the phase's nodes on NFS. `copy_calls`
    counts the `COPY` calls that ended without an error, `copy_errors` the ones
    that ended in one, and `write_bytes` the bytes the `WRITE` calls sent, each
    summed over the nodes whose `data` entry holds `calls`. `client_share` is
    `write_bytes` over the phase's `bytes`, the payload copied, None at 0 bytes
    and when a node that copied bytes has no such entry: near 0 when the server
    copied, and about 1 when the client copied the bytes itself. `fallback_nodes`
    lists, in order, each node that copied bytes with no `COPY` call that ended
    without an error, or whose `WRITE` bytes passed `OFFLOAD_CLIENT_SHARE` of its
    ranks' bytes, and `offloaded` is true when it is empty, every node that
    copied bytes has such an entry, and `copy_calls` is above 0. A node whose
    per-op counters fell between the readings, as after a remount, has none, and
    nothing then shows that the server copied its bytes. `WRITE` alone counts,
    since a copy from a cached source reads nothing and an op may read the files
    it copied. A phase that was not offloaded gets the caveat
    `copy not offloaded`. The caveat alone does not fail the run."""

    copy_calls: int
    copy_errors: int
    write_bytes: int
    client_share: float | None
    fallback_nodes: list[int]
    offloaded: bool


class NicBytes(_Model):
    """The bytes one network interface received and sent, from `/proc/net/dev`."""

    rx_bytes: int
    tx_bytes: int


class DentryState(_Model):
    """The node's dentry cache, from `/proc/sys/fs/dentry-state`: the dentries
    the kernel holds, those that no process uses, and the negative ones, which
    cache a name that does not exist."""

    dentries: int
    dentries_unused: int
    dentries_negative: int


class CgroupMemory(_Model):
    """The cgroup v2 memory controller of the node reader over one phase:
    `cgroup`, its `0::` line of `/proc/self/cgroup`, `cgroup_ns_root`, whether
    the cgroup mount shows the top of a cgroup namespace, `memory.max` after the
    phase, None for `max`, `memory.current` before and after, `memory.peak`
    after, None on a kernel without it, and the rise of each `memory.events`
    key."""

    cgroup: str
    cgroup_ns_root: bool
    memory_max_bytes: int | None
    memory_current_before_bytes: int
    memory_current_after_bytes: int
    memory_peak_bytes: int | None
    memory_events: dict[str, int]


class NodeCounters(_Model):
    """One node's CPU, network, memory, and delegation returns over one phase, read
    by the node's local rank 0. `cpu_busy_pct` is the busy share of all CPUs in
    percent, from the `cpu` line of `/proc/stat`, with iowait counted as idle.
    `net` maps each interface of `/proc/net/dev` whose byte counts rose to its
    `NicBytes`, loopback included. `mem_used_bytes` is `MemTotal` minus
    `MemAvailable` of `/proc/meminfo` after the phase. `cpu_some_us` is the rise of
    the `total` of the `some` line of `/proc/pressure/cpu`, the microseconds in
    which at least one runnable task waited for a CPU, and `interval_ns` the
    monotonic time between the two readings, the interval that `cpu_busy_pct` and
    `cpu_some_us` cover.
    `delegreturns` is the rise of the `DELEGRETURN` op count, summed over the
    distinct NFS mounts of the job's targets on the node, and counts the
    delegations that any process on the node returned. A field is None when its
    file is unreadable, `cpu_busy_pct` also when no tick passed, `cpu_some_us`
    also on a kernel without pressure stall information, and `delegreturns` also
    when no target is on an NFS mount or no such mount counts `DELEGRETURN`, as
    an NFSv3 mount does not. `netns` is the reading process's network namespace,
    the target of `/proc/self/ns/net` such as `net:[4026531992]`, whose interfaces
    `net` counts, and `netns_host` says whether it is the namespace of the
    host's init, None when the rank cannot tell: it cannot read PID 1's link, or
    it runs in a PID namespace of its own, as in a container, where PID 1 is not
    the host's init. A rank in a container's own network namespace counts only
    that namespace's interfaces, which may carry none of the storage traffic
    (network_namespaces(7)). `dentries_before` and `dentries_after` are the
    node's `DentryState` at the two readings, and `memory_cgroup` the node
    reader's `CgroupMemory`. `unread` maps `dentry_state` or `memory_cgroup` to
    why it is None, such as `memory controller on a cgroup v1 hierarchy`.
    `interval_ns` is None only in records written before it existed, and
    `netns`, `netns_host`, the dentries, and `memory_cgroup` are None, and
    `unread` empty, in records written before PRISM recorded them."""

    node: int
    cpu_busy_pct: float | None
    net: dict[str, NicBytes] | None
    mem_used_bytes: int | None
    cpu_some_us: int | None = None
    delegreturns: int | None = None
    interval_ns: int | None = None
    netns: str | None = None
    netns_host: bool | None = None
    dentries_before: DentryState | None = None
    dentries_after: DentryState | None = None
    memory_cgroup: CgroupMemory | None = None
    unread: dict[str, str] = {}


Capability = Literal[
    "rename_noreplace",
    "rename_exchange",
    "tmpfile_link",
    "copy_file_range",
    "copy_offload",
    "reflink",
    "ofd_lock",
    "posix_lock",
    "flock",
    "user_xattr",
    "fallocate",
    "punch_hole",
    "seek_hole",
    "statx_btime",
    "direct_io",
]
"""The filesystem features that `storage.capabilities.probe_capabilities` probes,
in the order it probes them."""


class CapabilityFact(_Model):
    """Whether a target offers one `Capability`: `supported` is None when the probe
    could not tell, `errno` names the error behind a False or None, and `note` is a
    fixed-form detail, such as `replaced an existing name`."""

    supported: bool | None
    errno: str | None = None
    note: str | None = None


class Capabilities(_Model):
    """The capability facts of one mount as one node probed them, once per run in a
    probe directory under the target: one `CapabilityFact` per `Capability`, the
    resolution in ns at which the target stored a modification time, None when it
    matched no step, the monotonic ns the probes took, and `left`, the probe
    directory when its removal failed."""

    facts: dict[Capability, CapabilityFact]
    mtime_granularity_ns: int | None
    probe_ns: int
    left: str | None = None


class NodeMount(_Model):
    """The mountinfo entry of one target as one node sees it, with a valueless option
    mapped to `""`, as in `TargetInfo`. `effective_options` holds the `opts:` line
    of the mount's block in `/proc/self/mountstats`, which also prints the
    attribute cache times at their defaults, with `lookupcache` set to `all` when
    the line leaves it out. It is None off NFS and when `/proc/self/mountstats` is
    unreadable. `lustre_version` is the node's Lustre client version, such as
    `2.15.5`, for a `lustre` mount, None off Lustre, when the node cannot read it,
    and in a record written before PRISM recorded it. `capabilities` holds what the
    node's probes of the mount found, after the idle window, and is None when the
    node could not resolve the mount for them and in a record written before PRISM
    recorded it."""

    source: str
    options: dict[str, str]
    effective_options: dict[str, str] | None = None
    lustre_version: str | None = None
    capabilities: Capabilities | None = None


class ModuleIdentity(_Model):
    """One kernel module of the filesystem client as `/sys/module/<name>` shows it:
    the text of its `version` file, which only a module that declares a version
    has, and of its `srcversion` file, a hash of its source that a built-in module
    lacks, each None when the file is missing."""

    version: str | None
    srcversion: str | None


FactSource = Literal[
    "/proc/sys/kernel/osrelease",
    "platform.release",
    "/proc/stat",
    "os.cpu_count",
    "/proc/cpuinfo",
    "sysctl",
    "platform.processor",
    "platform.machine",
]
"""Where a node read one of its `FactName` facts."""
FactName = Literal["kernel", "cpus", "cpu_model"]
"""The `NodeFacts` fields whose source `NodeFacts.sources` names."""


class ToolIdentity(_Model):
    """One tool a job names, as one node resolved it. `name` is the tool's key in
    the params' `tools()`, such as `git`. `path` is where the node's `PATH`, or the
    absolute command, led, and `real` that path with every symlink resolved.
    `version` is the first line that `--version`, or `-VV` for python, printed in a
    clean environment, `sha256` is the hash of the file at `real`, and `fs_type` is
    the type of the mount holding it. A fact the node could not read is None, and
    `error` says why, such as `not found on PATH`."""

    name: str
    path: str | None = None
    real: str | None = None
    version: str | None = None
    sha256: str | None = None
    fs_type: str | None = None
    error: str | None = None


class NodeFacts(_Model):
    """One node's client facts, read once per run by its local rank 0. The node's
    hostname is `ranks.node_hosts[node]`. `kernel` is `/proc/sys/kernel/osrelease`,
    else `platform.release()`. `cpus` is the count of `cpu<N>` lines of
    `/proc/stat`, the online CPUs, else `os.cpu_count()`. `mem_total_bytes` is
    `MemTotal` of `/proc/meminfo`. `cpu_model` is the first `model name` of
    `/proc/cpuinfo`, else on arm64, which prints none, the first CPU's
    implementer, part, variant, and revision from the same file, such as
    `implementer 0x41 part 0xd0c variant 0x3 revision 1`
    (arch/arm64/kernel/cpuinfo.c), else its first `cpu` (ppc64), `uarch`
    (RISC-V), or `machine` (s390x) line. When `/proc/cpuinfo` gives none, it is
    the sysctl `machdep.cpu.brand_string` on macOS or `hw.model` on FreeBSD,
    else `platform.processor()`, else `platform.machine()`. `sources` maps each
    of the three facts that is known to where it came from, and is None in
    records written before it existed. `modules` maps each module of
    `evidence.CLIENT_MODULES` that `/sys/module` shows, loaded or built in, to its
    `ModuleIdentity`, and is None in records written before it existed.
    `nic_speeds_mbps` maps each interface of `/sys/class/net` to its speed in
    Mbit/s, None when the interface reports none, as a down link or loopback
    does. `mounts[i]` is the mount of target `i` of `RunRecord.targets`, or of
    `target` for a one-target job, None when this node could not resolve it. A
    field is None when none of its sources can be read.
    `tools` identifies each tool the job's params name, in name order, `tool_path`
    is the `PATH` they were found on, `libc` the node's C library, such as
    `glibc 2.34`, and `tools_digest` 16 hex digits that two nodes share when they
    run the same tool binaries and C library. The digest is None when a found
    tool's sha256 could not be read or its version probe could not be executed,
    did not exit in time, or died by a signal. The last three fields are None for
    a job that names no tool, and records written before PRISM identified tools
    hold none of them."""

    node: int
    kernel: str | None
    cpu_model: str | None
    cpus: int | None
    mem_total_bytes: int | None
    nic_speeds_mbps: dict[str, int | None]
    mounts: list[NodeMount | None]
    sources: dict[FactName, FactSource] | None = None
    tools: list[ToolIdentity] = []
    tool_path: str | None = None
    libc: str | None = None
    tools_digest: str | None = None
    modules: dict[str, ModuleIdentity] | None = None


class ClientIdleUse(_Model):
    """The NFS ops that made one node's idle window read used, from
    `/proc/self/mountstats`. `node` and `target` name the node and the reading
    rank's target, as in `ClientCounters`, and `op_counts` maps each op outside
    `STATE_OPS` whose count rose during the window to its rise."""

    node: int
    target: int | None = None
    op_counts: dict[str, int]


Role = Literal["victim", "neighbor"]
"""Which load a rank of a neighbor job runs: the job's scenario or its neighbor."""

Pass = Literal["quiet_pre", "contended", "quiet_post"]
"""The three passes of a neighbor job, in the order they run."""


class NeighborEffect(_Model):
    """What a neighbor did to the victim, on the victim's `contended` phase.
    `covered` says the neighbor ran through the victim's whole window. The ratios
    compare the victim's `contended` and `quiet_post` phases with `quiet_pre`, and
    `neighbor_bps` is the neighbor phase's throughput. docs/metrics.md defines each
    field."""

    covered: bool
    slowdown_p99: float | None
    throughput_retained: float
    neighbor_bps: float
    baseline_drift: float
    qos_cap_ratio: float | None


class SlowOpRecord(_Model):
    """One of a phase's slowest ops, from `measure.SlowOp`. `started_at` is the
    earliest wall time the op can have started, on the clock `started_at` of the
    phase uses, and `path` is relative to the rank's target when it lies below it.
    docs/metrics.md defines each field."""

    rank: int
    op_index: int
    latency_ns: int
    started_at: _UtcTime
    path: str | None
    errno: str | None


class IntervalRecord(_Model):
    """`stats.IntervalSeries` as a record field: the phase over time, in intervals of
    `width_ns` counted from each rank's `t0`, the last one ending at the phase's
    `wall_ns`. Each list holds one entry per interval, and `errors` holds one such
    list per errno name that an op raised, or validation fails. docs/metrics.md
    defines each field."""

    width_ns: PositiveInt
    ops: list[NonNegativeInt]
    bytes: list[NonNegativeInt]
    errors: dict[str, list[NonNegativeInt]]
    latency_p50_ns: list[NonNegativeInt | None]
    latency_p99_ns: list[NonNegativeInt | None]

    @model_validator(mode="after")
    def _one_entry_per_interval(self) -> IntervalRecord:
        lengths = {len(self.bytes), len(self.latency_p50_ns), len(self.latency_p99_ns)}
        lengths.update(map(len, self.errors.values()))
        if lengths - {len(self.ops)}:
            raise ValueError(f"interval lists differ from the {len(self.ops)} of ops")
        return self


class ScanTally(_Model):
    """One rank's paced scans of one `metadata.list` phase, which the scenario keeps
    with `RunContext.keep_scans` and rank 0 reduces to the phase's `ScanRecord`:
    the job's `scan_rate`, the rank's scans `due` before the stonewall, the entries
    its scans listed, and, for each scan it started, its end minus its due time in
    `response_ns` and its time from start to end over its entry count in
    `per_entry_ns`, which skips a scan that listed nothing."""

    scan_rate: float
    due: int
    entries: int
    response_ns: list[int]
    per_entry_ns: list[int]


class ScanLatency(_Model):
    """The nearest-rank p50, p90, and p99 of one time of each paced scan or stat
    that the ranks of a phase started, in ns, each None under the sample floor of
    `stats.nearest_rank`. A due scan or stat that no rank started has no time and
    is left out."""

    p50_ns: int | None
    p90_ns: int | None
    p99_ns: int | None


class ScanRecord(_Model):
    """The paced directory scans of one `metadata.list` phase, reduced over the
    ranks that ran it. `response` and `per_entry` cover the `done` scans only, so
    when `done` is below `due`, `response` can be lower or higher than it would be
    over every due scan. docs/metrics.md defines each field."""

    scan_rate: float
    due: int
    done: int
    entries: int
    scans_per_s: float
    response: ScanLatency
    per_entry: ScanLatency
    md_ops_per_s: float | None


class RevisitTally(_Model):
    """One rank's revisit schedule of one phase, which the scenario keeps with
    `RunContext.keep_revisit` and rank 0 reduces to the phase's `RevisitRecord`:
    the seconds between two stats of one file, the rounds of stats of each file,
    the rank's stats `due` before the stonewall, the stats that started `late`,
    for each stat it started its end minus its due time in `response_ns`, and the
    time the runner's phase boundary added to the phase's first interval in
    `bridge_ns`, None on a phase that no warmup phase of the same interval
    precedes."""

    interval_s: float
    rounds: int
    due: int
    late: int
    response_ns: list[int]
    bridge_ns: int | None


class RevisitRecord(_Model):
    """The revisit schedule of one phase, reduced over the ranks that ran it.
    `response` covers the `done` stats only. docs/metrics.md defines each
    field."""

    interval_s: float
    rounds: int
    due: int
    done: int
    late: int
    response: ScanLatency
    bridge_ns: int | None


class ChildIo(_Model):
    """The `/proc/self/io` counters of the child processes of one phase: the rise of
    each counter of a rank's process between its readings around the phase, less
    the rank's own reads and writes. docs/metrics.md defines each field."""

    rchar: int
    wchar: int
    syscr: int
    syscw: int
    read_bytes: int
    write_bytes: int
    cancelled_write_bytes: int


class ChildRecord(_Model):
    """The child processes that the ops of one phase started, on one rank, which the
    scenario keeps with `RunContext.keep_child`, or summed over the ranks that ran
    the phase. `exit_codes` counts the children by exit code, or by `signal <n>`
    for one a signal ended. `io` is None when a rank could not tell its children's
    IO, and `io_unknown` then says why. `groups_live` counts the children whose
    process group was still live when the wait for the group ended. It is None
    when a child had no such wait, and in a record written before PRISM recorded
    it. docs/metrics.md defines each field."""

    children: int
    exit_codes: dict[str, int]
    user_us: int
    system_us: int
    voluntary_switches: int
    involuntary_switches: int
    io: ChildIo | None
    io_unknown: str | None
    groups_live: int | None = None


class AppendNode(_Model):
    """Counts for the writers of one node. The tally excludes foreign chunks."""

    node: NonNegativeInt
    writers: NonNegativeInt
    appended: NonNegativeInt
    lost: NonNegativeInt
    torn: NonNegativeInt
    duplicated: NonNegativeInt
    out_of_order: NonNegativeInt
    lost_share: float | None


class AppendOutcome(_Model):
    """What rank 0 found when it read back a log that every writer of a phase
    appended whole records to. `witness` maps each nonzero count among `lost`,
    `torn`, `duplicated`, `out_of_order`, and `foreign` to its first example.
    docs/metrics.md defines each field."""

    writers: NonNegativeInt
    appended: NonNegativeInt
    lost: NonNegativeInt
    torn: NonNegativeInt
    duplicated: NonNegativeInt
    out_of_order: NonNegativeInt
    foreign: NonNegativeInt
    lost_share: float | None
    by_node: list[AppendNode]
    witness: dict[str, str]


class LockWait(_Model):
    """The waits for one lock, or one kind of lock, in a phase, pooled over every
    contender, and the holds that followed them. `witness` describes the longest
    wait, and is None with no acquisition. docs/metrics.md defines each field."""

    lock: str
    contenders: NonNegativeInt
    acquisitions: NonNegativeInt
    wait_p50_ns: int | None
    wait_p99_ns: int | None
    wait_p999_ns: int | None
    wait_max_ns: NonNegativeInt
    waits_over_1s: NonNegativeInt
    waits_over_10s: NonNegativeInt
    hold_p50_ns: int | None
    hold_p99_ns: int | None
    hold_max_ns: NonNegativeInt
    wait_share: float | None
    jain_fairness: float | None
    starved: NonNegativeInt
    witness: str | None


class StaleRead(_Model):
    """The polls of one phase whose readers wait to see what another rank
    published, pooled over the readers. `method` names how a reader looks, such as
    `stat`, `delay_censored` names the delay quantiles that fell among timed-out
    polls, and `witness` describes the first poll whose first try was stale.
    docs/metrics.md defines each field."""

    method: str
    polls: NonNegativeInt
    first_try_stale: NonNegativeInt
    first_try_stale_share: float | None
    timeouts: NonNegativeInt
    delay_p50_ns: int | None
    delay_p99_ns: int | None
    delay_max_ns: int | None
    delay_censored: list[str]
    pollers: NonNegativeInt
    poller_spread: float | None
    witness: str | None
    missed_by_p99_ns: int | None = None
    lost_wakeups: NonNegativeInt | None = None


class Leftovers(_Model):
    """What the removals of a phase could not remove at once. `witness` names the
    first leftover, and is None when every count is 0. docs/metrics.md defines
    each field."""

    fallbacks: NonNegativeInt
    retries: NonNegativeInt
    silly_renamed: NonNegativeInt
    enotempty: NonNegativeInt
    witness: str | None


class SegmentOutcome(_Model):
    """What the writers and consumers of one `swarm.eventlog` window met: the
    seals, when consumers first read each seal's manifest line, an upper bound on
    each seal's delay to that read, and the counts of manifest lines, segment
    reads, and tail reads that went wrong. `delay_censored` names the delay
    quantiles whose rank fell among seals first read after the window or never.
    `unbounded` is None in records of builds that did not count it.
    docs/metrics.md defines each field."""

    seals: NonNegativeInt
    rename_replays: NonNegativeInt
    writer_defects: NonNegativeInt
    seen_in_window: NonNegativeInt
    censored: NonNegativeInt
    unseen: NonNegativeInt
    unbounded: NonNegativeInt | None = None
    delay_p50_ns: NonNegativeInt | None
    delay_p99_ns: NonNegativeInt | None
    delay_max_ns: NonNegativeInt | None
    delay_censored: list[str]
    clock_err_max_ns: NonNegativeInt
    torn_tails: NonNegativeInt
    bad_lines: NonNegativeInt
    duplicated_lines: NonNegativeInt
    dangling_lines: NonNegativeInt
    dangling_unresolved: NonNegativeInt
    short_reads: NonNegativeInt
    zero_filled_reads: NonNegativeInt
    mismatched_reads: NonNegativeInt
    estale: NonNegativeInt
    tail_zero_filled_reads: NonNegativeInt | None
    tail_mismatched_reads: NonNegativeInt | None


class SqliteOutcome(_Model):
    """What the sessions and readers of one `swarm.sqlite` phase met on their
    databases: the transactions that started over after `database is locked`,
    the readers' read transactions, and the size of the write-ahead log.
    docs/metrics.md defines each field."""

    writers: NonNegativeInt
    busy_retries: NonNegativeInt
    readers: NonNegativeInt
    reads: NonNegativeInt
    reader_busy_retries: NonNegativeInt
    read_p50_ns: int | None
    read_p99_ns: int | None
    read_max_ns: int | None
    wal_bytes_max: int | None


class PhaseHazards(_Model):
    """The outcomes of one measured phase that its mount does not promise to
    prevent. Each block is None in a phase that cannot show it."""

    append: AppendOutcome | None = None
    lock_wait: LockWait | None = None
    stale_read: StaleRead | None = None
    leftovers: Leftovers | None = None
    segments: SegmentOutcome | None = None
    sqlite: SqliteOutcome | None = None


class FailedPhase(_Model):
    """The readings around the phase that failed, as `RunRecord.failed_phase`
    describes: the `client`, `node_counters`, and `mount_state` that a
    `PhaseRecord` of phase `name` would hold."""

    name: str
    client: list[ClientCounters]
    node_counters: list[NodeCounters]
    mount_state: list[MountState]


WritebackStage = Literal["start", "setup", "prepare"]
"""Where a rank ran a `syncfs` that failed: `start`, the one it runs on its target
before the job writes anything, `setup`, the one that ends a scenario's setup, as
`data.read` runs under `durability=fsync` or `cache=cold`, and `prepare`, the one
of a `cold` cache preparation."""


class WritebackError(_Model):
    """One `syncfs` that failed with errno `errno` on the filesystem of the
    directory `path`, run by job rank `rank` on node `node` in `stage`."""

    rank: int
    node: int
    stage: WritebackStage
    errno: str
    path: str


SIDE_NAME = "[A-Za-z0-9_][A-Za-z0-9._-]{0,119}"
"""The pattern of one name of a side file's path, which never matches `.` or `..`."""

SIDE_PATH = f"^{SIDE_NAME}(/{SIDE_NAME})?$"

RANK_DIGITS = 10
"""The most digits of the rank in a raw side file's name. Rank 0 holds one TCP
connection to each other rank, and Linux gives a process fewer than 2**31 file
descriptors (`sysctl_nr_open_max` in fs/file.c), so a job has fewer than 2**31 ranks."""


class SideFile(_Model):
    """One file that rank 0 wrote beside the record, as `RunRecord.side_files`
    describes."""

    path: str = Field(pattern=SIDE_PATH)
    kind: Literal["ranks", "raw"]
    sha256: str = Field(pattern="^[0-9a-f]{64}$")


class RankDetailRecord(_Model):
    """One rank's share of one phase, before rank 0 pooled it: the histogram of the
    rank's op latencies, and its intervals on the phase's `intervals` grid, null when
    the phase's are. The histograms of a phase's ranks pool to the phase's
    `latency.histogram`, and their intervals' `ops`, `bytes`, and `errors` sum to
    the phase's."""

    rank: int
    histogram: HistogramRecord
    intervals: IntervalRecord | None


class RanksPhaseRecord(_Model):
    """The ranks of one phase, one entry per entry of the phase's `per_rank`, in that
    order."""

    name: str
    ranks: list[RankDetailRecord]


class RanksFile(_Model):
    """The per-rank side file of one run, the `ranks` entry of the record's
    `side_files`, as gzipped JSON. `phases[i]` holds the ranks of the record's
    `phases[i]`. In Python, `RanksFile.model_validate_json` over the gunzipped
    bytes loads it."""

    schema_version: Literal["prism.ranks/v1"]
    run_id: str
    phases: list[RanksPhaseRecord]


class PhaseRecord(_Model):
    """`stats.PhaseResult` as a record field, plus the per-rank shares it reduced, the
    phase's wall-clock start, its stonewall, its start spread, and the NFS client
    counters around it. `cache` is the page-cache state the first node, in rank order,
    that measured a file (or the first node when all measured no file) prepared and
    measured before it, None in a record written before PRISM
    recorded it. `sweep_nodes` lists the nodes that ran a sub-phase of a
    `node_sweep` job, and is None for a phase every node ran. In a neighbor job,
    `role` says which ranks the phase reduced and `pass_`, `pass` in JSON, which
    pass it belongs to, and `neighbor_effect` is set on the victim's `contended`
    phase. All three are None outside a neighbor job.
    `server_observed_bytes` is never written by PRISM. An operator fills it from the
    storage backend's counters, as docs/timing-protocol.md describes.
    `throughput_steady_gap` names why `throughput_steady_bps` is None, and is None
    when it is not and in a record written before PRISM recorded it.
    `slow_ops`, `errno_counts`, `intervals`, and `ops_steady_per_s` are None for a
    phase an external tool timed and in a record written before PRISM recorded
    them. The intervals' `ops`, `bytes`, and `errors` sum to the phase's `ops`,
    `bytes`, and `errno_counts`, or validation fails.
    `node_counters` holds one `NodeCounters` per node whose local rank 0 ran the
    phase, read around it as `client` is, None on a neighbor phase and in a record
    written before PRISM recorded it. `mount_state` holds one `MountState` per
    node and mount, read with `client`, None where `client` is and in a record
    written before PRISM recorded it. `wire_per_op` is the `rpc_ops` of the
    `client` entries, summed over nodes, over `ops`. It is None when an entry has
    no `rpc_ops`, as off NFS, at 0 ops, and where `client` is None. It is also
    None on a lead with co-phases and on a `contended` pass, whose counters hold
    the RPCs of the co-phases' ops or of the neighbor, and in a record written
    before PRISM recorded it.
    `window` names the lead phase whose window a co-phase shares, and is None for
    a phase with a window of its own. A co-phase's `cache`, `client`,
    `node_counters`, and `mount_state` are None, since they belong to its lead,
    and its `exhausted_ranks` is its lead's, since the lead's loop runs its ops.
    `scans` holds the paced scans of a `metadata.list` phase with `scan_rate`, and
    is None on every other phase. `revisit` holds the revisit schedule of a phase
    whose scenario keeps one, and is None on every other phase and in a record
    written before PRISM recorded it. `child` holds the child processes of a phase
    whose ops start them, and is None on every other phase and in a record
    written before PRISM recorded it. `hazards` holds the phase's unpromised
    outcomes that its scenario counted (docs/metrics.md, "Unpromised hazards"),
    and is None for a phase whose scenario counts none and in a record written
    before PRISM counted them. `copy_offload` judges a phase whose copies used
    `copy_file_range` on NFS, and is None on every other phase and in a record
    written before PRISM recorded it.
    `per_rank` holds one entry for each of the phase's `world_size` ranks, no
    rank twice, and `world_size` is at least 1, or validation fails.
    `name` has a character other than white space, and every rank's
    `duration_ns` is above 0, as every phase PRISM times has, or validation
    fails.
    When PRISM loads a `fio.job` record from before scenario version 9, it sets each
    `fio_histogram` percentile equal to the key of fio's open top bin to the bin's
    lower edge, and from before version 8 it sets each phase's and direction's `ops` to
    its `latency.n`, with `ops_per_s` counted over it and a stored `wire_per_op`
    rescaled to it, so a report shows these numbers in place of the stored ones.
    docs/metrics.md defines each field."""

    model_config = ConfigDict(serialize_by_alias=True, validate_by_name=True)

    name: str = Field(pattern=r"\S")
    kind: SpanKind
    role: Role | None = None
    pass_: Pass | None = Field(None, alias="pass")
    started_at: _UtcTime
    cache: CacheInfo | None = None
    world_size: int = Field(ge=1)
    wall_ns: int
    skew_bound_ns: int
    bytes: int
    logical_bytes: int | None
    ops: int
    throughput_bps: float
    throughput_bps_lower: float
    ops_per_s: float
    straggler_ratio: float
    timing_quality: Literal["good", "degraded"]
    stonewall_ns: int | None = None
    exhausted_ranks: int | None = None
    start_spread_ns: int
    latency: LatencyRecord
    concurrency_ratio: float
    onset_latency: LatencyRecord
    herd_ratio: float | None
    first_op_offset_max_ns: int | None
    bytes_per_s: tuple[int, ...]
    throughput_peak_1s_bps: float | None
    throughput_steady_bps: float | None
    throughput_steady_gap: SteadyBytesGap | None = None
    ops_steady_per_s: float | None = None
    directions: dict[Literal["read", "write"], DirectionRecord] | None = None
    client: list[ClientCounters] | None = None
    node_counters: list[NodeCounters] | None = None
    mount_state: list[MountState] | None = None
    wire_per_op: float | None = None
    server_observed_bytes: int | None = None
    sweep_nodes: list[int] | None = None
    window: str | None = None
    neighbor_effect: NeighborEffect | None = None
    slow_ops: list[SlowOpRecord] | None = None
    errno_counts: dict[str, int] | None = None
    intervals: IntervalRecord | None = None
    scans: ScanRecord | None = None
    revisit: RevisitRecord | None = None
    child: ChildRecord | None = None
    hazards: PhaseHazards | None = None
    copy_offload: CopyOffload | None = None
    per_rank: list[PerRankRecord]

    @model_validator(mode="after")
    def _one_share_per_rank(self) -> PhaseRecord:
        if len(self.per_rank) != self.world_size:
            raise ValueError(
                f"per_rank has {len(self.per_rank)} entries, not world_size "
                f"{self.world_size}"
            )
        seen: set[int] = set()
        for entry in self.per_rank:
            if entry.rank in seen:
                raise ValueError(f"per_rank repeats rank {entry.rank}")
            seen.add(entry.rank)
        return self

    @model_validator(mode="after")
    def _intervals_sum_to_phase(self) -> PhaseRecord:
        series = self.intervals
        if series is None:
            return self
        if len(series.ops) != -(-self.wall_ns // series.width_ns):
            raise ValueError("intervals do not cover the phase's wall_ns")
        errors = {name: sum(c) for name, c in series.errors.items()}
        if (sum(series.ops), sum(series.bytes)) != (self.ops, self.bytes) or (
            self.errno_counts is not None and errors != self.errno_counts
        ):
            raise ValueError("intervals do not sum to the phase's ops, bytes, errors")
        return self

    @classmethod
    def from_result(
        cls,
        result: PhaseResult,
        per_rank: Sequence[PerRankRecord],
        *,
        started_at: datetime,
        start_spread_ns: int,
        cache: CacheInfo | None = None,
        stonewall_ns: int | None = None,
        exhausted_ranks: int | None = None,
        client: list[ClientCounters] | None = None,
        node_counters: list[NodeCounters] | None = None,
        mount_state: list[MountState] | None = None,
        wire_per_op: float | None = None,
        sweep_nodes: list[int] | None = None,
        window: str | None = None,
        role: Role | None = None,
        pass_: Pass | None = None,
        slow_ops: list[SlowOpRecord] | None = None,
        errno_counts: dict[str, int] | None = None,
        scans: ScanRecord | None = None,
        revisit: RevisitRecord | None = None,
        child: ChildRecord | None = None,
        copy_offload: CopyOffload | None = None,
    ) -> PhaseRecord:
        """Return `result` with `per_rank` and the runner's phase fields attached.
        Raises pydantic `ValidationError` when `PhaseResult` has a field this model
        lacks, `per_rank` has other than `result.world_size` entries, or `started_at`
        is not UTC."""
        return cls.model_validate(
            {
                **asdict(result),
                "per_rank": list(per_rank),
                "started_at": started_at,
                "cache": cache,
                "start_spread_ns": start_spread_ns,
                "stonewall_ns": stonewall_ns,
                "exhausted_ranks": exhausted_ranks,
                "client": client,
                "node_counters": node_counters,
                "mount_state": mount_state,
                "wire_per_op": wire_per_op,
                "sweep_nodes": sweep_nodes,
                "window": window,
                "role": role,
                "pass_": pass_,
                "slow_ops": slow_ops,
                "errno_counts": errno_counts,
                "scans": scans,
                "revisit": revisit,
                "child": child,
                "copy_offload": copy_offload,
            }
        )


class SemanticsCheck(_Model):
    """One POSIX property judged over a run. `checked` counts the events the check
    judged, `violations` the ones that broke the property, `timed_out` the ones
    whose wait passed the scenario's timeout with nothing that broke the property,
    `faults` the storage errors, by syscall and errno as `stat ESTALE`, that the
    check's readers met and that it judged as no event, so `checked` leaves them
    out, and `example` describes the first violation, else the first timeout, or
    is None. `calls` counts the calls of the check's reads by syscall, and
    `misses` the calls among them that found no file, by `<syscall> ENOENT`, so
    `misses["stat ENOENT"]` over `calls["stat"]` is the miss rate of stat. Both are
    empty for a check that does not count its calls. Each count is at least 0,
    so counts summed over checks never cancel and a record with a negative count
    fails to load. When nothing counted the events that a check judged, as for
    violations that a phase recorded without counting its reads, `checked` holds
    only its violations and timeouts, so `violations` over `checked` is then no
    rate. The property held when
    `violations` and `timed_out` are 0 and `checked` is above 0. A check with all
    three at 0 judged no event, so it reads not checked. `promised` says whether
    the run promised the property, by the rule of docs/timing-protocol.md
    ("Findings"), and only a promised check with violations or timeouts fails the
    run."""

    property: Property
    promised: bool
    checked: NonNegativeInt
    violations: NonNegativeInt
    example: str | None
    timed_out: NonNegativeInt = 0
    faults: dict[str, NonNegativeInt] = Field(default_factory=dict)
    calls: dict[str, NonNegativeInt] = Field(default_factory=dict)
    misses: dict[str, NonNegativeInt] = Field(default_factory=dict)


def call_misses(calls: Mapping[str, int], misses: Mapping[str, int]) -> str:
    """Return the misses of `SemanticsCheck` counts `calls` and `misses` per
    syscall, as `stat ENOENT 3 in 1,000,000 calls (3 per 1M); open ENOENT 0 in
    1,000 calls`, joined by `; `, the syscalls with the most misses first and
    the rest by name. A syscall with misses gives their rate per million calls, to
    the whole number from 100 and to 3 significant digits below it. Returns "" when
    `calls` is empty. Raises nothing."""
    parts = []
    for syscall in sorted(calls, key=lambda s: (-misses.get(f"{s} ENOENT", 0), s)):
        missed, made = misses.get(f"{syscall} ENOENT", 0), calls[syscall]
        text = f"{syscall} ENOENT {missed:,} in {made:,} call{'' if made == 1 else 's'}"
        if missed and made:
            rate = missed * 10**6 / made
            text += f" ({rate:,.0f} per 1M)" if rate >= 100 else f" ({rate:.3g} per 1M)"
        parts.append(text)
    return "; ".join(parts)


def violation_text(
    violations: int,
    checked: int,
    calls: Mapping[str, int],
    misses: Mapping[str, int],
) -> str:
    """Return the violations of a check, or of checks summed, as `<violations>
    of <checked>`, or with `calls`, the misses that `call_misses` gives, then `;
    <n> torn or older in <m> whole reads` when `n`, the violations that are not
    misses, is above 0, `m` being `checked` less the misses. So every ratio it
    gives counts one kind of call or read. Raises nothing."""
    if not calls:
        return f"{violations} of {checked}"
    missed = sum(misses.values())
    rest, reads = violations - missed, checked - missed
    whole = f"{reads:,} whole read{'' if reads == 1 else 's'}"
    other = f"; {rest:,} torn or older in {whole}" if rest > 0 else ""
    return f"{call_misses(calls, misses)}{other}"


def violation_counts(check: SemanticsCheck) -> str:
    """Return the violations of `check` as the text that follows its property,
    ` <violations> of <checked>`, or for a check with `calls`, `: ` and the
    misses by call, as `violation_text` gives them, whose reads leave out the
    `timed_out` waits that `checked` holds. Raises nothing."""
    sep = ": " if check.calls else " "
    reads = check.checked - check.timed_out if check.calls else check.checked
    counts = violation_text(check.violations, reads, check.calls, check.misses)
    return f"{sep}{counts}"


class _Counted(Protocol):
    """A check's counts, as a `SemanticsCheck` or a summary row carries them."""

    @property
    def checked(self) -> int: ...
    @property
    def violations(self) -> int: ...
    @property
    def timed_out(self) -> int: ...
    @property
    def calls(self) -> Mapping[str, int]: ...
    @property
    def misses(self) -> Mapping[str, int]: ...


class CheckCounts(NamedTuple):
    """The counts of some checks split as `check_counts` splits them: `checked`
    and `violations` summed over the checks that do not count their calls,
    `plain` whether there are any, and `calls`, `misses`, `judged`, and
    `violated` the `calls`, `misses`, `checked` less `timed_out`, and
    `violations` summed over the checks that do, `calls` empty when there are
    none. So `judged` counts reads, without the waits that timed out."""

    plain: bool
    checked: int
    violations: int
    calls: dict[str, int]
    misses: dict[str, int]
    judged: int
    violated: int

    def text(self) -> str:
        """Return the counts as `<violations> of <checked>` when no check counts
        its calls. Otherwise return `<violations> of <checked> checks` for the
        checks that do not, then the violations by call that `violation_text`
        gives for those that do, joined by `; `, each part only when it has
        checks. So no ratio divides a miss of a call by a judged read. Raises
        nothing."""
        plain = f"{self.violations:,} of {self.checked:,}"
        if not self.calls:
            return plain
        calls = violation_text(self.violated, self.judged, self.calls, self.misses)
        return f"{plain} checks; {calls}" if self.plain else calls


def check_counts(checks: Sequence[_Counted]) -> CheckCounts:
    """Return the `CheckCounts` of `checks`, split by whether a check counts
    its calls, that is has `calls`. Every surface that sums checks of one
    property splits them here, so a miss rate never mixes with a judged-read
    ratio. Raises nothing."""
    plain = [c for c in checks if not c.calls]
    counted = [c for c in checks if c.calls]
    calls: dict[str, int] = {}
    misses: dict[str, int] = {}
    for c in counted:
        for k, n in c.calls.items():
            calls[k] = calls.get(k, 0) + n
        for k, n in c.misses.items():
            misses[k] = misses.get(k, 0) + n
    return CheckCounts(
        plain=bool(plain),
        checked=sum(c.checked for c in plain),
        violations=sum(c.violations for c in plain),
        calls=calls,
        misses=misses,
        judged=sum(c.checked - c.timed_out for c in counted),
        violated=sum(c.violations for c in counted),
    )


ParamScale = Literal["total", "per_rank"]
"""How a work param sizes a job as ranks are added. `total` is an amount for the whole
job, which its ranks split, so a sweep over ranks that holds it fixed is strong
scaling. `per_rank` is an amount that each rank running the op does whole, so the
job's work grows with its ranks, weak scaling."""


class WorkloadInfo(_Model):
    """What a scenario's ops mean, as the scenario declares it for the run's params.
    `op_unit` names one op, the unit of `ops`, `ops_per_s`, and op latency, in each
    phase that `phase_op_unit` does not name. `phase_op_unit` maps each phase of the
    run, or in a scenario's declared `workload` each phase it can run, to the op of
    that phase, empty in a record written before PRISM recorded it.
    `synchronized` is true when every rank's op ends at a collective with every
    other rank's, so op latency is a per-rank completion time of one job-wide op and
    not a sample of a tail. `param_scale` maps each work param, one that sets a
    count of ops or entries or an amount of bytes that a rank works through, to its
    `ParamScale`, or to null, no claim, when the scenario claims neither for the
    run's params, as when a rank's share of a phase grows with the number of other
    ranks. Params that set rank roles or the size of a shared store, such as
    `writers`, `boards`, or `keys`, are not work params."""

    op_unit: str
    phase_op_unit: dict[str, str] = {}
    synchronized: bool
    param_scale: dict[str, ParamScale | None]


TeardownState = Literal["pending", "done", "failed"]
"""Where teardown stood when rank 0 wrote the record, as `RunRecord.teardown` says."""

_STAGE = """The most time any rank spent in the {stage} stage, in ns, as
docs/metrics.md defines it, over the ranks whose stage times rank 0 had collected
when it wrote the record. Null when none of them started the stage, and in a record
written before PRISM recorded it."""


class RunRecord(_Model):
    """One run of one scenario, written by rank 0 to `<out>/<run_id>.json`.

    `started_at` and `finished_at` accept only UTC times and serialize as
    `YYYY-MM-DDTHH:MM:SS.ffffffZ`. A naive or non-UTC time fails validation.
    `durability`, `io_mode`, and `data_pattern` are None for scenarios that move no
    file data, `fio.job` sets only `io_mode`, as `FioJob` describes, and
    `coord.pingpong`, `coord.lock`, and `coord.append` set `durability` and `io_mode`
    and no `data_pattern`, since no seed param sets their bytes. `data.write`,
    `data.read`, the checkpoint scenarios, `workflow.tar`, `workflow.untar`,
    `workflow.copy_tree`, `workflow.git_clone` without `repo_url`, and
    `swarm.publish` end `data_pattern` with the bound on the distinct bytes that
    its field description gives. `cache` is
    set only in a record written before PRISM recorded `phases[].cache`, as the
    state before the first measured phase, and is None in every newer record.
    `semantics` holds one check per property and pass that the findings and
    checks of a scenario name, as `verdict.fold` folds them, and is empty for a
    scenario that names none. `client_idle` is the verdict of the idle window
    of docs/timing-protocol.md: False when another process used an NFS target
    during it, True when every node saw no use, and None when no node could tell.
    `client_idle_use` holds one entry per node and mount that saw use, in the order
    of the reading ranks, and is empty unless `client_idle` is False. It is None in
    a record written before PRISM recorded it.
    `node_facts` holds one `NodeFacts` per node that reported them, in node order,
    and is None in a record written before PRISM recorded it.
    `targets` lists each distinct path of a target list once, in first-seen order,
    the victim's paths before the neighbor's, and `target` is `targets[0]`. It is
    None for a one-target job. `target_list` is the victim's target templates as
    given, in order and with repeats, None in a record written before PRISM
    recorded it. Each entry is the `path_template` of an entry of `targets`, or of
    `target` for a one-target job, or validation fails. `neighbor` is the job's
    neighbor, with its own target list as given, and `params` stay the victim's.
    `scenario_version` is the scenario's `version` and `neighbor_version` the
    neighbor scenario's, null without a neighbor. Both are null in a record written
    before PRISM recorded them. `workload` is the scenario's `WorkloadInfo` for
    the run's params, the victim's in a neighbor job, and null in a record written
    before PRISM recorded it.
    `teardown` is `pending` in the copy rank 0 writes after the last pass verified
    and before teardown, which stays the record when the job ends before teardown
    and the workdir removal finish. Once they finished it is `failed` when a rank
    was lost, a rank's teardown raised, or a passing run's workdir removal failed,
    and `done` otherwise. A failed run's workdir is removed best effort, unchecked.
    `teardown` is null in a record written before PRISM recorded it. `error` holds
    the failure that `verdict.outcome` picks by the rule of
    docs/timing-protocol.md#findings, and is null when the run passed. `setup_ns`,
    `prepare_ns`, `deferred_ns`, `verify_ns`, and `teardown_ns` are the untimed
    stages of the run, and `cpu_policy_lead_ns` the wait before it, as their field
    descriptions define them.
    `side_files` lists the files rank 0 wrote beside the record, as its field
    description says.
    `schema_version` is `prism.record/v2` in every record PRISM writes, and
    `prism.record/v1` in a record an earlier PRISM wrote, whose
    `phases[].cache.residency_before_pct` came from a sample drawn without regard
    to file size, as CHANGELOG.md says.
    """

    schema_version: Literal["prism.record/v1", "prism.record/v2"]
    run_id: str
    job_id: str | None
    scenario: str
    scenario_version: int | None = None
    workload: WorkloadInfo | None = None
    params: dict[str, Any]
    status: Literal["ok", "failed", "skipped"]
    error: ErrorInfo | None
    started_at: _UtcTime
    finished_at: _UtcTime
    tool: ToolInfo
    ranks: RanksInfo
    target: TargetInfo
    targets: list[TargetInfo] | None = None
    target_list: list[str] | None = None
    neighbor: NeighborSpec | None = None
    neighbor_version: int | None = None
    timing: TimingInfo
    cache: CacheInfo | None = Field(
        default=None,
        description="""The page-cache state before the first measured phase, set only
in a record written before PRISM recorded `phases[].cache`, and null in every newer
record. `phases[].cache` describes its fields.""",
    )
    durability: Literal["fsync", "close", "none", "fdatasync"] | None
    io_mode: Literal["buffered", "direct"] | None
    data_pattern: str | None = Field(
        description="""How the run's file bytes were made: `seeded:<seed>` when a seed
param sets them, then `; distinct<=<n>` when the scenario recorded a bound on how
much of that data repeats, and null when no seed param sets them. `n` bounds the
distinct bytes among the bytes that the phases count, up to per-file headers that
name a device, as the benchmark page says, so storage that deduplicates or
compresses data can store and move that few, as docs/metrics.md says under `bytes`. `seeded:<seed>` alone makes no claim either way: a scenario that records
no bound, a run that failed before its scenario learned the bound or could not stat the files that give it, and a record
written before PRISM recorded it hold that form. Each benchmark page says whether
its files repeat data."""
    )
    phases: list[PhaseRecord]
    semantics: list[SemanticsCheck] = []
    declared_promises: list[Property] | None = Field(
        default=None,
        description="""The properties declared for every target of the run, by the
`promises` of the site's mounts through the job file or by `prism run --promise`, which
the run took as promised on each mount of class `other`. None when none was declared.""",
    )
    client_idle: bool | None = None
    client_idle_use: list[ClientIdleUse] | None = None
    node_facts: list[NodeFacts] | None = None
    teardown: TeardownState | None = None
    findings_complete: bool | None = Field(
        default=None,
        description="""Whether every rank's findings had reached rank 0 when it wrote
the record. False in the copy written with `teardown` `pending`, and in the record
written after teardown when rank 0 met a lost rank, when a rank's doc of the end of
the run did not reach rank 0 within its wait, or when a forked worker of a rank died
before it sent its findings. True otherwise, and null in a record written before
PRISM recorded it.""",
    )
    setup_ns: int | None = Field(default=None, description=_STAGE.format(stage="setup"))
    prepare_ns: int | None = Field(
        default=None, description=_STAGE.format(stage="prepare")
    )
    deferred_ns: int | None = Field(
        default=None, description=_STAGE.format(stage="deferred")
    )
    verify_ns: int | None = Field(
        default=None, description=_STAGE.format(stage="verify")
    )
    teardown_ns: int | None = Field(
        default=None, description=_STAGE.format(stage="teardown")
    )
    cpu_policy_lead_ns: int | None = Field(
        default=None,
        description="""The time in ns that the job's `launch.sh` waited before it
started PRISM, so that the site's `cpu_policy` collector could read the node before
the first measured phase, as docs/metrics.md defines it. 0 when the job waited no
lead, as on a site without `cpu_policy`, and null when the variable that gives it
holds no whole number, and in a record written before PRISM recorded it.""",
    )
    side_files: list[SideFile] | None = Field(
        default=None,
        description="""Every file rank 0 wrote beside the record, which `prism remote
fetch` copies with it, empty when it wrote none, and null in a record written before
PRISM recorded it. `path` is relative to the record's directory, and `sha256` is the
hex sha256 of the file's bytes. A `path` other than one or two names joined by `/`,
each 1 to 120 ASCII letters, digits, `.`, `_`, and `-` starting with a letter, digit, or
`_`, fails validation. Kind `ranks` is `<run_id>.ranks.json.gz`, the gzip of
the JSON document that "Ranks file" below describes. Kind `raw` is one rank's raw
output of one phase, `<run_id>-<family>/r<rank>-<phase>.json`, where `<family>` is
the scenario name before its first dot, such as fio's json+ document, or of the
verify stage, `r<rank>-verify.json` in the same directory, which only a record whose
verify passed holds. A failed record also holds the raw docs that the ranks kept in
the phase that failed. If two raw outputs share a path, the record lists no raw
side files.""",
    )
    writeback_errors: list[WritebackError] | None = Field(
        default=None,
        description="""Each `syncfs` error that a rank met, by rank, then in the
order the rank met them. Stage `start` is the `syncfs` that each rank runs on its
target before the job writes anything, so its error is one that the mount held
from before the job, and it reaches rank 0 with the first gather of the job. The
`setup` and `prepare` errors are those of each rank whose errors rank 0 had
collected when it wrote the record, rank 0 always among them. A `syncfs` reports
the writeback errors of every file of its filesystem, whichever process wrote the
file (syncfs(2), fs/sync.c), so an entry tells what the node's mount reported,
not that the run lost data. After such an error the rank fsyncs each file it
passed to that sync, and the run fails with kind `io_error` naming the first
that fails (`storage.cache.sync_filesystems`). Empty when no rank met one, and
null in a record written before PRISM recorded it.""",
    )
    failed_phase: FailedPhase | None = Field(
        default=None,
        description="""The client counters, node counters, and mount state that the
ranks read before and after the phase that failed, which has no `phases` entry,
with the phase's name, or the name of its window's lead when it shares a window.
When a rank was lost after the phase started and before rank 0 had gathered it,
`failed_phase` holds only rank 0's own readings, none when rank 0 sat the phase
out or met the loss before its closing counter readings. Null when no phase
failed, when the failure came before the phase started, as in cache
preparation, and in a record written before PRISM recorded it.""",
    )

    @model_validator(mode="after")
    def _target_list_described(self) -> RunRecord:
        described = {t.path_template for t in self.targets or [self.target]}
        missing = [p for p in self.target_list or [] if p not in described]
        if missing:
            raise ValueError(
                f"target_list entries {missing} name no target's path_template"
            )
        return self

    @field_validator("phases", mode="after")
    @classmethod
    def _old_fio_phases(
        cls, phases: list[PhaseRecord], info: ValidationInfo
    ) -> list[PhaseRecord]:
        """Normalize old fio records: the open top bin in phase and direction
        latencies before scenario version 9, as docs/metrics.md#open_from_ns
        describes, and the ops of each phase and direction before version 8, as
        docs/metrics.md#fio-phases describes."""
        version = info.data.get("scenario_version")
        if info.data.get("scenario") != "fio.job" or (version or 0) >= 9:
            return phases

        normalized = []
        for phase in phases:
            directions = phase.directions
            if directions is not None:
                directions = {
                    key: direction.model_copy(
                        update={"latency": _old_fio_latency(direction.latency)}
                    )
                    for key, direction in directions.items()
                }
            normalized.append(
                phase.model_copy(
                    update={
                        "latency": _old_fio_latency(phase.latency),
                        "directions": directions,
                    }
                )
            )
        if (version or 0) < 8:
            return [_old_fio_ops(phase) for phase in normalized]
        return normalized


LEAD_VAR = "PRISM_CPU_POLICY_LEAD_NS"
"""The variable in which `launch.sh` gives PRISM the CPU policy lead it waited, in
ns, which the record holds as `cpu_policy_lead_ns`."""


def tool_info() -> ToolInfo:
    """Return the `tool` block of this process. The torch version comes from package
    metadata, so torch is never imported, and `bundle_digest` from
    `PRISM_BUNDLE_DIGEST`, which the bundle's `bin/prism` exports."""
    try:
        torch_version: str | None = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        torch_version = None
    u = os.uname()
    return ToolInfo(
        version=prism_bench.__version__,
        python=sys.executable,
        platform=f"{u.sysname}-{u.release}-{u.machine}",
        torch_version=torch_version,
        source_digest=source_digest(),
        bundle_digest=os.environ.get("PRISM_BUNDLE_DIGEST"),
    )


def new_run_id(scenario: str, now: datetime | None = None) -> str:
    """Return `<scenario>-<yyyymmddThhmmssZ>-<8 hex>` for a run starting at `now`,
    or at the current UTC time when None. The 32 random bits keep runs started in the
    same second apart. Raises `ValueError` if `now` is naive, since its UTC time is
    unknown."""
    if now is not None and now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    t = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return f"{scenario}-{t:%Y%m%dT%H%M%SZ}-{secrets.token_hex(4)}"


def write_record(record: RunRecord, out_dir: Path) -> Path:
    """Write `record` as UTF-8 JSON to `<out_dir>/<run_id>.json` and return that path.

    It creates `out_dir` and its missing parents and fsyncs the parent of each
    directory it creates. It then writes and fsyncs `.<run_id>.json.<random>.tmp`
    beside the final name, renames it into place, and fsyncs `out_dir`, so a reader
    sees either no file or the whole record. When the open of one of these
    directories for its fsync raises `PermissionError`, as for one that this user
    may write but not read, it prints `prism: warning: cannot fsync <directory>:
    <strerror>, so <path> may not survive a crash` on stderr in place of that
    fsync, where `<path>` is the directory it created in `<directory>`, or else the
    file it published. An existing record of the same name is
    replaced. A failure before the rename removes the temp file and re-raises, with
    a failed removal of the temp file in its notes. Raises `OSError` from the
    filesystem, and `IoError` (kind `io_error`, exit 4) naming a close that failed,
    after the words of a write or fsync that failed before it.
    """
    final = out_dir / f"{record.run_id}.json"
    data = (record.model_dump_json(indent=2) + "\n").encode()
    warn_unsynced(publish_file(final, data))
    return final


def raw_file_name(rank: int, phase: str) -> str:
    """Return the name of the raw doc of rank `rank` in phase `phase`, which rank 0
    writes in the record's raw dir `<run_id>-<family>/`."""
    return f"r{rank}-{phase}.json"


def write_side_file(
    out_dir: Path, path: str, kind: Literal["ranks", "raw"], data: bytes
) -> SideFile:
    """Write `data` to `<out_dir>/<path>` as `write_record` writes a record, and
    return its `SideFile`. Raises pydantic's `ValidationError`, before it writes,
    when `path` is not a side file's path (`SIDE_PATH`), and what `write_record`
    raises."""
    side = SideFile(path=path, kind=kind, sha256=hashlib.sha256(data).hexdigest())
    warn_unsynced(publish_file(out_dir / path, data))
    return side


def read_side_file(directory: Path, side: SideFile) -> bytes | None:
    """Return the bytes of `side`, a side file that the record in `directory`
    lists, or None when their sha256 is not the one `side` lists, so no reader
    uses a side file that changed after its record was written. Raises `OSError`
    from the filesystem."""
    data = (directory / side.path).read_bytes()
    return data if hashlib.sha256(data).hexdigest() == side.sha256 else None


def publish_file(final: Path, data: bytes) -> list[str]:
    """Write `data` to `final` as `write_record` writes a record, but print
    nothing, and return the words after `prism: warning: ` of each warning that
    `write_record` prints in place of a directory's fsync, which are none when
    it fsynced every directory. Raises what `write_record` raises."""
    missing = [d for d in final.parents if not d.exists()]
    final.parent.mkdir(parents=True, exist_ok=True)
    # fsync(2): an fsync of a file "does not necessarily ensure that the entry in
    # the directory containing the file has also reached disk"; that needs an
    # fsync of the directory too. So fsync the parent of each directory mkdir made.
    skipped = [sync_dir(d.parent, d) for d in reversed(missing)]
    tmp = final.with_name(f".{final.name}.{secrets.token_hex(4)}.tmp")
    # Mode 0o666 under the umask, as open() uses. tempfile.mkstemp would leave the
    # record readable only by its creator (Python docs, tempfile.mkstemp).
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        try:
            with os.fdopen(fd, "wb", closefd=False) as f:
                f.write(data)
            os.fsync(fd)
        except BaseException as err:  # noqa: BLE001, re-raised after the close
            raise _close_after(fd, tmp, err)
        close_named(fd, tmp)
        os.replace(tmp, final)
    except BaseException:
        with cleaning_up(tmp.unlink):
            raise
    skipped.append(sync_dir(final.parent, final))
    return [words for words in skipped if words is not None]


def sync_dir(directory: Path, entry: Path) -> str | None:
    """Fsync `directory`, which holds `entry`, and return None. When the open of
    `directory` raises `PermissionError`, return the words after `prism:
    warning: ` of the warning that `write_record` prints in place of the fsync.
    Raises `OSError` from any other open or from the fsync, and `IoError` (kind
    `io_error`, exit 4) naming a close that failed, after the words of the fsync
    when that failed too."""
    try:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    except PermissionError as err:
        return (
            f"cannot fsync {directory}: {err.strerror}, so {entry} may not survive "
            "a crash"
        )
    try:
        os.fsync(fd)
    except BaseException as err:  # noqa: BLE001, re-raised after the close
        raise _close_after(fd, directory, err)
    close_named(fd, directory)
    return None


def warn_unsynced(skipped: Sequence[str]) -> None:
    """Print `prism: warning: <words>` on stderr for each of `skipped`, the words
    that `publish_file` returns for a directory whose fsync it skipped."""
    for words in skipped:
        print(f"prism: warning: {words}", file=sys.stderr)


def _close_after(fd: int, path: Path, err: BaseException) -> BaseException:
    """Close the `fd` of `path` after `err` ended a write or fsync through it, and
    return the error to raise: `err`, or the `IoError` (kind `io_error`, exit 4)
    that `faults.close_failed` makes of it when the close fails too."""
    shut = close_fault(fd, path)
    return err if shut is None else close_failed(err, shut)
