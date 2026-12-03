# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""POSIX semantics under concurrency: the table of properties each mount class
promises, `promised`, which reads it for one mount, and the `coord.*` scenarios that
check them across ranks with `RunContext.check`, whose setup rejects a node-local
target on a multi-node job. docs/posix-semantics.md cites the sources of the
table."""

from __future__ import annotations

import errno
import fcntl
import functools
import itertools
import math
import os
import random
import re
import shutil
import struct
import sys
import time
from array import array
from collections import Counter
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import suppress
from dataclasses import dataclass, field
from fractions import Fraction
from functools import partial
from hashlib import blake2b
from pathlib import Path
from typing import (
    Annotated,
    Any,
    ClassVar,
    Final,
    Literal,
    NamedTuple,
    TypeGuard,
    TypeVar,
    get_args,
)

from pydantic import (
    Field,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)

from prism_bench.clock import Clock
from prism_bench.dist.comm import RankLost
from prism_bench.dist.context import ContextConflict, RankContext
from prism_bench.errors import ErrorKind, ScenarioError, call_each
from prism_bench.measure import Recorder, SpanKind
from prism_bench.record import (
    AppendNode,
    AppendOutcome,
    LockWait,
    PhaseHazards,
    Property,
    StaleRead,
    WorkloadInfo,
)
from prism_bench.scenarios.base import (
    ByteCount,
    Check,
    Floor,
    Json,
    JudgeContext,
    Judgment,
    Mount,
    ParamsBase,
    PhaseSpec,
    PropertyCheck,
    Requirement,
    RunContext,
    Store,
    VerifyContext,
    op_range,
    prefix_proves_nothing,
)
from prism_bench.scenarios.workers import (
    WORKER_FD,
    Workers,
    ack,
    read_exact,
    write_all,
)
from prism_bench.stats import (
    SCHEME_BITS,
    bucket_of,
    censored_quantiles,
    histogram_quantile,
    pool_histograms,
    sorted_lower_median,
)
from prism_bench.storage.buffers import AlignedBuffer, seeded_bytes
from prism_bench.storage.cache import CachePolicy, Durability, IoMode
from prism_bench.storage.faults import (
    RESIDUE,
    CutRead,
    Fault,
    FaultTally,
    HeldFd,
    Syscall,
    classify,
    close_after,
    close_all,
    close_failed,
    close_fault,
    close_named,
    listed_names,
    met_faults,
    missing,
    open_fd,
    pread_at,
    pwrite_full,
    read_and_close,
    read_before,
    read_into_and_close,
    read_whole_and_close,
    stat_size,
)
from prism_bench.storage.posix import (
    IoError,
    apply_durability,
    closing_on_error,
    target_info,
    write_full,
)
from prism_bench.units import Millis, PositiveSeconds, format_duration
from prism_bench.verdict import Finding, Tally

T = TypeVar("T")

Pairing = Literal["cross_node", "same_node"]

MountClass = Literal["local", "nfs", "lustre", "other"]

_CLASS_OF: Mapping[str, MountClass] = {
    "ext4": "local",
    "xfs": "local",
    "btrfs": "local",
    "tmpfs": "local",
    "zfs": "local",
    "nfs": "nfs",
    "nfs4": "nfs",
    "lustre": "lustre",
}

# Wider than class local, since overlay can break a hard link on copy-up and fail a
# rename of a lower directory with EXDEV (Documentation/filesystems/overlayfs.rst).
LOCAL_FS = frozenset(
    {fs for fs, cls in _CLASS_OF.items() if cls == "local"}
    | {"ext2", "ext3", "f2fs", "overlay"}
)
"""Filesystem types that live on one node's disks or memory. PRISM treats any other
type, such as nfs4, lustre, or fuse.sshfs, as shared."""

_LOCKS: frozenset[Property] = frozenset({"fcntl_exclusion", "flock_exclusion"})

PROMISES: Mapping[MountClass, frozenset[Property]] = {
    # Not inplace_atomic: POSIX makes one write atomic, not a truncate followed by
    # writes (write(2), open(2) O_TRUNC).
    "local": frozenset(get_args(Property))
    - {"visible_within_timeout", "inplace_atomic"},
    # Not excl_create: each excl_file holder reads its counter through a new open,
    # which relies on close-to-open revalidation to drop the client's cached data
    # (nfs(5)). The Linux client drops it when the file's change attribute moved
    # (fs/nfs/inode.c), and a change attribute made from coarse timestamps can stay
    # equal across two updates inside one tick, so a stale read would pose as a lost
    # update. Not rename_exclusive or link_exclusive: the duplicate request cache
    # does not cover every failure, so a retried RENAME or LINK the server already
    # ran can fail and tell the winner it lost (RFC 1813 section 4.5).
    "nfs": frozenset(
        {"close_to_open", "fcntl_exclusion", "flock_exclusion", "atomic_replace"}
    ),
    # Only properties with a Lustre source in docs/posix-semantics.md, which cites
    # Lustre issue LU-14949 for atomic_replace. The manual's "most operations are
    # atomic" states none of rename_exclusive, link_exclusive, excl_create,
    # no_estale, or append_atomic, so those stay measurements.
    "lustre": frozenset(
        {"close_to_open", "atomic_replace", "fcntl_exclusion", "flock_exclusion"}
    ),
    "other": frozenset(),
}
"""The properties each mount class promises before mount options are applied."""

HELD_OPEN: Mapping[MountClass, frozenset[Property]] = {
    # The Linux NFS client renames a file it holds open aside before a rename over
    # it lands, so other clients find the name missing for a moment
    # (docs/posix-semantics.md).
    "nfs": frozenset({"atomic_replace"}),
}
"""The properties each mount class does not promise for a file that a client holds
open while a rename replaces it."""

# nfs(5): local_lock makes flock, POSIX (fcntl) locks, or both local to the client.
_NFS_LOCAL_LOCK: Mapping[str, frozenset[Property]] = {
    "all": _LOCKS,
    "flock": frozenset({"flock_exclusion"}),
    "posix": frozenset({"fcntl_exclusion"}),
}


def _nfs_dropped(options: Mapping[str, str]) -> frozenset[Property]:
    """Return what `nocto`, `nolock`, and `local_lock` take from an `nfs` mount."""
    dropped = set(_NFS_LOCAL_LOCK.get(options.get("local_lock", ""), ()))
    if "nolock" in options:
        dropped |= _LOCKS
    if "nocto" in options:
        dropped.add("close_to_open")
    return frozenset(dropped)


def _lustre_dropped(options: Mapping[str, str]) -> frozenset[Property]:
    """Return both lock exclusions unless the `lustre` mount has `flock`.

    mount.lustre(8): only clients mounted with `flock` keep flock(2) locks coherent
    with each other, `localflock` keeps them on one client, and `noflock` fails
    them. The client takes fcntl(2) locks through the same handler,
    `ll_file_operations_flock` in lustre/llite/file.c.
    """
    return frozenset() if "flock" in options else _LOCKS


_DROPPED_BY: Mapping[MountClass, Callable[[Mapping[str, str]], frozenset[Property]]] = {
    "nfs": _nfs_dropped,
    "lustre": _lustre_dropped,
}


def mount_class(fs_type: str) -> MountClass:
    """Return the class of a mountinfo filesystem type: `local` for ext4, xfs,
    btrfs, tmpfs, and zfs, `nfs` for nfs and nfs4, `lustre` for lustre, and `other`
    for every other type, such as gpfs, fuse (EdenFS), and fuse.* (sshfs, s3fs)."""
    return _CLASS_OF.get(fs_type, "other")


def promised(
    prop: Property,
    fs_type: str,
    mount_options: Mapping[str, str],
    held_open: bool = False,
    declared: Collection[Property] = (),
) -> bool:
    """Return whether a target of `fs_type` mounted with `mount_options`, the
    `TargetInfo.mount_options` map of option name to value, promises `prop`, for a
    file that a client holds open while a rename replaces it when `held_open`.

    It reads `PROMISES` for the mount class, then drops what the mount options take
    away, and with `held_open` what `HELD_OPEN` takes. On an `nfs` mount, `nocto`
    drops `close_to_open`, `nolock` and `local_lock=all` drop both lock
    exclusions, and `local_lock=flock` or `local_lock=posix` drops only the
    `flock` or the `fcntl` one. A `lustre` mount keeps both lock exclusions only
    with `flock`, so `localflock`, `noflock`, or no lock option drops them.

    A mount of class `other` promises each property of `declared`, the properties
    that the site profile declares for the job's targets (`JobSpec.promises`),
    because PRISM has no source for what such a filesystem keeps. `declared`
    changes nothing for a mount of another class, whose promises have sources.
    """
    cls = mount_class(fs_type)
    if cls == "other":
        return prop in declared
    drop = _DROPPED_BY.get(cls)
    if held_open and prop in HELD_OPEN.get(cls, frozenset()):
        return False
    return prop in PROMISES[cls] and (drop is None or prop not in drop(mount_options))


def bracket(a: int, b: int, s: int, r: int) -> tuple[int, int, int, int]:
    """Return `(lower, upper, width, try)` in ns for one poll, from four readings of
    the reader's own clock. `a` is read before the collective that precedes the
    publish and `b` after the collective that follows it, so the publish completed
    in [a, b]. `s` and `r` are read before and after the first try that saw the new
    state, so that try took effect in [s, r]. The observation delay then lies in
    [max(0, s - b), r - a], `width` is `upper - lower`, and `try` is `r - s`.
    Raises nothing."""
    lower = max(0, s - b)
    upper = r - a
    return lower, upper, upper - lower, r - s


_DELAY_KEYS = ("delay_lower", "delay_upper", "width", "try")
"""The raw doc's histogram keys, in the order `bracket` returns their values."""


def histogram_record(counts: Mapping[int, int]) -> dict[str, Any]:
    """Return the `log2-linear-32` `HistogramRecord` of bucket `counts`."""
    return {"scheme": "log2-linear-32", "counts": dict(sorted(counts.items()))}


@dataclass
class PollTally:
    """One reader's polls in one phase, as its raw side file holds them.

    A poll is one reader's wait for one publication. `add` counts it, its stale
    tries, whether its first try was stale, and whether it timed out. A poll that
    saw the new state gives one sample to each histogram of `_DELAY_KEYS`, and a
    timed-out poll gives none. `tries` counts every try of every poll, which the
    caller adds, a try that met a fault or that a budget stopped included.
    `window` adds one round's publish window, `faults` holds the storage errors
    the reader met, and `stale_first` describes the first poll whose first try
    missed the new state."""

    polls: int = 0
    first_try_stale: int = 0
    stale_tries: int = 0
    timeouts: int = 0
    tries: int = 0
    counts: dict[str, dict[int, int]] = field(
        default_factory=lambda: {key: {} for key in _DELAY_KEYS}
    )
    windows: dict[int, int] = field(default_factory=dict)
    faults: FaultTally = field(default_factory=FaultTally)
    stale_first: str | None = None

    def add(
        self,
        a: int,
        b: int,
        stale: int,
        fresh: tuple[int, int] | None,
        deadline: int,
        where: str,
    ) -> None:
        """Count one poll, named `where`, around a publication between clock
        readings `a` and `b`. It made `stale` tries that missed the new state,
        then, unless `fresh` is None, one try that saw it between readings
        `fresh = (s, r)`. The poll timed out when `fresh` is None or `s` is at or
        past `deadline`, the rule of `visible_within_timeout`, so a try that
        started in time and returned after the deadline gives a delay sample.
        Raises nothing."""
        self.polls += 1
        self.first_try_stale += stale > 0
        self.stale_tries += stale
        if stale and self.stale_first is None:
            tries = "1 stale try" if stale == 1 else f"{stale} stale tries"
            seen = "not seen by the deadline"
            if fresh is not None and fresh[0] < deadline:
                seen = f"seen at most {format_duration(fresh[1] - a)} after the publish"
            self.stale_first = f"{where}: {tries}, {seen}"
        if fresh is None or fresh[0] >= deadline:
            self.timeouts += 1
            return
        for key, ns in zip(_DELAY_KEYS, bracket(a, b, *fresh)):
            bucket = bucket_of(ns, SCHEME_BITS)
            self.counts[key][bucket] = self.counts[key].get(bucket, 0) + 1

    def window(self, a: int, b: int) -> None:
        """Add one round's publish window `b - a` in ns, the clock readings around
        the collectives that bracket the writer's publish. Raises nothing."""
        bucket = bucket_of(b - a, SCHEME_BITS)
        self.windows[bucket] = self.windows.get(bucket, 0) + 1

    def doc(self, witness: Mapping[str, Mapping[str, str]]) -> dict[str, Any]:
        """Return the raw doc: the five counts, the `FaultTally.doc` fields, each
        histogram of `_DELAY_KEYS` and `publish_window` as a `log2-linear-32`
        `HistogramRecord`, `witness`, the first violation of each check the
        reader saw as `{"kind", "text"}`, and `stale_first` when a poll's first
        try was stale."""
        doc: dict[str, Any] = {
            "polls": self.polls,
            "first_try_stale": self.first_try_stale,
            "stale_tries": self.stale_tries,
            "timeouts": self.timeouts,
            "tries": self.tries,
            **self.faults.doc(),
        }
        for key, counts in [*self.counts.items(), ("publish_window", self.windows)]:
            doc[key] = histogram_record(counts)
        doc["witness"] = dict(witness)
        if self.stale_first is not None:
            doc["stale_first"] = self.stale_first
        return doc


STALE_RANKS = {"p50": Fraction(1, 2), "p99": Fraction(99, 100), "max": Fraction(1)}
"""The delay quantiles of a `StaleRead` and of the `SegmentOutcome` of
`swarm.eventlog`."""


def stale_read(docs: Sequence[Mapping[str, Any]], method: str) -> StaleRead:
    """Return the `StaleRead` of one phase from every reader's `PollTally.doc` of
    it, in rank order, whose readers looked by `method`. The delays rank every
    poll with the timed-out ones last, `pollers` counts the readers that made a
    try, and `witness` is the first reader's `stale_first`. `missed_by_p99_ns`
    ranks the pooled `missed_by` over the seen polls, and it and `lost_wakeups`
    are None when a doc lacks the key, as a `swarm.board` doc does. Raises
    nothing."""
    polls = sum(d["polls"] for d in docs)
    stale = sum(d["first_try_stale"] for d in docs)
    upper = pool_histograms(
        {int(b): n for b, n in d["delay_upper"]["counts"].items()} for d in docs
    )
    delays, censored = censored_quantiles(upper, polls, STALE_RANKS)
    tries = sorted(d["tries"] for d in docs if d["tries"])
    missed_by_p99 = None
    if all("missed_by" in d for d in docs):
        missed = pool_histograms(
            {int(b): n for b, n in d["missed_by"]["counts"].items()} for d in docs
        )
        bounds = histogram_quantile(missed, Fraction(99, 100))
        missed_by_p99 = None if bounds is None else bounds[1]
    lost = None
    if all("lost_wakeups" in d for d in docs):
        lost = sum(d["lost_wakeups"] for d in docs)
    return StaleRead(
        method=method,
        polls=polls,
        first_try_stale=stale,
        first_try_stale_share=stale / polls if polls else None,
        timeouts=sum(d["timeouts"] for d in docs),
        delay_p50_ns=delays["p50"],
        delay_p99_ns=delays["p99"],
        delay_max_ns=delays["max"],
        delay_censored=censored,
        pollers=len(tries),
        poller_spread=(
            tries[-1] / sorted_lower_median(tries) if len(tries) > 1 else None
        ),
        witness=next((d["stale_first"] for d in docs if "stale_first" in d), None),
        missed_by_p99_ns=missed_by_p99,
        lost_wakeups=lost,
    )


def merge_poll_docs(docs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return one raw doc for the docs of one rank's pollers, in poller order:
    each count and histogram summed, `faults` summed by key, and of `stale_first`
    and each entry of `witness` and `fault_first`, the first poller's that has
    one. Raises nothing."""
    merged: dict[str, Any] = {}
    for key in dict.fromkeys(key for doc in docs for key in doc):
        values = [doc[key] for doc in docs if key in doc]
        if key == "faults":
            merged[key] = met_faults(docs)
        elif key == "stale_first":
            merged[key] = values[0]
        elif key in ("witness", "fault_first"):
            firsts: dict[str, Any] = {}
            for value in values:
                for name, first in value.items():
                    firsts.setdefault(name, first)
            merged[key] = firsts
        elif isinstance(values[0], dict):
            merged[key] = histogram_record(
                pool_histograms(
                    {int(b): n for b, n in value["counts"].items()} for value in values
                )
            )
        else:
            merged[key] = sum(values)
    return merged


def _store_faults(store: Store, stage: str, prop: Property) -> FaultTally:
    """Return, as a `FaultTally`, the storage errors that the checks of `prop` in
    `stage` counted on the rank of `store`, in its process and in its worker
    processes, whose frames bring their findings to `store`: each `unjudged` and
    `fault` finding of the rank's own, counted by key, with the first words that
    the store recorded of each key, in the order it first recorded the keys."""
    tally = FaultTally()
    for rank, *key, n, first in store.doc():
        found = Finding(*key)
        if (
            rank is None
            and (found.stage, found.prop) == (stage, prop)
            and found.kind in ("unjudged", "fault")
        ):
            tally.counts[found.detail] = tally.counts.get(found.detail, 0) + n
            tally.firsts.setdefault(found.detail, first)
    return tally


def nodes_error(
    pairing: Pairing,
    nodes: tuple[int, int] | None,
    knob: Literal["pairing", "placement"],
) -> str | None:
    """Return the message naming `knob` when `cross_node` runs on 1 node of
    `nodes`, else None."""
    if pairing == "cross_node" and nodes is not None and nodes[0] == 1:
        return (
            f"{knob}=cross_node needs at least 2 nodes, the job has 1; "
            f"set {knob}=same_node"
        )
    return None


def _pairs_error(
    name: str, pairing: Pairing, world_size: int, nodes: tuple[int, int] | None
) -> str | None:
    """Return why the ranks of scenario `name` cannot pair by `pairing`: an odd
    `world_size`, `cross_node` on 1 node, or `same_node` on an odd number of ranks
    per node. None when they can."""
    if world_size % 2:
        return (
            f"{name} needs an even world size, got {world_size}; "
            "launch an even number of ranks, at least 2"
        )
    if msg := nodes_error(pairing, nodes, "pairing"):
        return msg
    if pairing == "same_node" and nodes is not None and nodes[1] % 2:
        return (
            f"pairing=same_node needs an even local world size, got {nodes[1]}; "
            "launch an even number of ranks per node"
        )
    return None


def partner_of(i: int, n: int, pairing: Pairing) -> int:
    """Return the member that member `i` of `n`, an even count, pairs with: under
    `cross_node`, i below `n // 2` pairs with `i + n // 2`, and under `same_node`,
    `2j` with `2j + 1`."""
    if pairing == "cross_node":
        half = n // 2
        return i + half if i < half else i - half
    return i + 1 if i % 2 == 0 else i - 1


def partner(rank: RankContext, pairing: Pairing) -> int:
    """Return the rank that `rank` pairs with by `partner_of`, for ranks that
    `_pairs_error` accepts. The lower rank of a pair is its initiator.

    Under `cross_node` the partner is on another node whenever the job has 2 or
    more, because ranks sit on nodes in blocks.
    """
    return partner_of(rank.rank, rank.world_size, pairing)


def node_of(rank: int, local_world_size: int) -> int:
    """Return the node that `rank` runs on, since ranks sit on nodes in blocks of
    `local_world_size`."""
    return rank // local_world_size


def _label(w: int, procs: int) -> str:
    """Name process `w` of a job whose ranks each run `procs` processes, numbered
    by rank and then by process, as `rank 3`, or as `rank 1 proc 1` when `procs`
    is above 1."""
    return f"rank {w}" if procs == 1 else f"rank {w // procs} proc {w % procs}"


def cross_readers(
    writer: int, readers: Iterable[int], local_world_size: int, placement: Pairing
) -> list[int]:
    """Return the `readers` that judge `writer`'s output: every one under
    `same_node`, and those on another node than `writer` under `cross_node`."""
    if placement == "same_node":
        return list(readers)
    node = node_of(writer, local_world_size)
    return [r for r in readers if node_of(r, local_world_size) != node]


def roles_error(
    writers: Sequence[int],
    readers: Sequence[int],
    nodes: tuple[int, int] | None,
    placement: Pairing,
    roles: tuple[str, str],
) -> str | None:
    """Return why the ranks `writers` cannot each have a `cross_readers` among the
    ranks `readers`: `cross_node` on 1 node, or a writer, named by `roles[0]`, with
    no reader, named by `roles[1]`, on another node. None when they can, and
    `readers` must not be empty."""
    if msg := nodes_error(placement, nodes, "placement"):
        return msg
    if nodes is None:
        return None
    for w in writers:
        if not cross_readers(w, readers, nodes[1], placement):
            return f"{roles[0]} {w} has no {roles[1]} on another node"
    return None


def more_ranks_error(name: str, knob: str, count: int, world_size: int) -> str | None:
    """Return the message of scenario `name` when `world_size` is not above `count`,
    the value of its role param `knob`, else None."""
    if count < world_size:
        return None
    return (
        f"{name} needs more ranks than {knob}, got {world_size} and {count}; "
        f"launch at least {count + 1} ranks or lower {knob}"
    )


def judging_readers(
    rank: RankContext,
    writers: Sequence[int],
    readers: Sequence[int],
    placement: Pairing,
) -> list[list[int]]:
    """Return the `cross_readers` among `readers` of each rank in `writers`, in
    `writers` order, for a layout `roles_error` accepts."""
    lws = rank.local_world_size
    return [cross_readers(w, readers, lws, placement) for w in writers]


def check_world(rank: RankContext, params: ParamsBase) -> None:
    """Raise `ContextConflict` (kind `context_conflict`, exit 2) with
    `params.world_error` of `rank`'s world size, node count, and local world size,
    when it is not None. Each `coord.*` and `swarm.*` setup with a rank rule calls
    it first."""
    layout = (rank.num_nodes, rank.local_world_size)
    if msg := params.world_error(rank.world_size, layout):
        raise ContextConflict(msg)


_NFS_AC_MAX_S = 60
"""nfs(5): `acregmax` and `acdirmax` default to 60 s."""


def attr_cache_s(fs_type: str, options: Mapping[str, str]) -> int | None:
    """Return the longest time in seconds that an `nfs` mount of `fs_type` with
    `options`, the `TargetInfo.mount_options` map, keeps the attributes of a file
    or a directory in its cache, the larger of `acregmax` and `acdirmax`, or None
    for a mount of another class. nfs(5): `noac` makes both 0, `actimeo` sets
    both, and each defaults to 60. Mountinfo shows an attribute cache time only
    when it is not its default, so a time it leaves out is 60."""
    if mount_class(fs_type) != "nfs":
        return None
    if "noac" in options:
        return 0

    def seconds(name: str) -> int:
        value = options.get(name, options.get("actimeo", ""))
        return int(value) if value.isdigit() else _NFS_AC_MAX_S

    return max(seconds("acregmax"), seconds("acdirmax"))


def check_wait_timeout(mounts: Sequence[Mount], timeout_s: float, name: str) -> None:
    """Raise `ContextConflict` (kind `context_conflict`, exit 2) when one of `mounts`,
    each distinct mount of the job, is `nfs` and `timeout_s`, the time between two
    readings of a `StallWatch`, does not exceed the largest `attr_cache_s` of them. The
    client can answer both `stat` calls from its attribute cache, so they could return
    the same inode and ctime while peers change the file, and the rank would give up on
    a lock that is changing hands. Every rank decides alike, from each distinct mount of
    the job."""
    times = [c for fs, o in mounts if (c := attr_cache_s(fs, o)) is not None]
    cached = max(times, default=None)
    if cached is not None and timeout_s <= cached:
        raise ContextConflict(
            f"{name} needs timeout_s above the {cached} s that an nfs mount of the "
            f"job keeps attributes in its cache (acregmax, acdirmax), got "
            f"{timeout_s:g}"
        )


def check_shared_mounts(rank: RankContext, mounts: Sequence[Mount], name: str) -> None:
    """Raise `ContextConflict` (kind `context_conflict`, exit 2) when the job of
    `rank` spans more than one node and one of `mounts`, each distinct mount of the
    job's target, has a type in `LOCAL_FS`, which no two nodes share. Every rank decides
    alike."""
    local = next((fs for fs, _ in mounts if fs in LOCAL_FS), None)
    if rank.num_nodes > 1 and local is not None:
        raise ContextConflict(
            f"{name} needs a target every node shares, {local} is node-local"
        )


def renamed_while_open(
    classes: Collection[MountClass],
    writers: Sequence[int],
    judges: Sequence[Sequence[int]],
    rank: RankContext,
    writer_holds: bool = False,
) -> bool:
    """Return whether `classes`, the `mount_class` of every rank's mount, hold
    `nfs`, the job of `rank` spans more than one node, and a rank of `writers`
    either holds its target open across its renames, as `writer_holds` says, or
    has a reader on its own node in `judges`, the `judging_readers` of the job in
    `writers` order. That reader can hold the target open while the writer renames
    over it, and a reader on another node can then find the name missing
    (inferred, docs/posix-semantics.md), so such a run promises no `atomic_replace`."""
    lws = rank.local_world_size
    shares_node = any(
        node_of(r, lws) == node_of(w, lws)
        for w, rs in zip(writers, judges, strict=True)
        for r in rs
    )
    return "nfs" in classes and rank.num_nodes > 1 and (writer_holds or shares_node)


def held_rename_unpromised(ctx: RunContext) -> bool:
    """Return whether the run of `ctx` lacks `atomic_replace` though the promise
    table gives it to every rank's mount, so the scenario's `unpromised` took it,
    as `coord.replace` and `swarm.board` do only where `renamed_while_open` holds."""
    return "atomic_replace" not in ctx.promises and all(
        promised("atomic_replace", fs, options, declared=ctx.declared)
        for fs, options in ctx.mounts
    )


def same_size_unpromised(classes: Collection[MountClass]) -> frozenset[Property]:
    """Return what `classes`, the `mount_class` of every rank's mount, do not promise
    for a file that a writer rewrites in place at the same size, which is
    `close_to_open` when they hold `nfs`. Close-to-open compares a file's attributes
    at open (nfs(5)), and a rewrite that keeps the size within one change-attribute
    tick leaves them equal (inferred)."""
    return frozenset({"close_to_open"}) if "nfs" in classes else frozenset()


@dataclass(frozen=True)
class _Pair:
    """This rank's pair. `dir` is `<workdir>/pair<i>` for the pair's index i,
    `label` is `<initiator>-<other>`, and only the initiator writes in `dir`."""

    dir: Path
    label: str
    initiator: bool

    @classmethod
    def of(cls, ctx: RunContext, pairing: Pairing) -> _Pair:
        low, high = sorted((ctx.rank.rank, partner(ctx.rank, pairing)))
        index = low if pairing == "cross_node" else low // 2
        return cls(ctx.workdir / f"pair{index}", f"{low}-{high}", low == ctx.rank.rank)

    def remove(self) -> None:
        """Remove `dir` and the files in it on the initiator, if setup made it."""
        if self.initiator:
            with suppress(FileNotFoundError):
                shutil.rmtree(self.dir)


def _create(path: Path, content: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with closing_on_error(fd):
        write_full(fd, memoryview(content))
    close_named(fd, path)


def _stamped_round(k: int, size: int) -> bytes:
    """Return round k's data file, `size` bytes: k as 8 little-endian bytes, the
    seeded stream of k, and k again."""
    body = AlignedBuffer(size - 16)
    body.fill_seeded(k, 0)
    stamp = k.to_bytes(8, "little")
    return stamp + bytes(body.view) + stamp


_STOP = 2**64 - 1
"""What a pingpong rank writes into the file its peer polls to end the pair's
exchange, above every round."""


def _store_round(path: str, k: int) -> None:
    """Write round k as the 8 bytes of the pingpong file `path` by `pwrite_full`.
    Raises the `OSError` of the `open` unmapped, and `IoError` (kind `io_error`,
    exit 4) naming the call when a `pwrite` fails or moves 0 bytes, with a close
    that failed after it in its notes, or naming a close that failed alone."""
    fd = os.open(path, os.O_WRONLY)
    with closing_on_error(fd):
        _, fault = pwrite_full(fd, k.to_bytes(8, "little"), 0, path)
        if fault is not None:
            raise IoError(fault.text)
    close_named(fd, path)


def _timed_poll(
    probe: Callable[[], bool | Fault],
    deadline: int,
    clock: Clock,
    met: Callable[[Fault], None],
    wait: Callable[[int | None], None] | None = None,
) -> tuple[int, int, tuple[int, int] | None, bool, int]:
    """Call `probe` until it returns True, and return how many calls returned
    False, how many returned a `Fault`, the clock readings before and after the
    call that returned True, whether a read decided the poll, and the clock
    reading before the first call. A call that returns a `Fault` passes it to
    `met`, and the poll goes on, so a later call may still return True. The
    readings are None when a call that started at or past `deadline` returned
    False, so the condition was still false at `deadline`, or a `Fault`, which
    leaves the condition at `deadline` unknown and the poll undecided. A call
    that returns True after `deadline` gives its readings, and the caller judges
    it by its start. `wait`, when given, runs before
    each call. It gets None before the first call and the clock reading taken
    before the first call after that. The deadline never cuts a wait short."""
    stale = faulted = 0
    first: int | None = None
    while True:
        if wait is not None:
            wait(first)
        s = clock.now_ns()
        first = s if first is None else first
        got = probe()
        if isinstance(got, Fault):
            met(got)
            faulted += 1
            if s >= deadline:
                return stale, faulted, None, False, first
            continue
        if got:
            return stale, faulted, (s, clock.now_ns()), True, first
        stale += 1
        if s >= deadline:
            return stale, faulted, None, True, first


def _read_mark(path: str) -> tuple[bytes | Fault, Fault | None]:
    """Return the bytes of the pingpong file `path`, which always holds 8, through
    a fresh fd by `read_and_close` and `pread_at` of up to 9 until 8 are read, one
    `pread` on a file of 8 bytes, or the `Fault` of the `open` or `pread` that
    failed, and the `Fault` of a close that failed, or None."""
    return read_and_close(path, lambda fd: pread_at(fd, 9, 0, path, enough=8))


def _await_round(
    path: str,
    k: int,
    timeout_ns: int,
    clock: Clock,
    met: Callable[[Fault], None],
    wrong: Callable[[str], None],
    floor: Floor,
) -> int | Fault | None:
    """Reopen `path` until it holds round `k` or later, and return what it held, or
    None when a try that started `timeout_ns` or more after the wait began finds an
    earlier round, as `_timed_poll` judges it. A try that finds round `k` after
    the deadline counts as a success. A try whose open or read meets a storage
    error passes its `Fault` to `met` and the wait goes on. When the try that
    started at or past the deadline met one, the wait returns that `Fault`, since
    no read showed the round missing. A close that fails after a read leaves the
    read judged as any other, and the wait passes its `Fault` to `met` once it
    ends, also when a later try raises, after those of every open and read, so
    each read's fault leads the close of its own try. The peer writes only 8
    bytes, of round `k` or `_STOP`,
    so a read of other than 8 bytes, or of a round above `k` other than `_STOP`,
    is a torn read. A read of a round below `floor`, the highest round other than
    `_STOP` that this rank read of `path`, is a stale read, which leaves `floor`
    as it is. The wait passes the text of its first torn or stale read, naming
    `path`, to `wrong`. A try that read fewer than 8 bytes, such a round, or a
    stale round goes on as after an earlier round, and one that read more uses
    its first 8."""
    held: int | Fault = 0
    reported = False
    closes: list[Fault] = []

    def probe() -> bool | Fault:
        nonlocal held, reported
        got, shut = _read_mark(path)
        if shut is not None:
            closes.append(shut)
        if isinstance(got, Fault):
            held = got
            return got
        value = int.from_bytes(got[:8], "little")
        unusable = len(got) < 8 or (value > k and value != _STOP)
        if (unusable or len(got) != 8) and not reported:
            reported = True
            text = f"held {value}" if len(got) == 8 else f"read {len(got)} of 8 bytes"
            wrong(f"{Path(path).name} {text} at {path}")
        if unusable:
            return False
        if value != _STOP and (low := floor.see(value)) is not None:
            if not reported:
                reported = True
                wrong(f"{Path(path).name} held {value} after it held {low} at {path}")
            return False
        held = value
        return value >= k

    try:
        _, _, fresh, decided, _ = _timed_poll(
            probe, clock.now_ns() + timeout_ns, clock, met
        )
    finally:
        for shut in closes:
            met(shut)
    return held if fresh is not None or not decided else None


def _misread(
    payload_size: int, k: int, read: tuple[int, int, int, int, bool]
) -> str | None:
    """Return how `read`, a read of `data` as `PingPongScenario._seen` gives it,
    missed round k, or None when it holds the round whole."""
    _, got, head, tail, body_ok = read
    if got != payload_size:
        return f"read {got} of {payload_size} bytes"
    if head != k or tail != k:
        return f"data stamped {head} and {tail}"
    if not body_ok:
        return f"data stamped {k} and {k}, body is not round {k}'s"
    return None


def _final_ack(k: int, mark: bytes) -> str | None:
    """Return how `mark`, what a read of `ack` returned, missed round k, which the
    file holds as 8 bytes, or None when it holds round k."""
    if len(mark) != 8:
        return f"read {len(mark)} of 8 bytes"
    held = int.from_bytes(mark, "little")
    return None if held == k else f"held {held}"


class PingPongParams(ParamsBase):
    """The params of `coord.pingpong`."""

    rounds: PositiveInt = 200
    """Rounds each pair runs, one initiator op each, a cap when `duration_s` is set."""
    duration_s: PositiveSeconds | None = None
    """Seconds after which each initiator stops starting rounds, the stonewall, and
    its partner stops with it. Null, the default, runs every round, since setup
    makes every round's data and holds it in memory."""
    payload_size: Annotated[ByteCount, Field(ge=64)] = 65536
    """Bytes in the data file, such as `64KiB`, at least 64."""
    durability: Literal["close", "fsync"] = "close"
    """What ends the initiator's data write: `close`, or `fsync` then close."""
    timeout_s: PositiveSeconds = 30.0
    """Seconds a rank waits for its peer. The first wait past it ends the pair's
    exchange, and that round counts as timed out."""
    pairing: Pairing = "cross_node"
    """`cross_node` pairs r with `r + world_size // 2`, `same_node` 2i with 2i + 1."""

    def world_error(self, world_size: int, nodes: tuple[int, int] | None) -> str | None:
        return _pairs_error("coord.pingpong", self.pairing, world_size, nodes)


class PingPongScenario:
    """Check close-to-open between pairs of ranks.

    Ranks pair up by `pairing`, each pair in `pair<i>/` with the files `data`, `flag`,
    `ack`, and `ready`. In the phase `pingpong` the initiator's op rewrites `data` in
    place, applies `durability`, writes the round into `flag`, and polls `ack` until it
    holds the round. The partner records no ops. It polls `flag`, reads `data` into its
    buffer for the round, writes the round into `ack`, and then into `ready`. The
    property is `close_to_open`. A short, stale, or torn read of `data`, a poll that
    finds a round its peer never wrote or a round below one this rank already read
    of the file, and a change to `data` or `ack` after the phase are violations.
    The first wait past `timeout_s` ends the pair and counts in
    `timed_out`. A promised violation fails the run with `verify_mismatch` (exit 4), and
    a promised check with only timeouts with `scenario_error` (exit 4). A storage error
    of a read fails the run with `io_error` in the phase and `scenario_error` in verify
    (exit 4).

    See the benchmark page.
    """

    name: ClassVar[str] = "coord.pingpong"
    version: ClassVar[int] = 14
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one initiator round, from the data write to the partner's ack",
        synchronized=False,
        param_scale={"rounds": "per_rank", "payload_size": "per_rank"},
    )
    Params = PingPongParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self._pair: _Pair | None = None
        self._rounds: list[memoryview] = []
        self._got: list[tuple[int, int]] = []
        self._acked: list[int] = []
        self._timed_out: list[int] = []
        self._torn: dict[int, str] = {}
        self._unread: dict[int, tuple[str, str, Fault, Sequence[Fault]]] = {}
        self._faults = FaultTally()
        self._finished = True
        self._last_read = 0
        self._where = ""

    def phases(self, params: PingPongParams) -> list[PhaseSpec]:
        # Only initiators record ops.
        return _phase("pingpong", params.rounds, params.duration_s, ops_vary=True)

    @staticmethod
    def unpromised(
        params: PingPongParams,
        rank: RankContext,
        mounts: Sequence[Mount],
        promises: frozenset[Property],
    ) -> frozenset[Property]:
        """Return what `same_size_unpromised` gives for the mount class of each of
        `mounts`, each distinct mount of the job, since each round rewrites `data`,
        `flag`, `ack`, and `ready` in place at the same size."""
        return same_size_unpromised({mount_class(fs) for fs, _ in mounts})

    def setup(self, ctx: RunContext, params: PingPongParams) -> None:
        check_world(ctx.rank, params)
        check_shared_mounts(ctx.rank, ctx.mounts, self.name)
        ctx.record_data(IoMode.BUFFERED, Durability(params.durability), None)
        self._pair = pair = _Pair.of(ctx, params.pairing)
        role = "initiator" if pair.initiator else "partner"
        self._where = f"{role} r{ctx.rank.rank} {pair.dir.name}"
        polled = ("ack", "ready") if pair.initiator else ("flag", "data")
        ctx.read_set("pingpong", [pair.dir / name for name in polled])
        ctx.read_set("verify", [pair.dir / ("ack" if pair.initiator else "data")])
        size = params.payload_size
        if pair.initiator:
            os.mkdir(pair.dir)
            _create(pair.dir / "data", bytes(size))
            for name in ("flag", "ack", "ready"):
                _create(pair.dir / name, bytes(8))
            self._rounds = [
                memoryview(_stamped_round(k, size)) for k in range(1, params.rounds + 1)
            ]
        else:
            # One byte longer than the file, so a read that fills the buffer found
            # trailing bytes.
            self._rounds = [
                memoryview(bytearray(size + 1)) for _ in range(params.rounds)
            ]

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: PingPongParams, rec: Recorder
    ) -> None:
        assert self._pair is not None
        data, flag, ack, ready = (
            str(self._pair.dir / n) for n in ("data", "flag", "ack", "ready")
        )
        timeout_ns = round(params.timeout_s * 10**9)
        durability = Durability(params.durability)
        peer_polls = [flag] if self._pair.initiator else [ack, ready]
        judged = ctx.check(phase.name, "close_to_open", unit="rounds")
        flag_floor, ack_floor, ready_floor = Floor(), Floor(), Floor()

        def met(name: str, k: int) -> Callable[[Fault], None]:
            """Return what counts a storage error of a try at file `name` in round
            k, in `_faults` and as a fault of the check."""

            def count(fault: Fault) -> None:
                where = f"{self._where}/{name} round {k}"
                self._faults.add(where, fault)
                judged.met(fault, where)

            return count

        def unread(
            name: str, k: int, fault: Fault, closes: Sequence[Fault] = ()
        ) -> None:
            """Count `fault`, which ended this rank's wait or read of `name` in
            round k, then `closes`, the closes that failed in that wait or after
            that read, in `_faults`, and keep them, which leaves the round
            unread, so `_judge_rounds` counts the closes after the fault."""
            where = f"{self._where}/{name} round {k}"
            for each in (fault, *closes):
                self._faults.add(where, each)
            self._unread.setdefault(k, (where, name, fault, closes))

        def settled(
            name: str, k: int, held: int | Fault | None, tries: list[Fault]
        ) -> None:
            """Count `tries`, the storage errors of a wait for round k at file
            `name` that found `held`, those of its opens and reads before those of
            its closes, as `_await_round` gives them: the last that is not a close
            as the one that left the round unread when the wait ended on it, with
            the closes after it, and the others with `met`, so each read's fault
            leads the close of its own try. A wait that raised found no `held`,
            so every fault it met counts with `met`."""
            reads = [fault for fault in tries if fault.syscall != "close"]
            closes = [fault for fault in tries if fault.syscall == "close"]
            ended = reads.pop() if isinstance(held, Fault) else None
            for fault in reads:
                met(name, k)(fault)
            if ended is not None:
                unread(name, k, ended, closes)
                return
            for fault in closes:
                met(name, k)(fault)

        def torn(k: int) -> Callable[[str], None]:
            """Return what keeps the first torn read of this rank's waits in round
            k, which `_judge_rounds` judges."""

            def keep(text: str) -> None:
                self._torn.setdefault(k, text)

            return keep

        def wait(path: str, name: str, k: int, floor: Floor) -> int | Fault | None:
            """Wait outside any op for round k at `path`, the file `name`, and
            count the wait's storage errors, also when a try raises."""
            tries: list[Fault] = []
            held: int | Fault | None = 0
            try:
                held = _await_round(
                    path, k, timeout_ns, ctx.clock, tries.append, torn(k), floor
                )
            finally:
                settled(name, k, held, tries)
            return held

        def go_on(held: int | Fault | None, k: int) -> bool:
            """Return whether the exchange goes on after a wait for round k found
            `held`. A timeout ends it, counting round k as timed out, and a wait
            whose last try met a storage error ends it, each writing `_STOP` for
            the peer and leaving the exchange unfinished. A `_STOP` from the peer
            ends it too."""
            if held is None:
                self._timed_out.append(k)
            elif not isinstance(held, Fault):
                return held != _STOP
            self._finished = False
            for path in peer_polls:
                _store_round(path, _STOP)
            return False

        rounds = (
            op_range(phase.iterations, phase, ctx)
            if self._pair.initiator
            else range(phase.iterations)
        )
        # Queued before the rounds, so a round that raises leaves the rounds
        # before it judged and the raw doc kept.
        judge = functools.partial(self._judge_rounds, judged, params)
        if self._pair.initiator:
            ctx.defer_call(judge)
        else:
            # Run once every rank's window has closed, since it hashes the reads.
            ctx.defer_next(judge)
        ctx.defer_call(lambda: ctx.keep_raw("pingpong", self._faults.doc()))
        try:
            for i in rounds:
                k = i + 1
                if self._pair.initiator:
                    if k > 1 and not go_on(
                        wait(ready, "ready", k - 1, ready_floor), k - 1
                    ):
                        break
                    faults: list[Fault] = []
                    acked: int | Fault | None = 0
                    try:
                        with rec.op(params.payload_size) as op:
                            fd = os.open(data, os.O_WRONLY)
                            with closing_on_error(fd):
                                write_full(fd, self._rounds[i])
                            apply_durability(fd, durability, data)
                            _store_round(flag, k)
                            acked = _await_round(
                                ack,
                                k,
                                timeout_ns,
                                ctx.clock,
                                faults.append,
                                torn(k),
                                ack_floor,
                            )
                            if faults:
                                op.fail(faults[0].errno)
                            elif acked != k:
                                op.discard()
                    finally:
                        settled("ack", k, acked, faults)
                    if acked == k:
                        self._acked.append(k)
                    if not go_on(acked, k):
                        break
                else:
                    if not go_on(wait(flag, "flag", k, flag_floor), k):
                        break
                    self._last_read = k
                    got, shut = read_into_and_close(data, self._rounds[i])
                    shut_faults = () if shut is None else (shut,)
                    # Kept before the ack, so an ack write that raises leaves this
                    # read to `_judge_rounds`.
                    if isinstance(got, Fault):
                        unread("data", k, got, shut_faults)
                    else:
                        self._got.append((k, got))
                        for fault in shut_faults:
                            met("data", k)(fault)
                    _store_round(ack, k)
                    _store_round(ready, k)
        except Exception:
            # Release the peer, or it would wait out timeout_s while this rank
            # waits at the end of the phase, and the runner would report a lost
            # rank instead of this error.
            for path in peer_polls:
                with suppress(OSError, IoError):
                    _store_round(path, _STOP)
            raise
        if self._pair.initiator:
            ctx.defer_call(functools.partial(_store_round, flag, _STOP))

    def _judge_rounds(self, judged: PropertyCheck, params: PingPongParams) -> None:
        """Judge `close_to_open` once for each round this rank read or waited for,
        with `judged`, the phase's check, each round before the next one's data
        read is hashed: a round whose data read missed it, else whose wait read
        a torn or stale mark, is a violation named by that read, a round whose
        wait or read a storage error ended is unread, unless the bytes that read
        returned before the error already miss the round, a violation named by
        them, a round whose wait timed out counts as late, and any other holds. A
        violation in a round that a storage error also ended counts that error
        next, as a fault of the check. The closes that failed in the wait or
        after the read that a storage error ended count next, as faults of the check."""
        assert self._pair is not None
        size = params.payload_size

        def prefix(name: str, k: int, where: str, held: bytes) -> str | None:
            if name == "data":
                if not _stamped_round(k, size).startswith(held):
                    return (
                        f"{where}: flag {k}, data read {len(held)} bytes "
                        f"that are not round {k}'s"
                    )
            elif int.from_bytes(held, "little") > k and held != b"\xff" * len(held):
                return (
                    f"{where}: {name} read {len(held)} of 8 bytes of a round above {k}"
                )
            return None

        got = dict(self._got)
        rounds = {*got, *self._acked, *self._torn, *self._timed_out, *self._unread}
        for k in sorted(rounds):
            where = f"pair {self._pair.label} round {k}"
            text = (
                _misread(size, k, self._seen(params, k, got[k])) if k in got else None
            )
            words = self._torn.get(k) if text is None else f"flag {k}, {text}"
            unread = self._unread.get(k)
            if words is not None:
                judged.read(f"{where}: {words}", _found)
                if unread is not None:
                    at, _, fault, _ = unread
                    judged.met(fault, at)
            elif unread is not None:
                at, name, fault, _ = unread
                judged.read(fault, _found, at, prefix=partial(prefix, name, k, where))
            else:
                judged.read(None, _found)
                if k in self._timed_out:
                    judged.late(f"{where}: timed out")
            if unread is not None:
                at, _, _, closes = unread
                for close in closes:
                    judged.met(close, at)

    def exchange(self, ctx: VerifyContext, params: PingPongParams) -> Json:
        """Return this rank's pair label, whether its exchange finished, and the last
        round its partner read, 0 on the initiator, so each rank learns before
        its final read whether its pair finished."""
        assert self._pair is not None
        return [self._pair.label, self._finished, self._last_read]

    def verify(self, ctx: VerifyContext, params: PingPongParams) -> None:
        """Once both ranks of the pair finished their exchange, as their shares
        say, read the pair's file again by path and judge it as `close_to_open`:
        the initiator's `ack` and the partner's `data`, when it read a round, must
        hold the pair's last round."""
        assert self._pair is not None
        pair = self._pair
        both = [s for s in ctx.shared if s is not None and s[0] == pair.label]
        if len(both) != 2 or not all(finished for _, finished, _ in both):
            return
        k = max(last for _, _, last in both)
        name = "ack" if pair.initiator else "data"
        if not pair.initiator and k == 0:
            return
        path = pair.dir / name
        where = f"{self._where}/{name} final read"
        initiator, partner = pair.label.split("-")
        who = f"initiator r{initiator}" if pair.initiator else f"partner r{partner}"
        about = f"pair {pair.label} final read of {path} by {who} for round {k}: "
        judged = ctx.check("verify", "close_to_open")

        def missed(text: str | None) -> str | None:
            return None if text is None else about + text

        if pair.initiator:
            mark, shut = _read_mark(str(path))
            judged.read(
                mark,
                lambda got: missed(_final_ack(k, got)),
                where,
                prefix=lambda held: (
                    None
                    if k.to_bytes(8, "little").startswith(held)
                    else missed(f"read {len(held)} bytes that are not round {k}'s")
                ),
            )
            judged.met(shut, where)
            return
        # Into the buffer of round k, whose phase read was judged already.
        size, buf = params.payload_size, self._rounds[k - 1]
        read, shut = read_into_and_close(path, buf)
        judged.read(
            read,
            lambda got: missed(_misread(size, k, self._seen(params, k, got))),
            where,
            prefix=lambda held: (
                None
                if _stamped_round(k, size).startswith(held)
                else missed(f"read {len(held)} bytes that are not round {k}'s")
            ),
        )
        judged.met(shut, where)

    def _seen(
        self, params: PingPongParams, k: int, got: int
    ) -> tuple[int, int, int, int, bool]:
        """Return what the partner's read of round k, `got` bytes, showed: the
        round, the bytes read, the head and tail stamps, and whether the body is
        round k's seeded payload."""
        size = params.payload_size
        view = self._rounds[k - 1]
        head = int.from_bytes(view[:8], "little")
        tail = int.from_bytes(view[size - 8 : size], "little")
        want = blake2b(_stamped_round(k, size)[8:-8]).digest()
        return k, got, head, tail, blake2b(view[8 : size - 8]).digest() == want

    def teardown(self, ctx: RunContext, params: PingPongParams) -> None:
        if self._pair is not None:
            self._pair.remove()


VisibilityEvent = Literal["create", "delete", "touch", "nested_create"]
VisibilityLayout = Literal["cross_node", "same_node", "fan_out", "fan_in"]


def _paired(layout: VisibilityLayout) -> TypeGuard[Pairing]:
    """Return whether `layout` pairs ranks, each pair in its own directory, rather
    than sharing one directory, `hub/`, as `fan_out` and `fan_in` do."""
    return layout == "cross_node" or layout == "same_node"


def visibility_roles(
    pairing: VisibilityLayout, world_size: int, local_world_size: int
) -> tuple[list[int], list[int]]:
    """Return the initiators and the partners of a `coord.visibility` job of
    `world_size` ranks in blocks of `local_world_size` per node, the ranks that
    change files and those that poll for the changes. Under `cross_node` and
    `same_node` the lower rank of each pair by `partner_of` is its initiator.
    Under `fan_out` rank 0 is the one initiator, and the partners are the ranks on
    other nodes than rank 0, or every other rank when the job has one node.
    `fan_in` swaps the two roles. A rank in neither list is idle."""
    if _paired(pairing):
        partners = [partner_of(i, world_size, pairing) for i in range(world_size)]
        return (
            [i for i, j in enumerate(partners) if i < j],
            [i for i, j in enumerate(partners) if i > j],
        )
    first = local_world_size if world_size > local_world_size else 1
    others = list(range(first, world_size))
    return ([0], others) if pairing == "fan_out" else (others, [0])


class VisibilityParams(ParamsBase):
    """The params of `coord.visibility`."""

    added_at_defaults: ClassVar[Mapping[int, Mapping[str, Any]]] = {
        6: {"poll_interval_ms": 0.0, "event": "create", "pollers_per_rank": 1}
    }

    rounds: PositiveInt = 10_000_000
    """Rounds, in each of which every initiator makes one change and each poller
    of every partner polls for the round's changes in one op, a cap when
    `duration_s` is set, above what a pair on tmpfs creates in 300 s."""
    duration_s: PositiveSeconds | None = 300.0
    """Seconds after which a rank wants no more rounds, the stonewall. Every rank
    stops once every rank's stonewall has passed. Null runs every round."""
    event: VisibilityEvent = "create"
    """What the initiator changes in each round for the partner to see. `create`
    creates a new empty file `n<k>` with exclusive create, as a job that drops a
    result or a marker does. `delete` removes a file `d<k>` that it created in the
    same round and that the partner listed, as a consumer that clears a message
    does. `touch` sets the mtime of the file `m`, made in setup, to a new value,
    as a lease renewal or a heartbeat does. `nested_create` creates `n<k>` in the
    directory `sub/`, made in setup, so the entries of the pair's directory do not
    change."""
    poll: Literal["open", "scandir", "stat", "dir_mtime"] = "open"
    """How each try looks for the change. `open` opens the file, and under
    `event=touch` reads its mtime with `fstat`. `scandir` lists the file's
    directory, and under `event=touch` then stats the file. `stat` stats the file
    by path. `dir_mtime` stats the pair's directory and looks as `scandir` does
    only when its mtime differs from the one the partner saw last, as a monitor
    that rescans on a directory change does. A touch, or a create in `sub/`,
    leaves that mtime as it was, so under `event` `touch` or `nested_create` it
    never sees the change. A poll that lists a directory that grows by one file
    every round needs `duration_s` null, so `rounds` sets the run's length:
    `scandir` under `event` `create` or `nested_create`, and `dir_mtime` under
    `create`, since every round's file stays."""
    poll_interval_ms: Millis = 0.0
    """Milliseconds between the starts of the partner's tries. 0, the default, tries
    again as soon as a try returns. Above 0 each poll's first try waits a random
    time below the interval, seeded by the rank, or by the poller under
    `pollers_per_rank`, so every run draws the same times, and each later try
    starts a whole number of intervals after the first, as a monitor that polls
    every N seconds sees a change at a random point of its interval. The waits sit
    inside the poll's op, unlike `swarm.board`, whose `race` op is one try with the
    wait outside it."""
    timeout_s: PositiveSeconds = 90.0
    """Seconds from the end of the barrier that follows the change to a poll's
    deadline, above the 60 s NFS default of `acdirmax`."""
    pairing: VisibilityLayout = "cross_node"
    """`cross_node` pairs r with `r + world_size // 2`, `same_node` 2i with 2i + 1,
    and in each pair the lower rank is the initiator and the other the partner,
    in the pair's own directory. `fan_out` has rank 0 change files in one
    directory, `hub/`, and every rank on another node than rank 0, or on one node
    every other rank, poll it, as workers watching one drain marker do. `fan_in`
    has those ranks each change its own files in `hub/`, named with its rank, and
    rank 0 poll for all of them in each round, as an agent watching its inbox
    does. The other ranks of rank 0's node only join the rounds."""
    pollers_per_rank: Annotated[int, Field(ge=1, le=64)] = 1
    """Polling processes of each partner, 1 by default. With 2 or more the partner
    forks that many processes during setup, each polling every round for the same
    change, and does not poll itself, as several agents or monitors on one host
    watch one directory. The processes of one partner share its client, so their
    polls show that client's cache. At most 64."""

    @model_validator(mode="after")
    def _interval_fits(self) -> VisibilityParams:
        if 2 * round(self.poll_interval_ms * 10**6) > round(self.timeout_s * 10**9):
            raise ValueError(
                "timeout_s must cover two poll intervals, so a poll tries at least "
                f"twice before it times out, got poll_interval_ms "
                f"{self.poll_interval_ms:g} and timeout_s {self.timeout_s}"
            )
        return self

    @model_validator(mode="after")
    def _growing_listing_runs_fixed_rounds(self) -> VisibilityParams:
        # Under a stonewall, the rounds a run makes, and so the size of the
        # directory its later polls list, would depend on the storage's speed.
        # dir_mtime lists the pair directory, which only create grows.
        grows = ("create", "nested_create") if self.poll == "scandir" else ("create",)
        if (
            self.poll in ("scandir", "dir_mtime")
            and self.event in grows
            and self.duration_s is not None
        ):
            raise ValueError(
                f"poll={self.poll} needs duration_s=null, with rounds as the run's "
                "length, because every round's file stays and each listing grows "
                f"by one file per round under event={self.event}"
            )
        return self

    def world_error(self, world_size: int, nodes: tuple[int, int] | None) -> str | None:
        if _paired(self.pairing):
            return _pairs_error("coord.visibility", self.pairing, world_size, nodes)
        if world_size < 2:
            return (
                f"coord.visibility needs at least 2 ranks under "
                f"pairing={self.pairing}, got {world_size}"
            )
        return None


@dataclass(frozen=True)
class _Seat:
    """This rank's place in a `coord.visibility` layout: `dir`, the `pair<i>` or
    `hub` directory that it changes or polls, its `role`, and `suffixes`, the
    suffixes of the file names that it changes, or polls for, one per initiator:
    `-r<s>` for initiator s under `pairing=fan_in`, so the initiators of one
    directory make distinct names, else an empty suffix."""

    dir: Path
    role: Literal["initiator", "partner", "idle"]
    suffixes: tuple[str, ...]

    @classmethod
    def of(cls, ctx: RunContext, pairing: VisibilityLayout) -> _Seat:
        rank = ctx.rank.rank
        initiators, partners = visibility_roles(
            pairing, ctx.rank.world_size, ctx.rank.local_world_size
        )
        role: Literal["initiator", "partner", "idle"] = "idle"
        if rank in initiators:
            role = "initiator"
        elif rank in partners:
            role = "partner"
        if _paired(pairing):
            return cls(_Pair.of(ctx, pairing).dir, role, ("",))
        if pairing == "fan_out":
            return cls(ctx.workdir / "hub", role, ("",))
        senders = [rank] if role == "initiator" else initiators
        return cls(ctx.workdir / "hub", role, tuple(f"-r{s}" for s in senders))


class VisibilityScenario:
    """Time how long another rank polls before it sees a change to a file, and
    bracket the delay from the change to its first read.

    Ranks pair up by `pairing`, each pair in `pair<i>/`, or share `hub/` under `fan_out`
    and `fan_in`. In each round of the phase `visibility` the partner primes its view of
    the round's file, the initiator changes the file by `event`, untimed, and the
    partner's op polls by `poll` until a try sees the change or a try that started
    `timeout_s` or more after the barrier that follows the change misses it. `create`
    makes `n<k>`, `nested_create` makes `sub/n<k>`, `touch` sets the mtime of `m`, and
    `delete` removes `d<k>`. The initiator records no ops. The property is
    `visible_within_timeout`, which each partner judges at each poll, one violation per
    poll that timed out, and no mount promises it. A storage error other than ESTALE, or
    any failed close, fails the run with `io_error` (exit 4). In verify each initiator
    lists the directory it changed, and a file that a round left wrong fails the run with
    `verify_mismatch` (exit 4).

    See the benchmark page.
    """

    name: ClassVar[str] = "coord.visibility"
    version: ClassVar[int] = 11
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit=(
            "one poll until another rank's change to a file is visible or the poll"
            " times out"
        ),
        synchronized=False,
        param_scale={"rounds": "per_rank", "pollers_per_rank": "per_rank"},
    )
    Params = VisibilityParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self._seat: _Seat | None = None
        self._judged: PropertyCheck | None = None
        self._options = ""
        self._late: list[str] = []
        self._gone_by_estale = 0
        self._unprimed = 0
        self._changed = 0
        self._where = ""
        self._gate: _MtimeGate | None = None
        self._offsets = random.Random()
        self._primed = True
        self._polls: list[
            tuple[int, int, int, tuple[int, int] | None, int, int, str]
        ] = []
        self._windows: list[tuple[int, int]] = []
        self._tries = 0
        self._workers: Workers | None = None
        self._poll_docs: list[dict[str, Any]] = []

    def phases(self, params: VisibilityParams) -> list[PhaseSpec]:
        # Only partners record ops.
        return _phase("visibility", params.rounds, params.duration_s, ops_vary=True)

    def setup(self, ctx: RunContext, params: VisibilityParams) -> None:
        check_world(ctx.rank, params)
        info = target_info(str(ctx.target))
        check_shared_mounts(ctx.rank, ctx.mounts, self.name)
        self._seat = seat = _Seat.of(ctx, params.pairing)
        if seat.role == "idle":
            return
        if seat.role == "initiator":
            # Under fan_in every initiator makes the hub, whichever comes first.
            os.makedirs(seat.dir, exist_ok=True)
            if params.event == "nested_create":
                os.makedirs(seat.dir / "sub", exist_ok=True)
            elif params.event == "touch":
                _create(seat.dir / f"m{seat.suffixes[0]}", b"")
            ctx.read_set("verify", [seat.dir])
            return
        ctx.read_set("visibility", [seat.dir])
        rank, procs = ctx.rank.rank, params.pollers_per_rank
        self._where = f"partner r{rank} {seat.dir.name}"
        self._gate = _MtimeGate(str(seat.dir))
        # Made before the pollers fork, so each poller's copy records in its own
        # copy of the store, which its phase frame sends to this rank.
        self._judged = ctx.check(
            "visibility", "visible_within_timeout", expected=_ESTALE, unit="polls"
        )
        self._options = ",".join(
            k if v == "" else f"{k}={v}" for k, v in info.mount_options.items()
        )
        if procs == 1:
            self._poll_as(rank, procs, 0)
            return
        self._workers = Workers(procs, lambda k: f"poller {k} of rank {rank}")
        self._workers.start(
            ctx,
            self.phases(params),
            lambda k: self._poll_as(rank, procs, k),
            lambda phase, rec: self._serve(ctx, params, rec),
            lambda: {"doc": self._doc(ctx.store, params)},
        )

    def _poll_as(self, rank: int, procs: int, k: int) -> None:
        """Make this process poller `rank * procs + k`, whose waits under
        `poll_interval_ms` come from a generator seeded by that number."""
        self._offsets = random.Random(f"coord.visibility:{rank * procs + k}")

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: VisibilityParams, rec: Recorder
    ) -> None:
        assert self._seat is not None
        seat = self._seat
        initiator, partner = seat.role == "initiator", seat.role == "partner"
        workers = self._workers
        rounds = op_range(phase.iterations, phase, ctx)
        if workers is not None:
            workers.begin(rec)
        a = 0
        # The poll of the last round, which the step that opens the next round
        # runs first, so a poll that raises fails that step on every rank.
        polled: Callable[[], None] | None = None
        if partner:
            # Queued before the rounds, so a round that raises keeps the raw doc,
            # and run after the end of the phase that `finish` queues, which
            # takes the pollers' reports.
            ctx.defer_next(functools.partial(self._keep_raw, ctx, params))

        def prime(k: int) -> None:
            if workers is None:
                self._prime(ctx, params, k)
            else:
                workers.exchange(ctx, phase, _STEP.pack(_PRIME, k, 0, 0))

        def poll(k: int, a: int, b: int) -> None:
            if workers is None:
                self._poll(ctx, params, rec, k, a, b)
            else:
                workers.exchange(ctx, phase, _STEP.pack(_POLL, k, a, b))

        def opened(k: int) -> bool:
            """Run this rank's part of the step that opens round k: the last
            round's poll, whether this rank wants round k, and then, unless the
            round's file is made first, `primed`."""
            if polled is not None:
                polled()
            wants = next(rounds, None) is not None
            if params.event != "delete":
                primed(k)
            return wants

        def primed(k: int) -> None:
            nonlocal a
            if partner:
                prime(k)
            a = ctx.clock.now_ns()

        def made(path: Path) -> None:
            if initiator:
                _create(path, b"")

        def changed(path: Path, k: int) -> None:
            if initiator:
                _change(params.event, path, k)

        for k in range(phase.iterations):
            sub, name = _round_file(params.event, k)
            path = seat.dir / sub / f"{name}{seat.suffixes[0]}"
            go = ctx.step(functools.partial(opened, k), any)
            polled = None
            if not go:
                break
            if params.event == "delete":
                # A partner would otherwise list for timeout_s for a file that
                # was never made. Its listing then lies outside the publish
                # window, which holds only the removal and the steps around it.
                ctx.step(functools.partial(made, path))
                ctx.step(functools.partial(primed, k))
            # A partner cannot tell a failed change from one not yet visible.
            ctx.step(functools.partial(changed, path, k))
            b = ctx.clock.now_ns()
            if initiator:
                self._changed = k + 1
            elif partner:
                polled = functools.partial(poll, k, a, b)
        if polled is not None:
            polled()
        if workers is not None:
            workers.exchange(ctx, phase, _STEP.pack(_DONE, 0, 0, 0))
            workers.finish(ctx, phase, rec)

    def _serve(self, ctx: RunContext, params: VisibilityParams, rec: Recorder) -> None:
        """Run, in a poller process, each step the partner sends, answering each
        with `ack`, until the partner ends the phase."""
        while True:
            step, k, a, b = _STEP.unpack(read_exact(WORKER_FD, _STEP.size))
            if step == _PRIME:
                self._prime(ctx, params, k)
            elif step == _POLL:
                self._poll(ctx, params, rec, k, a, b)
            write_all(WORKER_FD, ack(ctx))
            if step == _DONE:
                return

    def _prime(self, ctx: RunContext, params: VisibilityParams, k: int) -> None:
        """Prime this poller's view of round k's files, one per suffix of its seat,
        before the change. Under `event=delete` it first lists their directory
        until it shows every file, for up to `timeout_s`, and keeps in `_primed`
        whether it did. Under `poll=dir_mtime` it then reads the mtime of the seat's
        directory."""
        assert self._seat is not None and self._gate is not None
        sub, name = _round_file(params.event, k)
        directory = self._seat.dir / sub
        names = [f"{name}{suffix}" for suffix in self._seat.suffixes]
        noted = functools.partial(
            self._note, f"{self._where}/{os.path.join(sub, name)} before round {k}"
        )
        if params.event == "delete":
            look = functools.partial(_visible, str(directory), noted, "scandir")
            end = ctx.clock.now_ns() + round(params.timeout_s * 10**9)
            listed = _all_seen(look, names[:])
            self._primed = _timed_poll(listed, end, ctx.clock, noted)[2] is not None
        # A stat of a name that does not exist yet primes the negative lookup
        # cache, and of one that does, the cached attributes.
        for each in names:
            got = stat_size(directory / each)
            if isinstance(got, Fault) and not missing(got):
                noted(got)
        if params.poll == "dir_mtime" and (fault := self._gate.prime()) is not None:
            self._note(f"{self._where} before round {k}", fault)

    def _note(self, where: str, fault: Fault) -> None:
        """Count the fault a try that decided nothing met at `where`. An
        ESTALE of a lookup counts as no event. Other faults, including failed
        closes, count as storage errors and fail the run."""
        assert self._judged is not None
        if fault.key in _ESTALE:
            self._judged.read(fault, _found, where)
        else:
            self._judged.met(fault, where)

    def _poll(
        self,
        ctx: RunContext,
        params: VisibilityParams,
        rec: Recorder,
        k: int,
        a: int,
        b: int,
    ) -> None:
        """Poll as one op of `rec` until this poller sees round k's change to each
        of its files, one per suffix of its seat, which completed between clock
        readings `a` and `b`, and keep the poll for the raw doc. A round whose
        priming never listed the files only counts in `_unprimed`. A poll that
        raises counts each storage error it met before the raise by `_note`."""
        assert self._seat is not None and self._gate is not None
        gate = self._gate
        self._windows.append((a, b))
        if not self._primed:
            self._unprimed += 1
            return
        sub, name = _round_file(params.event, k)
        directory = str(self._seat.dir / sub)
        rel = os.path.join(sub, name)
        names = [f"{name}{suffix}" for suffix in self._seat.suffixes]
        unseen = names[:]
        met: list[Fault] = []
        # Each close's fault follows those of the poll's lookups and listings, so
        # a lookup's fault leads the close of its own file.
        closes: list[Fault] = []
        look: Callable[..., list[str] | Fault]
        if params.event == "touch":
            mtime = _round_mtime(k)
            look = functools.partial(_touched, directory, mtime, closes.append)
        elif params.event == "delete":
            look = functools.partial(self._gone, directory, closes.append)
        else:
            look = functools.partial(_visible, directory, closes.append)
        rescan = functools.partial(look, "scandir")
        probe: Callable[[], bool | Fault]
        if params.poll == "dir_mtime":
            probe = functools.partial(gate.probe, _all_seen(rescan, unseen))
        else:
            probe = _all_seen(functools.partial(look, params.poll), unseen)
        deadline = b + round(params.timeout_s * 10**9)
        wait = None
        if interval_ns := round(params.poll_interval_ms * 10**6):
            offset = self._offsets.randrange(interval_ns)
            wait = functools.partial(_cadence, ctx, interval_ns, offset)
        # Only a create or a removal changes the pair directory's own entries, so
        # only then can an unmoved mtime explain a timeout.
        diagnosed = params.poll == "dir_mtime" and params.event in ("create", "delete")
        where = f"{self._where}/{rel} round {k}"
        try:
            with rec.op(0) as op:
                stale, faulted, fresh, decided, first = _timed_poll(
                    probe, deadline, ctx.clock, met.append, wait
                )
                if diagnosed and decided and fresh is None:
                    # Inside the span, it lengthens only a poll that already
                    # gives no delay sample, and adds no work between ops.
                    fault = gate.diagnose(_all_seen(rescan, unseen[:]))
                    if fault is not None:
                        met.append(fault)
                if met or closes:
                    op.fail((met or closes)[0].errno)
        except BaseException:
            # A poll that raised ended on no fault, so each counts beside it.
            for fault in (*met, *closes):
                self._note(where, fault)
            raise
        assert self._judged is not None
        # The last try of an undecided poll met the fault that left it unread.
        unread = None if decided else met.pop()
        for fault in met:
            self._note(where, fault)
        self._tries += stale + faulted + (fresh is not None)
        if unread is not None:
            self._judged.read(unread, _found, where)
        for fault in closes:
            self._note(where, fault)
        if unread is not None:
            return
        self._polls.append(
            (a, b, stale, fresh, deadline, first, f"{self._where}/{rel}")
        )
        late = None
        # A try that started at or past the deadline is late even when it saw
        # the change.
        if fresh is None or fresh[0] >= deadline:
            words = _LATE[params.event][1].format(k=k)
            # A poll that saw every file only past the deadline names its first.
            missed = os.path.join(self._seat.dir.name, sub, (unseen or names)[0])
            self._late.append(f"{missed} {words} {params.timeout_s} s")
            late = f"{self._late[-1]}, mount options {self._options}"
        self._judged.read(late, _found)

    def _doc(self, store: Store, params: VisibilityParams) -> dict[str, Any]:
        """Return this poller's raw doc of the phase: the `PollTally.doc` of its
        polls and publish windows, each decided poll's `cadence_wait` and each seen
        poll's `missed_by`, its gate's counts, `gone_by_estale`, and `unprimed`."""
        assert self._gate is not None
        faults = _store_faults(store, "visibility", "visible_within_timeout")
        tally = PollTally(tries=self._tries, faults=faults)
        cadence: Counter[int] = Counter()
        missed: Counter[int] = Counter()
        for a, b, stale, fresh, deadline, first, name in self._polls:
            tally.add(a, b, stale, fresh, deadline, name)
            cadence[bucket_of(first - b, SCHEME_BITS)] += 1
            if fresh is not None:
                missed[bucket_of(fresh[0] - first, SCHEME_BITS)] += 1
        for a, b in self._windows:
            tally.window(a, b)
        witness = {}
        if self._late:
            witness["visible_within_timeout"] = {
                "kind": _LATE[params.event][0],
                "text": self._late[0],
            }
        doc = tally.doc(witness)
        doc["cadence_wait"] = histogram_record(cadence)
        doc["missed_by"] = histogram_record(missed)
        doc["gate_opens"] = self._gate.opens
        doc["lost_wakeups"] = self._gate.lost_wakeups
        doc["mtime_equal_timeouts"] = self._gate.equal_timeouts
        doc["gone_by_estale"] = self._gone_by_estale
        doc["unprimed"] = self._unprimed
        return doc

    def _keep_raw(self, ctx: RunContext, params: VisibilityParams) -> None:
        """Keep each poller's raw doc for verify, and write the partner's raw doc of
        `visibility`: its own, or its pollers' docs merged with their number as
        `pollers`, which tells the summary that one client cache served them all.
        When not every poller reported, as after a poll that raised, it writes the
        `FaultTally.doc` fields of the storage errors that the pollers' frames
        brought to the rank's store (`_store_faults`)."""
        if self._workers is None:
            self._poll_docs = [self._doc(ctx.store, params)]
            ctx.keep_raw("visibility", self._poll_docs[0])
            return
        if (reports := self._workers.complete_reports()) is None:
            faults = _store_faults(ctx.store, "visibility", "visible_within_timeout")
            ctx.keep_raw("visibility", faults.doc())
            return
        self._poll_docs = [report["doc"] for report in reports]
        merged = merge_poll_docs(self._poll_docs)
        ctx.keep_raw("visibility", merged | {"pollers": len(reports)})

    def _gone(
        self,
        directory: str,
        met: Callable[[Fault], None],
        poll: Literal["open", "scandir", "stat"],
        names: Sequence[str],
    ) -> list[str] | Fault:
        """Return the `names` that one try under `poll` still finds in `directory`,
        or the `Fault` of a failed call. A `scandir` try lists the directory once
        for all of them. An `open` or `stat` that raises ENOENT or ESTALE finds its
        name removed, as `os.path.exists` does, and an ESTALE counts in
        `_gone_by_estale`, not as a fault, since it decided the try. An `open`
        that found a name passes the `Fault` of a close that fails to `met`."""
        if poll == "scandir":
            listed, fault = listed_names(directory)
            if fault is not None:
                return fault
            return [name for name in names if name in listed]

        def gone(name: str) -> bool | Fault:
            path = f"{directory}/{name}"
            got = stat_size(path) if poll == "stat" else open_fd(path)
            if not isinstance(got, Fault):
                if poll == "open" and (shut := close_fault(got, path)) is not None:
                    met(shut)
                return False
            if got.errno == "ESTALE":
                self._gone_by_estale += 1
            return True if missing(got) or got.errno == "ESTALE" else got

        return _unseen(names, gone)

    def verify(self, ctx: VerifyContext, params: VisibilityParams) -> Json:
        """Judge an initiator's own changes as wrong data, and return the raw docs of
        a partner's polls, which an initiator or an idle rank never makes."""
        assert self._seat is not None
        seat = self._seat
        if seat.role == "initiator":
            wrong = _own_changes(
                params.event, seat.dir, self._changed, seat.suffixes[0]
            )
            ctx.check("verify", unit="directories").read(wrong, _found)
        return self._poll_docs

    @staticmethod
    def judge(
        ctx: JudgeContext, params: VisibilityParams, docs: Sequence[Json]
    ) -> None:
        """Record the stale-read hazards of every partner's polls, from the raw docs
        that every rank's `verify` returned."""
        polls = [doc for rank_docs in docs for doc in rank_docs]
        method = POLL_METHODS[params.poll]
        ctx.record_hazards(
            "visibility", PhaseHazards(stale_read=stale_read(polls, method))
        )

    def release(self, ctx: RunContext, params: VisibilityParams) -> None:
        if self._workers is not None:
            self._workers.stop(ctx)

    def teardown(self, ctx: RunContext, params: VisibilityParams) -> None:
        if not _paired(params.pairing):
            # Every rank meets before the hub goes, since under fan_in each
            # initiator lists it in verify.
            remove_shared(ctx, "hub")
        elif self._seat is not None:
            _Pair.of(ctx, params.pairing).remove()


_STEP = struct.Struct("<cqqq")
"""A step that a `coord.visibility` partner sends its poller processes: `_PRIME`,
`_POLL`, or `_DONE`, the round, and for `_POLL` its clock readings `a` and `b`
around the change, which the pollers read on the same host's clock."""
_PRIME, _POLL, _DONE = b"p", b"g", b"x"


def _round_file(event: VisibilityEvent, k: int) -> tuple[str, str]:
    """Return the directory of round k's files of `coord.visibility` under `event`,
    relative to the pair's or hub's directory and empty for that directory, and
    the files' name before its suffix (`_Seat.suffixes`)."""
    if event == "touch":
        return "", "m"
    name = f"d{k}" if event == "delete" else f"n{k}"
    return ("sub" if event == "nested_create" else ""), name


_ESTALE = frozenset(f"{call} ESTALE" for call in ("open", "stat", "fstat", "listdir"))
"""The keys of the ESTALE that a `coord.visibility` lookup can meet, which its
check counts as no event. A close's ESTALE fails the run, as every failed close
does."""


def _found(words: str | None) -> str | None:
    """Return `words`, what a read already found wrong, or None for a read that
    holds, as the judge of a `Check.read` whose caller judged the read itself."""
    return words


POLL_METHODS = {
    "open": "open",
    "scandir": "listing",
    "stat": "name stat",
    "dir_mtime": "dir mtime",
}
"""The `stale_read.method` of each `poll` of `coord.visibility`."""

_LATE: Mapping[VisibilityEvent, tuple[str, str]] = {
    "create": ("missing", "not visible within"),
    "nested_create": ("missing", "not visible within"),
    "delete": ("older", "still present after"),
    "touch": ("older", "showed no mtime of round {k} within"),
}
"""The witness kind of a timed-out poll of `coord.visibility` under each `event`,
and the words of its text between the file and the timeout."""


def _round_mtime(k: int) -> int:
    """Return the mtime in ns that round k of `coord.visibility` under
    `event=touch` sets, k + 1 whole seconds after 2001-09-09T01:46:40Z."""
    # A fixed past time differs from the setup time and from every other round's
    # at any timestamp granularity of a second or finer, so a poll compares the
    # mtime for equality.
    return 10**18 + (k + 1) * 10**9


def _change(event: VisibilityEvent, path: Path, k: int) -> None:
    """Make round k's change of `event` to `path`: remove it, set its mtime to
    `_round_mtime(k)`, or create it empty."""
    if event == "delete":
        os.unlink(path)
    elif event == "touch":
        mtime = _round_mtime(k)
        os.utime(path, ns=(mtime, mtime))
    else:
        _create(path, b"")


def _all_seen(
    look: Callable[[list[str]], list[str] | Fault], unseen: list[str]
) -> Callable[[], bool | Fault]:
    """Return one try of a poll for the names in `unseen`: it calls `look` on
    the names that no earlier try saw, keeps in `unseen` those that `look` returns,
    the ones it did not see, and returns whether none is left, or the `Fault` of a
    failed call, which leaves `unseen` as it was."""

    def probe() -> bool | Fault:
        left = look(unseen)
        if isinstance(left, Fault):
            return left
        unseen[:] = left
        return not unseen

    return probe


def _unseen(
    names: Sequence[str], seen: Callable[[str], bool | Fault]
) -> list[str] | Fault:
    """Return the `names` that `seen` is False for, in order, or the first `Fault`
    it returns."""
    left = []
    for name in names:
        got = seen(name)
        if isinstance(got, Fault):
            return got
        if not got:
            left.append(name)
    return left


def _visible(
    directory: str,
    met: Callable[[Fault], None],
    poll: Literal["open", "scandir", "stat"],
    names: Sequence[str],
) -> list[str] | Fault:
    """Return the `names` that one try under `poll` does not find in `directory`,
    or the `Fault` of a storage error other than the ENOENT of an absent name. A
    `scandir` try lists the directory once for all of them. An `open` that found
    a name shows it, and a close of its fd that fails passes its `Fault` to
    `met`."""
    if poll == "scandir":
        listed, fault = listed_names(directory)
        if fault is not None:
            return fault
        return [name for name in names if name not in listed]

    def found(name: str) -> bool | Fault:
        path = f"{directory}/{name}"
        got = stat_size(path) if poll == "stat" else open_fd(path)
        if isinstance(got, Fault):
            return False if missing(got) else got
        if poll == "open" and (shut := close_fault(got, path)) is not None:
            met(shut)
        return True

    return _unseen(names, found)


def _touched(
    directory: str,
    mtime: int,
    met: Callable[[Fault], None],
    poll: Literal["open", "scandir", "stat"],
    names: Sequence[str],
) -> list[str] | Fault:
    """Return the `names` in `directory` that one try under `poll` does not find
    holding mtime `mtime` in ns, or the `Fault` of a failed call. `open` reads
    each file's mtime with `fstat` of a fresh fd by `read_and_close`, and passes
    the `Fault` of a close that fails to `met`, `scandir` lists the directory
    once and stats each listed file, and `stat` stats each file by path."""
    shown: Collection[str] = names
    if poll == "scandir":
        listed, fault = listed_names(directory)
        if fault is not None:
            return fault
        shown = listed

    def holds(name: str) -> bool | Fault:
        path = f"{directory}/{name}"
        if name not in shown:
            return False
        if poll != "open":
            try:
                return os.stat(path).st_mtime_ns == mtime
            except OSError as err:
                return classify(err, "stat", path)
        got, shut = read_and_close(
            path, lambda fd: os.fstat(fd).st_mtime_ns == mtime, syscall="fstat"
        )
        if shut is not None:
            met(shut)
        return got

    return _unseen(names, holds)


def _own_changes(
    event: VisibilityEvent, home: Path, rounds: int, suffix: str
) -> str | Fault | None:
    """Return the first way the directory that `event` changes in `home`, the
    pair's or hub's directory, differs from what an initiator's setup and first
    `rounds` rounds left there, judging only the names that end in `suffix`, the
    initiator's own (`_Seat.suffixes`): a missing file that they created, a removed
    file that is still there, a name no round made, or an mtime of its marker `m`
    other than the last round set, in that order, so the listing is judged before
    the stat that may raise. A listing that fails partway judges the names it
    returned, never a name it did not return as missing, and its `Fault` follows
    a difference it shows, as `<difference>; <fault text>`. Returns the `Fault` of
    a failed listing or stat instead, and None when nothing differs."""
    directory = home / "sub" if event == "nested_create" else home
    names, fault = listed_names(directory)
    listed = {name for name in names if name.endswith(suffix)}
    made = (
        [f"n{j}{suffix}" for j in range(rounds)]
        if event in ("create", "nested_create")
        else []
    )
    marker = f"m{suffix}"

    def differences() -> Iterator[str]:
        for j, name in enumerate(made):
            if fault is None and name not in listed:
                yield f"{directory}/{name} is missing, the initiator created it in round {j}"
        if event == "delete":
            for j in range(rounds):
                if f"d{j}{suffix}" in listed:
                    yield (
                        f"{directory}/d{j}{suffix} is still present, the initiator "
                        f"deleted it in round {j}"
                    )
        if event == "touch" and fault is None and marker not in listed:
            yield f"{directory}/{marker} is missing, the initiator created it in setup"
        extra = sorted(listed.difference(made, [marker] if event == "touch" else []))
        if extra:
            yield f"{directory}/{extra[0]} is not a name any round created"

    wrong = next(differences(), None)
    if fault is not None:
        return fault if wrong is None else f"{wrong}; {fault.text}"
    if wrong is not None:
        return wrong
    if event == "touch":
        try:
            got = os.stat(directory / marker).st_mtime_ns
        except OSError as err:
            return classify(err, "stat", directory / marker)
        want = _round_mtime(rounds - 1)
        if got != want:
            return (
                f"{directory}/{marker} holds mtime {got} ns, the initiator set "
                f"{want} ns in round {rounds - 1}"
            )
    return None


def _dir_mtime(directory: str) -> int | Fault:
    """Return the mtime of `directory` in ns, or the `Fault` of its `os.stat`."""
    try:
        return os.stat(directory).st_mtime_ns
    except OSError as err:
        return classify(err, "stat", directory)


@dataclass
class _MtimeGate:
    """A `poll=dir_mtime` partner's view of its pair's `directory`: the mtime it
    saw `last`, whether its gate `opened` since it last primed, and the counts of
    its raw doc. `opens` counts the tries that found the mtime changed and looked
    again, `lost_wakeups` those whose look missed the change, and `equal_timeouts`
    the timed-out polls after which `diagnose` found the mtime unmoved although a
    look found the change."""

    directory: str
    last: int | None = None
    opened: bool = False
    opens: int = 0
    lost_wakeups: int = 0
    equal_timeouts: int = 0

    def prime(self) -> Fault | None:
        """Read the directory's mtime into `last` before a round's change, or
        return the `Fault` of the read, which keeps the `last` seen before."""
        self.opened = False
        mtime = _dir_mtime(self.directory)
        if isinstance(mtime, Fault):
            return mtime
        self.last = mtime
        return None

    def probe(self, look: Callable[[], bool | Fault]) -> bool | Fault:
        """Make one try: False while the mtime equals `last`, else call `look`,
        keep the new mtime as `last`, and return whether `look` saw the change.
        Returns the `Fault` of a failed call instead."""
        mtime = _dir_mtime(self.directory)
        if isinstance(mtime, Fault):
            return mtime
        if mtime == self.last:
            return False
        seen = look()
        if isinstance(seen, Fault):
            # The mtime stays new to the next try, so it looks again.
            return seen
        self.opened = True
        self.opens += 1
        self.last = mtime
        if seen:
            return True
        self.lost_wakeups += 1
        return False

    def diagnose(self, look: Callable[[], bool | Fault]) -> Fault | None:
        """After a poll timed out, count it in `equal_timeouts` when the gate never
        opened since `prime` and the directory's mtime still equals `last` although
        `look` sees the change, so the change left the mtime unmoved. Returns the
        `Fault` of a failed call instead."""
        if self.opened:
            return None
        mtime = _dir_mtime(self.directory)
        if isinstance(mtime, Fault):
            return mtime
        if mtime != self.last:
            return None
        seen = look()
        if isinstance(seen, Fault):
            return seen
        self.equal_timeouts += seen
        return None


def _cadence(ctx: RunContext, interval_ns: int, offset: int, first: int | None) -> None:
    """Sleep before one try of a poll: `offset` ns before its first try, and before
    each later try until the next time `first + j * interval_ns`, where `first` is
    the clock reading before the first try."""
    # The create follows the last poll's seeing try at once, so a grid fixed for
    # the whole phase would put every first try nearly one interval after the
    # create. A random offset per poll puts it at a uniform point of the interval,
    # as for a monitor whose timer runs apart from the change it waits for.
    ctx.sleep(offset if first is None else (first - ctx.clock.now_ns()) % interval_ns)


def _phase(
    name: str, iterations: int, duration_s: float | None, ops_vary: bool = False
) -> list[PhaseSpec]:
    """Return the one measured phase of a `coord.*` scenario, whose `iterations` is a
    cap under the stonewall of `duration_s`, or the op count when it is None."""
    stonewall_ns = None if duration_s is None else round(duration_s * 10**9)
    kind, cache = SpanKind.MEASURED, CachePolicy.AS_IS
    return [PhaseSpec(name, kind, cache, iterations, stonewall_ns, ops_vary=ops_vary)]


def remove_shared(ctx: RunContext, *names: str) -> None:
    """Meet every rank at a barrier, then remove `names` under `ctx.workdir` on rank
    0, as `metadata` does under `layout=shared`, so no rank still uses them."""
    # After a lost rank the runner removes the workdir itself.
    with suppress(RankLost):
        ctx.comm.barrier()
        if ctx.rank.rank == 0:
            for name in names:
                path = ctx.workdir / name
                with suppress(FileNotFoundError):
                    if path.is_dir():
                        shutil.rmtree(path)
                    else:
                        path.unlink()


def check_claim(
    tasks: int,
    todo: Collection[str],
    claimed: Collection[str],
    wins: Mapping[int, Collection[str]],
    root: str,
    shards: int,
    complete: bool,
) -> tuple[list[str | None], int]:
    """Judge `rename_exclusive` over a queue of `tasks` tasks named `task_name`, given
    the task names left in `todo/`, the names `<task>.r<rank>` in `claimed/`, and
    the tasks each rank won, and return the judgment of each task checked, None
    for one that holds, and how many tasks a failed listing left unchecked. A
    task in `todo/` alone that no rank won is no violation and not checked,
    since a stonewall leaves such tasks, and `checked` is every other task. When
    a listing failed, not `complete`, a task with no claimed file listed is
    checked only when two or more ranks won it, a double win, since its claim
    may be one the listing did not return, and else counts as left unchecked,
    and every rule below holds of the rest. A task with two claimed files, in
    both directories or in neither, or whose recorded winners are not exactly
    the rank its claimed file names, as after a double win or a lost reply,
    counts one violation. The example names the first violated task by its path
    in `root/todo/s<i % shards>`, and the claimed files of the ranks that claimed
    or won it, so a claim that a lost rename never made is named too."""
    owners: dict[str, list[int]] = {}
    for name in claimed:
        task, _, rank = name.rpartition(".r")
        owners.setdefault(task, []).append(int(rank))
    winners: dict[str, list[int]] = {}
    for winner, names in wins.items():
        for task in names:
            winners.setdefault(task, []).append(winner)
    left = set(todo)
    judged: list[str | None] = []
    unchecked = 0
    for i in range(tasks):
        task = task_name(i)
        todo_dir, claimed_dir = (
            f"{root}/{d}/s{i % shards}" for d in ("todo", "claimed")
        )
        ranks = sorted(owners.get(task, []))
        won = sorted(winners.get(task, []))
        if not ranks and not won and task in left:
            continue
        if not ranks and not complete and len(won) < 2:
            unchecked += 1
            continue
        if not ranks and not complete:
            shown = f"{', '.join(map(str, won[:-1]))} and {won[-1]}"
            why = f"won by ranks {shown}"
        elif len(ranks) > 1:
            claims = ", ".join(f"{claimed_dir}/{task}.r{r}" for r in ranks)
            shown = f"{', '.join(map(str, ranks[:-1]))} and {ranks[-1]}"
            why = f"claimed by ranks {shown}, as {claims}"
        elif ranks and task in left:
            why = (
                f"claimed by rank {ranks[0]}, as {claimed_dir}/{task}.r{ranks[0]},"
                f" and left in {todo_dir}"
            )
        elif not ranks and task not in left:
            why = f"in neither {todo_dir} nor {claimed_dir}"
        elif won != ranks:
            shown = f"rank {ranks[0]}" if ranks else "no rank"
            why = f"claimed by {shown}, won by {won}"
            if won:
                claims = ", ".join(f"{claimed_dir}/{task}.r{r}" for r in won)
                why += f", whose claims are {claims}"
        else:
            judged.append(None)
            continue
        judged.append(f"task {todo_dir}/{task} {why}")
    return judged, unchecked


def task_name(i: int) -> str:
    """Return the name of task i of the `coord.claim` queue, i padded with zeros to 7
    digits and wider past 9999999. Raises nothing."""
    return f"t{i:07d}"


_CLAIM_NAME = re.compile(r"t([0-9]+)\.r([0-9]+)")


def is_claim(name: str, tasks: int, world_size: int) -> bool:
    """Return whether `name` in `claimed/` is a claim a rank's rename can make,
    `<task_name(i)>.r<rank>` for one of `tasks` tasks and `world_size` ranks. Only
    the name that `task_name` and the rank's number give counts, so `t00000000.r0`
    and `t0000000.r00` are no claims. Raises nothing."""
    got = _CLAIM_NAME.fullmatch(name)
    if got is None:
        return False
    i, rank = int(got[1]), int(got[2])
    return i < tasks and rank < world_size and name == f"{task_name(i)}.r{rank}"


class ClaimParams(ParamsBase):
    """The params of `coord.claim`."""

    tasks_per_rank: PositiveInt = 100
    """Tasks in the queue per rank, `world_size * tasks_per_rank` in all."""
    shards: PositiveInt = 1
    """Directories the queue spreads over, task i in `s<i % shards>`."""
    duration_s: PositiveSeconds | None = None
    """Seconds after which each rank stops trying renames, the stonewall, leaving the
    rest of the queue in `todo/`. Null, the default, drains the queue, since setup
    creates every task."""


class ClaimScenario:
    """Check rename exclusivity on a shared task queue.

    Setup on rank 0 creates the task files under `todo/` and the shard directories under
    `claimed/`, untimed, and every rank shuffles the queue's names by
    `random.Random(rank)` into its pass. In the phase `claim` each rank tries once to
    `os.rename` each task of its pass into its shard of `claimed/` as `t<task>.r<rank>`,
    and lists nothing. A rename that wins is an op, and one that fails with ENOENT lost
    the race and is not. A rank that tried every task ends its window at its last win,
    by `Recorder.end_at_last_op`. Verify lists `todo/` and `claimed/` on rank 0. The
    property is `rename_exclusive`, promised only on `local`, and a double win, a lost
    task, a claimed task left in `todo/`, or a lost reply is a violation. A promised
    violation fails the run with `verify_mismatch` (exit 4). A storage error of the
    listing, or a name in `claimed/` that no rename can make, fails the run with
    `scenario_error` (exit 4). A listing that fails or raises leaves the tasks
    it did not list unjudged, except a double win, which the wins alone show.

    See the benchmark page.
    """

    name: ClassVar[str] = "coord.claim"
    version: ClassVar[int] = 10
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one winning task rename",
        synchronized=False,
        param_scale={"tasks_per_rank": "per_rank"},
    )
    Params = ClaimParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self._pass: list[tuple[str, str, str]] = []
        self._wins: list[str] = []

    def phases(self, params: ClaimParams) -> list[PhaseSpec]:
        # A rank's ops are the races it wins.
        return _phase("claim", params.tasks_per_rank, params.duration_s, ops_vary=True)

    def setup(self, ctx: RunContext, params: ClaimParams) -> None:
        check_shared_mounts(ctx.rank, ctx.mounts, self.name)
        workdir, rank = ctx.workdir, ctx.rank.rank
        tasks = sorted(
            (f"s{i % params.shards}", task_name(i))
            for i in range(ctx.rank.world_size * params.tasks_per_rank)
        )
        random.Random(rank).shuffle(tasks)
        self._pass = [
            (
                task,
                f"{workdir}/todo/{shard}/{task}",
                f"{workdir}/claimed/{shard}/{task}.r{rank}",
            )
            for shard, task in tasks
        ]
        # The claimed directories first, which every winning rename writes into.
        shards = [
            f"{workdir}/{d}/s{j}"
            for d in ("claimed", "todo")
            for j in range(params.shards)
        ]
        ctx.read_set("claim", shards)
        if rank != 0:
            return
        ctx.read_set("verify", shards)
        for j in range(params.shards):
            os.makedirs(ctx.workdir / "todo" / f"s{j}")
            os.makedirs(ctx.workdir / "claimed" / f"s{j}")
        for i in range(ctx.rank.world_size * params.tasks_per_rank):
            _create(ctx.workdir / "todo" / f"s{i % params.shards}" / task_name(i), b"")

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ClaimParams, rec: Recorder
    ) -> None:
        last = -1
        for i in op_range(len(self._pass), phase, ctx):
            last = i
            name, src, dst = self._pass[i]
            try:
                with rec.op(0):
                    os.rename(src, dst)
            except FileNotFoundError:
                continue
            self._wins.append(name)
        # Only a pass that tried every task ran past the queue's last task. A pass
        # the stonewall stopped keeps its window to the stonewall, whatever its
        # last tries returned.
        if last == len(self._pass) - 1:
            rec.end_at_last_op("ENOENT")

    def exchange(self, ctx: VerifyContext, params: ClaimParams) -> Json:
        """Return the tasks this rank won, which rank 0 judges its listing by."""
        return self._wins

    def verify(self, ctx: VerifyContext, params: ClaimParams) -> None:
        """On rank 0, list each shard of `todo/` and `claimed/`, judge each task by
        what the listings returned and every rank's wins, and raise for a name in
        `claimed/` that no rename can make. A listing that raises and every
        listing after it count as skipped (`Check.planned`), and so does each task
        that a failed listing left unchecked (`check_claim`)."""
        wins = list(ctx.shared)
        if ctx.rank.rank != 0 or None in wins:
            return
        world = ctx.rank.world_size
        tasks = world * params.tasks_per_rank
        listing = ctx.check("verify", unit="directories")
        # Each shard's names, added as each listing returns, so a listing that
        # raises keeps the names of the shards listed before it.
        listed: dict[str, list[str]] = {"todo": [], "claimed": []}
        faulted, complete = False, False
        try:
            with listing.planned(len(listed) * params.shards):
                for d, names in listed.items():
                    for j in range(params.shards):
                        got, fault = listed_names(ctx.workdir / d / f"s{j}")
                        names += got
                        listing.read(fault, _found)
                        faulted |= fault is not None
            complete = not faulted
        finally:
            claims = [n for n in listed["claimed"] if is_claim(n, tasks, world)]
            judged = ctx.check("verify", "rename_exclusive", unit="tasks")
            verdicts, unchecked = check_claim(
                tasks,
                listed["todo"],
                claims,
                dict(enumerate(wins)),
                str(ctx.workdir),
                params.shards,
                complete,
            )
            for words in verdicts:
                judged.read(words, _found)
            judged.skip(unchecked)
        foreign = [n for n in listed["claimed"] if not is_claim(n, tasks, world)]
        if foreign:
            raise ScenarioError(
                ErrorKind.SCENARIO_ERROR,
                f"verify: unexpected entries in claimed/: {len(foreign)}, "
                f"first {foreign[0]}",
            )

    def teardown(self, ctx: RunContext, params: ClaimParams) -> None:
        remove_shared(ctx, "todo", "claimed")


LockKind = Literal["fcntl", "flock", "excl_file"]

LOCK_PROPERTY: Mapping[LockKind, Property] = {
    "fcntl": "fcntl_exclusion",
    "flock": "flock_exclusion",
    "excl_file": "excl_create",
}

FdLockKind = Literal["flock", "fcntl"]

_FD_LOCKS: Mapping[FdLockKind, Callable[[int, int], object]] = {
    "fcntl": fcntl.lockf,
    "flock": fcntl.flock,
}

_NO_LOCK = frozenset({"ENOSYS", "EOPNOTSUPP", "ENOTSUP", "ENOLCK"})
"""The errnos of a lock call on a mount that gives no lock of its kind, such as the
ENOSYS of every lock on a `lustre` mount with `noflock` (docs/posix-semantics.md),
which no new `open` of the file changes. ENOLCK also says the server ran out of
locks, so it means no lock support only before any lock call has worked."""


@dataclass
class FdLock:
    """The `kind` lock calls of one rank, and whether one of them has worked."""

    kind: FdLockKind
    worked: bool = False

    def call(self, fd: int, op: int, path: str) -> Fault | None:
        """Make the lock call `op`, `fcntl.LOCK_EX`, `LOCK_SH`, or `LOCK_UN`, on
        the `fd` of `path`, and return None, or the `Fault` of its storage error,
        named `fcntl` or `flock` by `kind`. Raises `IoError` (kind `io_error`, exit
        4) for an errno of `_NO_LOCK` before any call of the rank has worked, so an
        error of a later call, an unlock included, is a fault of that call."""
        try:
            _FD_LOCKS[self.kind](fd, op)
        except OSError as err:
            fault = classify(err, self.kind, path)
            if fault.errno in _NO_LOCK and not self.worked:
                raise IoError(
                    f"{fault.text}, so the mount gives no {self.kind} lock"
                ) from err
            return fault
        self.worked = True
        return None


def owner_mark(w: int, n: int) -> int:
    """Return the owner slot value of op `n` of contender `w`, the rank when
    `procs_per_rank` is 1: the top bit set, n in the 31 bits below it, and twice
    w plus 1 in the low 32 bits, so a mark names the op that left it, for the
    first 2^31 ops of a contender, more than one can make in a run. Its first and
    last bytes are never 0, so a part of a mark that a cut write left over 0
    bytes, and a mark whose first bytes a cut clear zeroed, never equal a mark.
    Parts of two values can, which `_unjudged_finds` allows for. Raises nothing."""
    return 1 << 63 | (n & 0x7FFF_FFFF) << 32 | w << 1 | 1


def _rank_op(mark: int) -> tuple[int, int]:
    """Return the contender and op number of `mark`, an `owner_mark`. Raises
    nothing."""
    return (mark & 0xFFFF_FFFF) >> 1, (mark >> 32) & 0x7FFF_FFFF


def _mark_op(value: int) -> tuple[int, int] | None:
    """Return the contender and op number of `value` when it is an `owner_mark`,
    else None. Raises nothing."""
    if value >> 64 or not (value >> 63 and value & 1):
        return None
    return _rank_op(value)


class _Kept(NamedTuple):
    """What a step whose clear and the clear after it failed may have left in the
    owner slot: `seen`, the slot as read back under the lock, or None when that
    read failed, `found`, the value the step found there, `owner`, its
    `owner_mark`, and `pins`, the offset and bytes of each slot write call that
    may have been its last to land bytes, as `_pins` gives them."""

    seen: int | None
    found: int
    owner: int
    pins: Sequence[tuple[int, Sequence[int]]]

    def may_be_last(self, value: int) -> bool:
        """Return whether the slot may hold `value` when this step was the last to
        write it: it holds the bytes of one of `pins` at that pin's offset. The
        other bytes may be anyone's, since under a lock that does not exclude
        another holder may write between the step's calls. Raises nothing."""
        data = value.to_bytes(8, "little")
        return any(list(data[p : p + len(got)]) == list(got) for p, got in self.pins)

    def holds(self) -> set[tuple[int, int]]:
        """Return the keys, as `_keys` makes them, under which to look the step up
        for a value it may have left: the value read back, or with `seen` None,
        the offset and first byte of each pin, which `may_be_last` then checks.
        Raises nothing."""
        if self.seen is not None:
            return {(8, self.seen)}
        return {(p, got[0]) for p, got in self.pins}


def _keys(value: int) -> list[tuple[int, int]]:
    """Return the keys under which a step that may have left `value` is held: the
    whole value, and each of its 8 bytes with its offset. Raises nothing."""
    return [(8, value), *enumerate(value.to_bytes(8, "little"))]


_Call = tuple[str, int, bytes, int]
"""One slot write call of a step: `mark` or `clear`, the offset in the slot it
wrote from, the bytes it asked to write from there, and the bytes it reported,
0 for a call that failed or moved nothing."""


def _slot_write(
    fd: int, data: bytes, path: str, kind: str, calls: list[_Call]
) -> tuple[int, Fault | None]:
    """Write `data` to the owner slot of the `fd` of `path` by `pwrite_full`, add
    each of its calls to `calls` as a `_Call` of `kind`, and return what
    `pwrite_full` returns."""
    moved: list[int] = []
    done, fault = pwrite_full(fd, data, 8, path, moved)
    start = 0
    for n in moved:
        calls.append((kind, start, data[start:], n))
        start += n
    if fault is not None:
        calls.append((kind, done, data[done:], 0))
    return done, fault


def _pins(calls: Sequence[_Call]) -> list[tuple[int, list[int]]]:
    """Return the offset and bytes of each of `calls` that may have been the last
    to land bytes: the last call that reported bytes, with the bytes it reported,
    and each call after it, or each call when none reported any, with its first
    byte. Each call moves the start of its bytes, at least those it reported, so
    a call that failed may have landed some too. Raises nothing."""
    moved = [k for k, call in enumerate(calls) if call[3]]
    last = moved[-1] if moved else 0
    return [(p, list(data[: max(n, 1)])) for _, p, data, n in calls[last:]]


def _cuts(calls: Sequence[_Call]) -> tuple[tuple[int, list[int]], ...]:
    """Return the offset and bytes of each of `calls` that wrote less than the
    whole slot, each call but one that reported all 8 bytes from byte 0: the
    bytes it reported, or its first byte when it reported none, since a call
    that failed or moved nothing may have landed bytes it did not report. A
    call that reported bytes landed them all, and one that landed bytes it did
    not report landed its first byte. Raises nothing."""
    return tuple(
        (p, list(data[: max(n, 1)])) for _, p, data, n in calls if (p, n) != (0, 8)
    )


_Op = tuple[int, int]
"""A contender, the rank when `procs_per_rank` is 1, and one of its op numbers.
Each contender runs its ops in order, as `_after` takes a rank's to run."""


def _after(finder: _Op, finds: Sequence[tuple[_Op, list[_Op]]]) -> dict[int, int]:
    """Return, by rank, the lowest op number from which every op of that rank wrote
    the owner slot only after `finder` read it, from `finds`, each op that found a
    value with the ops that may have left that value there. The finder writes
    after its read, and each rank runs its ops in order, so the finder and its
    rank's later ops come after it. An op reads the slot before it writes, so
    an op that found a value that only ops after the finder may have left read
    it after the finder too, and so do that op's rank's later ops. Under a lock
    that excludes, every value an op found was left by one of its makers, so
    only ops that came after the finder are returned. Raises nothing."""
    rank, n = finder
    first = {rank: n}
    grew = True
    while grew:
        grew = False
        for (r, m), makers in finds:
            if (
                m < first.get(r, m + 1)
                and makers
                and all(q >= first.get(p, q + 1) for p, q in makers)
            ):
                first[r] = m
                grew = True
    return first


def _unjudged_finds(
    finds: Sequence[tuple[int, int, int, bool]],
    kept: Mapping[int, Sequence[_Kept]],
    cuts: Sequence[tuple[int, int, Sequence[tuple[int, Sequence[int]]]]] = (),
) -> list[bool]:
    """Return, for each find of `finds`, its counter, the value found, the
    finder's `owner_mark`, and whether the finder read the slot in one call,
    whether it is unjudged: some step of `kept`, the steps kept by counter, that
    `_after` does not place after the finder may have left the value.

    Every write to the slot comes from a holder, and each holder's last writes
    clear it, so a slot that holds a value while no other op holds the lock holds
    what the last op to write it left there, an op whose clear and the clear after
    it failed. That op read the slot back after its last write, and no write came
    between, so it read that value, or its read back failed and the value holds
    the byte of one of its `_Kept.pins`. A find of a value that no kept step may
    hold was therefore made while another op held the lock.

    The makers of a find, which `_after` takes, are the kept steps that may have
    left its value and the op whose mark it is, which may still hold the lock.
    `_after` needs one maker that wrote a byte the finder read. A read in two
    calls can see bytes of two values, so the op whose mark it is counts only
    for a read in one call. Such a read sees what the last write of all 8 bytes
    left, with the bytes of each call that wrote less landed over it since. The
    last of those calls left every byte it landed, so the value holds them. So
    when no call of another op in `cuts`, the `(i, owner, parts)` of each op
    whose slot writes had calls that wrote less, holds bytes that the value has
    at the same offset, as `_cuts` gives them, the last call to land bytes of
    the value was one of the op whose mark it is, or there was none and its
    write of all 8 bytes left the value. Any other value orders no op, since
    it may hold bytes of two ops and of none it names. Raises nothing."""
    held_by: dict[tuple[int, tuple[int, int]], list[_Kept]] = {}
    for i, steps in kept.items():
        for k in steps:
            for key in k.holds():
                held_by.setdefault((i, key), []).append(k)
    cut_by: dict[tuple[int, int, bytes], set[int]] = {}
    for i, owner, parts in cuts:
        for p, got in parts:
            cut_by.setdefault((i, p, bytes(got)), set()).add(owner)
    holders: list[list[_Op]] = []
    makers: list[tuple[_Op, list[_Op]]] = []
    for i, o, f, whole in finds:
        owners = {
            k.owner
            for key in _keys(o)
            for k in held_by.get((i, key), ())
            if k.seen is not None or k.may_be_last(o)
        } - {f}
        held = [_rank_op(w) for w in sorted(owners)]
        live = _mark_op(o) if whole and o != f else None
        data = o.to_bytes(8, "little")
        mixed = cut_by and any(
            cut_by.get((i, p, data[p:end]), set()) - {o}
            for p in range(8)
            for end in range(p + 1, 9)
        )
        if live and mixed:
            live = None
        holders.append(held)
        makers.append((_rank_op(f), held + [live] if live else []))
    out = []
    for (_, _, f, _), held in zip(finds, holders):
        first = _after(_rank_op(f), makers) if held else {}
        out.append(any(n < first.get(r, n + 1) for r, n in held))
    return out


class _Step(NamedTuple):
    """What one `coord.lock` op did: `moved`, the bytes its preads and pwrites
    returned, `found`, the value the owner slot held first, 0 when none, when its
    counter write landed and None when it did not, `fault`, the first storage
    error it met, `unsure`, whether the counter write returned but a later
    `fsync` or `close` of it failed, so no one can tell whether it landed,
    `left`, what the owner slot may hold from its writes when its last clear
    failed, as `_left` gives it, `torn`, whether its counter write failed after
    part of it landed, so the counter may hold bytes of two values, `stalled`,
    None, or what ended the wait of an op that gave up on its lock file, as
    `_take_excl` returns it, `seen`, the value the slot held first when the
    slot read worked but `found` is None, else 0, `whole`, whether that slot read
    took one call, `cuts`, the offset and bytes of each call of its slot
    writes that wrote less than the whole slot, as `_cuts` gives them,
    `closed`, the `Fault` of a close of the counter's fd that failed after
    `fault`, which it keeps beside it, and `gone`, the `Fault` of an `excl_file`
    unlink of the op's own lock file that raised ENOENT."""

    moved: int
    found: int | None
    fault: Fault | None = None
    unsure: bool = False
    left: _Kept | None = None
    torn: bool = False
    stalled: str | None = None
    seen: int = 0
    whole: bool = True
    cuts: tuple[tuple[int, list[int]], ...] = ()
    closed: Fault | None = None
    gone: Fault | None = None


_Stage = Literal["mark", "read", "write", "sync", "clear"]


def _increment(
    fd: int,
    path: str,
    fsync: bool,
    owner: int,
    hold: Callable[[], None] | None = None,
) -> _Step:
    """Add 1 to the counter at byte 0 of the `fd` of `path` while `owner`, an
    `owner_mark`, marks the owner slot at byte 8, and return the `_Step`. The slot
    is 0 between holders, so a nonzero value names another holder of the lock at the
    same time, an overlap that a counter can miss when the two increments do not
    interleave. Each read and write of 8 bytes goes on, by `pread_at` and
    `pwrite_full`, until all 8 bytes moved, so a call that moves fewer leaves no
    part of a mark or a count behind. `hold`, unless None, runs after the counter
    write and its `fsync` and before the slot clear, so the slot stays marked
    through it. A storage error of a call, or a `pwrite` that moves 0 bytes, ends
    the increment there. Before the counter write completes, the counter stays
    unwritten, or `torn` when part of it landed. After it, a failed `fsync` leaves
    the step `unsure`, and a failed clear of the slot leaves the increment landed.
    A step that wrote to the slot clears it through `fd` before it returns, and
    when that fails too, `left` is what `_left` makes of the slot read back
    through `fd`. The step also keeps whether its slot read took one call and the
    calls of its slot writes that wrote less than the whole slot, since a slot can
    then hold bytes of two values."""
    reads: list[int] = []
    slot = pread_at(fd, 8, 8, path, calls=reads)
    if isinstance(slot, Fault):
        return _Step(0, None, slot)
    calls: list[_Call] = []
    moved, fault, stage, landed = _hold_and_add(fd, path, fsync, owner, calls, hold)
    moved += len(slot)
    found = int.from_bytes(slot, "little")
    whole = len(reads) <= 1
    if fault is None:
        return _Step(moved, found, whole=whole, cuts=_cuts(calls))
    cleared, failed = _slot_write(fd, bytes(8), path, "clear", calls)
    moved += cleared
    left = None
    if failed is not None:
        now = pread_at(fd, 8, 8, path)
        moved += 0 if isinstance(now, Fault) else len(now)
        left = _left(now, _Kept(None, found, owner, _pins(calls)))
    done = stage == "clear"
    return _Step(
        moved,
        found if done else None,
        fault,
        unsure=stage == "sync",
        left=left,
        torn=stage == "write" and landed > 0,
        seen=0 if done else found,
        whole=whole,
        cuts=_cuts(calls),
    )


def _left(now: bytes | Fault, kept: _Kept) -> _Kept | None:
    """Return what a step left in the owner slot: `kept` with `seen` set to `now`,
    the slot as read back under the lock, or `kept` as it is when `now` is the
    `Fault` of that read. A slot read as 0 holds nothing, and a slot read as a
    value that `_Kept.may_be_last` refuses holds a later write of another holder,
    after every write of the step, so the step left nothing there. Each of these
    returns None. A value the step found counts too, since the step that left it
    may have read it back as another value. Raises nothing."""
    if isinstance(now, Fault):
        return kept
    value = int.from_bytes(now, "little")
    if value == 0 or not kept.may_be_last(value):
        return None
    return kept._replace(seen=value)


def _hold_and_add(
    fd: int,
    path: str,
    fsync: bool,
    owner: int,
    calls: list[_Call],
    hold: Callable[[], None] | None = None,
) -> tuple[int, Fault | None, _Stage, int]:
    """Mark the owner slot of the `fd` of `path` with `owner`, add 1 to the counter,
    `fsync` when `fsync` holds, run `hold` unless None, and clear the slot, as
    `_increment` says, and return the bytes the calls moved, the `Fault` that ended
    the work or None, the `_Stage` it ended at, and the bytes that the failed write
    of that stage landed before its `Fault`, 0 for a read or an `fsync`. `calls`
    gets each call of the mark write and of the clear, as `_slot_write` gives
    them. The counter wraps from 2^64 - 1 to 0, as an unsigned 8-byte field
    does."""
    moved, fault = _slot_write(fd, owner.to_bytes(8, "little"), path, "mark", calls)
    if fault is not None:
        return moved, fault, "mark", moved
    held = pread_at(fd, 8, 0, path)
    if isinstance(held, Fault):
        return moved, held, "read", 0
    moved += len(held)
    count = (int.from_bytes(held, "little") + 1) % (1 << 64)
    wrote, fault = pwrite_full(fd, count.to_bytes(8, "little"), 0, path)
    moved += wrote
    if fault is not None:
        return moved, fault, "write", wrote
    if fsync:
        try:
            os.fsync(fd)
        except OSError as err:
            return moved, classify(err, "fsync", path), "sync", 0
    if hold is not None:
        hold()
    cleared, fault = _slot_write(fd, bytes(8), path, "clear", calls)
    return moved + cleared, fault, "clear", cleared


def _read_counter_file(
    path: str, lock: FdLock | None
) -> tuple[bytes | Fault, Fault | None]:
    """Return up to 17 bytes of the counter file `path`, its counter, its owner
    slot, and one byte more, which only a file longer than those 16 bytes has,
    read by `read_and_close` through a new read-only fd under a shared `lock`, or
    none when `lock` is None, or the `Fault` of the `open`, lock call, or `pread`
    that failed, and the `Fault` of a close that failed, or None. The new `open`
    and the lock make an NFS client revalidate its cache of the file (nfs(5)),
    and a shared lock needs only read access (fcntl(2)). The close drops the
    lock. A lock call with an errno of `_NO_LOCK` before any lock call of the
    rank worked raises `IoError` (kind `io_error`, exit 4)."""

    def read(fd: int) -> bytes | Fault:
        if lock is not None and (locked := lock.call(fd, fcntl.LOCK_SH, path)):
            return locked
        return pread_at(fd, 17, 0, path)

    return read_and_close(path, read)


def _counter_damage(path: str, reached: int, data: bytes) -> str | None:
    """Return why the counter file `path`, which a read got as `data`, holds no
    count, or None when it holds one: its 16 bytes, the counter and its owner
    slot, or none at all when `reached`, the increments that landed on it, is 0,
    since setup creates each counter empty. Raises nothing."""
    if len(data) == 16 or not data and not reached:
        return None
    size = len(data) if len(data) < 16 else "more than 16"
    return f"{path} holds {size} bytes, where the counter and its owner slot take 16"


def _file_state(path: str) -> tuple[int, int] | str:
    """Return the inode and ctime of `path`, or the errno name, such as `ESTALE`,
    of its `stat` that failed, so two readings that both hold a tuple and are
    equal saw the same file unchanged."""
    try:
        st = os.stat(path)
    except OSError as err:
        return errno.errorcode.get(err.errno or 0, f"errno {err.errno}")
    return st.st_ino, st.st_ctime_ns


class StallWatch:
    """Judge whether a wait on a lock that `path` shows has stalled, on `clock`.

    Call `stalled` after each failed try of the wait. The first call starts the
    wait. Once `timeout_ns` has passed since then, the next call reads the inode
    and ctime of `path` with `_file_state`, and so does the first call after each
    further `timeout_ns` from the reading before. `stalled` returns True when a
    reading equals the one before it, so the file did not change over
    `timeout_ns`. A failed `stat` gives no reading and equals nothing, so a stat
    that lands between one holder's unlink and the next holder's create never
    makes a wait look stalled. After a failed `stat` the next call stats again,
    rather than `timeout_ns` later, so such a gap ends at the next try. `stalled`
    also returns True when every `stat` has failed for `timeout_ns`, from the
    first of them, so a `stat` that keeps failing, as one that raises ESTALE or
    EACCES while the lock stays held, ends the wait too. A wait thus ends no
    sooner than 2 x `timeout_ns` after its first failed try. Over NFS the client
    can answer a `stat` from its attribute cache, so two readings show a change
    only when `timeout_ns` exceeds the mount's cache time, as
    `check_wait_timeout` asks. The watch never opens `path`, since closing any
    fd of a file drops the process's POSIX locks on it. `retries` counts the
    calls that returned False, `waited_ns` is the time from the first call to
    the last, and `why` says what ended a wait."""

    def __init__(self, path: str, timeout_ns: int, clock: Clock) -> None:
        self._path = path
        self._timeout_ns = timeout_ns
        self._clock = clock
        self._start: int | None = None
        self._deadline = 0
        self._seen: tuple[int, int] | None = None
        self._misses = 0
        self._missed_at = 0
        self._missed_ns = 0
        self._errno = ""
        self.retries = 0
        self.waited_ns = 0

    def stalled(self) -> bool:
        now = self._clock.now_ns()
        if self._start is None:
            self._start, self._deadline = now, now + self._timeout_ns
        elif now >= self._deadline:
            state = _file_state(self._path)
            if isinstance(state, str):
                if not self._misses:
                    self._missed_at = now
                self._misses, self._errno = self._misses + 1, state
                self._missed_ns = now - self._missed_at
                if self._missed_ns >= self._timeout_ns:
                    self.waited_ns = now - self._start
                    return True
                self._seen = None
            elif state == self._seen:
                self.waited_ns = now - self._start
                return True
            else:
                self._misses = 0
                self._seen, self._deadline = state, now + self._timeout_ns
        self.waited_ns = now - self._start
        self.retries += 1
        return False

    def why(self) -> str:
        """Return what ended the wait once `stalled` returned True, worded to
        follow `which`, as `did not change in 60 s` or `met 61 failed stats of
        lock-0.held in a row over 60 s, the last with ESTALE`."""
        if self._misses and self._missed_ns >= self._timeout_ns:
            return (
                f"met {self._misses} failed stats of {os.path.basename(self._path)} "
                f"in a row over {self._missed_ns / 1e9:.3g} s, the last with "
                f"{self._errno}"
            )
        return f"did not change in {self._timeout_ns / 1e9:g} s"


# Guess: the pause between creates of a lock file that exists starts at 100 us,
# so a short wait ends soon after the holder unlinks, and doubles up to 1 ms, so
# a rank in a deep queue of waiters sends at most about one create per ms.
_EXCL_FIRST_NS = 100_000
_EXCL_MAX_NS = 1_000_000


def _nap(ns: int) -> None:
    """Sleep `ns` nanoseconds with `time.sleep`, which gives up the CPU for the
    whole wait. `precise_sleep`, `RunContext.sleep` in a run, spins through any
    wait of 200,000 ns or less, so a waiter that paused with it would keep one
    CPU busy."""
    time.sleep(ns / 10**9)


def _take_excl(
    held: str,
    timeout_ns: int,
    clock: Clock,
    sleep: Callable[[int], None],
    check_alive: Callable[[], None],
) -> str | Fault | None:
    """Create `held` with `O_CREAT | O_EXCL`, retrying while it exists, and return
    None once the create works, `StallWatch.why` when the rank gives up, worded
    to follow `which`, or the `Fault` of a create that raised ESTALE. Between tries it
    calls `sleep`, `_nap` in a run, first with 100 us and then with twice the
    pause before, at most 1 ms, so a rank that waits long tries once per ms.

    It calls `check_alive`, the job's `Comm.check_alive`, between tries, so a rank
    killed while it holds `held` ends the wait with `RankLost` (kind `rank_lost`)
    once its link closes, instead of never. A holder that is alive but failed to
    remove `held` closes no link, so the wait also ends on the clock: the rank
    gives up when a `StallWatch` of `held` with `timeout_ns` judges the wait
    stalled, after two readings of the file `timeout_ns` apart found the same
    inode and ctime, or after every `stat` of it failed for `timeout_ns`, so no
    sooner than 2 x `timeout_ns` after its first failed try. A file that
    changes hands keeps the rank waiting, so a rank that only loses the race
    never gives up. A server can answer an exclusive create with ESTALE and make
    no file, so that create is a storage error of the op, and a file it did make
    ends every later wait on it as stalled. A create that fails with an errno
    other than EEXIST or ESTALE, or whose close fails, raises `IoError` (kind
    `io_error`, exit 4) naming the call, since the file may exist and stop every
    other rank."""
    watch = StallWatch(held, timeout_ns, clock)
    pause = _EXCL_FIRST_NS
    name = os.path.basename(held)
    while True:
        try:
            fd = os.open(held, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            pass
        except OSError as err:
            fault = classify(err, "open", name)
            if fault.errno == "ESTALE":
                return fault
            raise IoError(f"{fault.text}, so the lock file may stay") from err
        else:
            if (shut := close_fault(fd, name)) is not None:
                raise IoError(f"{shut.text}, so the lock file may stay")
            return None
        check_alive()
        if watch.stalled():
            return watch.why()
        sleep(pause)
        pause = min(2 * pause, _EXCL_MAX_NS)


def _increment_excl(
    counter: str,
    held: str,
    fsync: bool,
    owner: int,
    hold: Callable[[], None] | None,
    take: Callable[[str], str | Fault | None],
    now: Callable[[], int],
) -> tuple[int, _Step]:
    """Take `held` with `take`, a `_take_excl` bound to the rank's clock, sleep,
    and `check_alive`, `_increment` `counter` as `owner` with `hold` through a
    fresh fd, close it, unlink `held` to release, and return `now()` read when
    `take` returned, and the `_Step`. A `take` that gives up returns a step that
    wrote nothing, with what ended the wait as `stalled`. A `take` that returns
    a `Fault`, or an `open` of `counter` that gets a storage error, ends the
    increment unwritten. A `close` that gets one counts as the step's fault, or
    as its `closed` after an earlier fault, and leaves a landed increment
    `unsure`, since the close flushes the write. An unlink of `held` that raises
    ENOENT is the step's `gone`. An unlink that fails otherwise raises `IoError`
    (kind `io_error`, exit 4), with a failed close of `counter` after it, since
    a lock file left behind stops every other rank until it gives up."""
    gave_up = take(held)
    took = now()
    if isinstance(gave_up, Fault):
        return took, _Step(0, None, gave_up)
    if gave_up is not None:
        return took, _Step(0, None, stalled=gave_up)
    shut: Fault | None = None
    gone: Fault | None = None
    try:
        fd = open_fd(counter, os.O_RDWR)
        if isinstance(fd, Fault):
            step = _Step(0, None, fd)
        else:
            try:
                step = _increment(fd, counter, fsync, owner, hold)
            except BaseException as err:  # noqa: BLE001, re-raised with its closes
                raise close_after(err, [(fd, counter)])
            shut = close_fault(fd, counter)
        if shut is not None:
            unsure = step.unsure or step.found is not None
            seen = step.seen if step.found is None else step.found
            if step.fault is None:
                step = step._replace(found=None, fault=shut, unsure=unsure, seen=seen)
            else:
                step = step._replace(found=None, unsure=unsure, seen=seen, closed=shut)
    finally:
        try:
            os.unlink(held)
        except FileNotFoundError as err:
            gone = classify(err, "unlink", os.path.basename(held))
        except OSError as err:
            code = errno.errorcode.get(err.errno or 0, f"errno {err.errno}")
            failed = IoError(
                f"unlink of {os.path.basename(held)} raised {code}, so the lock file "
                "may stay"
            )
            raise (failed if shut is None else close_failed(failed, shut)) from err
    return took, step if gone is None else step._replace(gone=gone)


def check_lock(
    lock_kind: LockKind,
    held: Sequence[int | None],
    slots: Sequence[int | None],
    expected: Sequence[int],
    unsure: Sequence[int],
    overlaps: Mapping[int, Sequence[tuple[int, int]]],
    unjudged: Sequence[int],
    paths: Sequence[str],
    procs: int = 1,
) -> Tally:
    """Judge the exclusion property of `lock_kind` from the value each counter i,
    the file at `paths[i]`, holds and the value its owner slot holds, both None
    when verify could not read them, the ops that incremented it, the `unsure`
    ops whose increment of it may or may not have landed, `overlaps`, the `(i,
    owner)` of each op by contender that found counter i's owner slot holding
    `owner`, and `unjudged`, the ops on each counter whose find of its slot no
    one can judge. Contender w is process `w % procs` of rank `w // procs`.
    `checked` is the increments the ops completed on the counters read, less
    their unjudged ops. Each counter read adds its distance from the range from
    its increments to its increments plus its unsure ops as violations, one per
    lost update, and one more when its owner slot still holds a value, since
    every holder clears it before it releases. An unread counter adds neither,
    and each overlap adds one. The example names the first counter out of its
    range, else the first overlap by contender, else the first slot left
    holding a value, and the counter by its path."""
    read = [
        (i, h, e, e + u)
        for i, (h, e, u) in enumerate(zip(held, expected, unsure))
        if h is not None
    ]
    bad = [
        _range_words(paths[i], h, e, top) for i, h, e, top in read if _lost(h, e, top)
    ]
    bad += [
        f"{_label(w, procs)} took {paths[i]} while {_holder(owner, procs)}"
        for w, seen in sorted(overlaps.items())
        for i, owner in seen
    ]
    marked = [(i, slot) for i, slot in enumerate(slots) if slot]
    bad += [_slot_words(paths[i], slot, procs) for i, slot in marked]
    lost = sum(_lost(h, e, top) for _, h, e, top in read)
    violations = lost + sum(map(len, overlaps.values())) + len(marked)
    checked = sum(e - unjudged[i] for i, _, e, _ in read)
    return Tally(LOCK_PROPERTY[lock_kind], checked, violations, next(iter(bad), None))


def _lost(held: int, expected: int, top: int) -> int:
    """Return the updates a counter that holds `held` lost or gained, its distance
    from the range `expected` to `top`, the increments that landed on it to those
    plus the unsure ones. Raises nothing."""
    return max(expected - held, held - top, 0)


def _range_words(path: str, held: int, expected: int, top: int) -> str:
    """Return the example of the counter file `path` that holds `held`, outside the
    range `expected` to `top`, as `check_lock` words it. Raises nothing."""
    want = expected if expected == top else f"{expected} to {top}"
    return f"{path} holds {held}, expected {want}"


def _slot_words(path: str, slot: int, procs: int) -> str:
    """Return the example of the counter file `path` whose owner slot still holds
    `slot` after the phase, as `check_lock` words it. Raises nothing."""
    return f"{path} owner slot {_slot_text(slot, procs)} after the phase, want 0"


@dataclass
class WaitTally:
    """One contender's lock waits and holds in one phase, where a contender is one
    process that takes the lock. `add` counts one op that took it, and `doc` gives
    what `lock_wait` pools."""

    waits: array[int] = field(default_factory=lambda: array("q"))
    holds: array[int] = field(default_factory=lambda: array("q"))
    window_ns: int = 0
    longest: tuple[int, int, str] | None = None

    def add(self, start_ns: int, wait_ns: int, hold_ns: int, on: str) -> None:
        """Count one op that started `start_ns` after the phase start, waited
        `wait_ns` for the lock of `on`, such as `counter-0`, and then held it for
        `hold_ns`. It only appends between ops, and `doc` buckets after the phase
        window. Raises nothing."""
        self.waits.append(wait_ns)
        self.holds.append(hold_ns)
        self.window_ns = start_ns + wait_ns + hold_ns
        if self.longest is None or wait_ns > self.longest[0]:
            self.longest = (wait_ns, start_ns, on)

    def doc(self) -> dict[str, Any]:
        """Return `acquisitions`, `window_ns`, from the phase start to the end of the
        last op counted, the sums and maxima of the waits and holds, the waits over
        1 s and over 10 s, the start and lock of the longest wait as
        `wait_max_at_ns` and `wait_max_on`, null with no op, and the `wait` and
        `hold` histograms as `log2-linear-32` `HistogramRecord`s."""
        wait_max, at, on = self.longest or (0, None, None)
        return {
            "acquisitions": len(self.waits),
            "window_ns": self.window_ns,
            "wait_sum_ns": sum(self.waits),
            "hold_sum_ns": sum(self.holds),
            "wait_max_ns": wait_max,
            "wait_max_at_ns": at,
            "wait_max_on": on,
            "hold_max_ns": max(self.holds, default=0),
            "waits_over_1s": sum(w > 10**9 for w in self.waits),
            "waits_over_10s": sum(w > 10**10 for w in self.waits),
            "wait": histogram_record(
                Counter(bucket_of(w, SCHEME_BITS) for w in self.waits)
            ),
            "hold": histogram_record(
                Counter(bucket_of(h, SCHEME_BITS) for h in self.holds)
            ),
        }


def lock_wait(lock: str, docs: Sequence[Mapping[str, Any]], procs: int = 1) -> LockWait:
    """Return the `LockWait` of `lock` from the `WaitTally.doc` of each process
    that took part, by rank and then by process, `procs` per rank, whose
    histograms may key their buckets by text, as JSON does. A process with no
    acquisition is no contender and counts in no field. Raises nothing."""
    contenders = [(w, doc) for w, doc in enumerate(docs) if doc["acquisitions"]]

    def pooled(key: str) -> dict[int, int]:
        return pool_histograms(
            {int(b): n for b, n in doc[key]["counts"].items()} for _, doc in contenders
        )

    def upper(counts: Mapping[int, int], p: Fraction) -> int | None:
        bounds = histogram_quantile(counts, p)
        return None if bounds is None else bounds[1]

    waits, holds = pooled("wait"), pooled("hold")
    wait_sum = sum(doc["wait_sum_ns"] for _, doc in contenders)
    busy = wait_sum + sum(doc["hold_sum_ns"] for _, doc in contenders)
    rates = [doc["acquisitions"] / doc["window_ns"] for _, doc in contenders]
    witness = None
    if contenders:
        w, doc = max(contenders, key=lambda t: t[1]["wait_max_ns"])
        n = doc["acquisitions"]
        witness = (
            f"{_label(w, procs)} waited {format_duration(doc['wait_max_ns'])} for "
            f"the lock of {doc['wait_max_on']}, "
            f"{format_duration(doc['wait_max_at_ns'])} into the phase; it took the "
            f"lock {n} time{'' if n == 1 else 's'} in a "
            f"{format_duration(doc['window_ns'])} window"
        )
    return LockWait(
        lock=lock,
        contenders=len(contenders),
        acquisitions=sum(doc["acquisitions"] for _, doc in contenders),
        wait_p50_ns=upper(waits, Fraction(1, 2)),
        wait_p99_ns=upper(waits, Fraction(99, 100)),
        wait_p999_ns=upper(waits, Fraction(999, 1000)),
        wait_max_ns=max((doc["wait_max_ns"] for _, doc in contenders), default=0),
        waits_over_1s=sum(doc["waits_over_1s"] for _, doc in contenders),
        waits_over_10s=sum(doc["waits_over_10s"] for _, doc in contenders),
        hold_p50_ns=upper(holds, Fraction(1, 2)),
        hold_p99_ns=upper(holds, Fraction(99, 100)),
        hold_max_ns=max((doc["hold_max_ns"] for _, doc in contenders), default=0),
        wait_share=wait_sum / busy if busy else None,
        jain_fairness=(
            sum(rates) ** 2 / (len(rates) * sum(x * x for x in rates))
            if len(rates) > 1
            else None
        ),
        starved=sum(
            2 * doc["wait_max_ns"] >= doc["window_ns"] for _, doc in contenders
        ),
        witness=witness,
    )


def judge_lock(
    lock_kind: LockKind,
    held: list[int | None],
    gathered: Sequence[Sequence[Any]],
    slots: Sequence[int | None] | None = None,
    paths: Sequence[str] | None = None,
    procs: int = 1,
) -> tuple[Tally, list[bool]]:
    """Judge the exclusion property of `lock_kind` from `held`, the value verify
    read from each counter, None when unread, `gathered`, what each contender
    kept, as `LockScenario._kept` gives it, by rank and then by process, `procs`
    per rank, `slots`, the value verify read from each counter's owner slot, None
    when unread and every slot unread when `slots` is None, and `paths`, the path
    of each counter, `counter-<i>` when None, and return the `Tally`, with no
    faults, and whether each find, by contender and then in op order, is
    unjudged."""
    uses, unsure, left, torn, seen, cut = list(zip(*gathered))[:6]
    held = list(held)
    # A counter write that failed after part of it landed leaves bytes of two
    # values, so that counter is judged as one left unread.
    for i in {i for counters in torn for i in counters}:
        held[i] = None
    expected = [sum(column) for column in zip(*uses)]
    maybe = [sum(column) for column in zip(*unsure)]
    # The next op finds a value that a failed clear left with no second holder
    # there, but a holder still there gives the same find, and no rank knows when
    # another read the slot. So a find of a value that a step kept on its counter
    # may hold, a step not after the finder by _after, is unjudged, counted under
    # RESIDUE and, when its increment counts in checked, left out of it, and every
    # other find is an overlap. The run already fails with the storage error of
    # the op that kept the value.
    kept: dict[int, list[_Kept]] = {}
    for marks in left:
        for i, mark in marks:
            back, found, owner, pins = mark
            kept.setdefault(i, []).append(_Kept(back, found, owner, pins))
    finds = [(r, *find) for r, got in enumerate(seen) for find in got]
    cuts = [(i, owner, parts) for got in cut for i, owner, parts in got]
    judged = _unjudged_finds([(i, o, f, w) for _, i, o, f, _, w in finds], kept, cuts)
    overlaps: dict[int, list[tuple[int, int]]] = {}
    unjudged = [0] * len(held)
    for (r, i, o, _, counted, _), ambiguous in zip(finds, judged):
        if ambiguous:
            unjudged[i] += counted
        else:
            overlaps.setdefault(r, []).append((i, o))
    # Verify reads each slot after every op, so a value that a kept step on its
    # counter may have left there as its last writer comes from that step, whose
    # storage error already fails the run, and the slot is judged as clear.
    left_in: list[int | None] = [None] * len(held) if slots is None else list(slots)
    for i, slot in enumerate(left_in):
        if slot and _left_by(slot, kept.get(i, ())):
            left_in[i] = 0
    names = [f"counter-{i}" for i in range(len(held))] if paths is None else paths
    tally = check_lock(
        lock_kind, held, left_in, expected, maybe, overlaps, unjudged, names, procs
    )
    return tally, judged


def _left_by(slot: int, steps: Iterable[_Kept]) -> bool:
    """Return whether one of `steps`, kept steps of one counter, may have left its
    owner slot holding `slot` as the last to write it: one that read the slot back
    as `slot`, or whose read back failed and whose last writes `slot` may hold.
    Raises nothing."""
    return any(
        k.seen == slot if k.seen is not None else k.may_be_last(slot) for k in steps
    )


def _holder(value: int, procs: int = 1) -> str:
    """Return who held the lock by `value`, the owner slot an op found: `<contender>
    held it`, named by `_label` among `procs` processes per rank, for an
    `owner_mark`, else `the slot held <value in hex>`. Raises nothing."""
    op = _mark_op(value)
    if op is None:
        return f"the slot held {value:#x}"
    return f"{_label(op[0], procs)} held it"


def _slot_text(value: int, procs: int = 1) -> str:
    """Return what an owner slot that verify read as `value` shows: `names
    <contender>`, named by `_label` among `procs` processes per rank, for an
    `owner_mark`, else `holds <value in hex>`. Raises nothing."""
    op = _mark_op(value)
    return f"holds {value:#x}" if op is None else f"names {_label(op[0], procs)}"


def _gave_up(stalled: Sequence[str | None]) -> tuple[str, int] | None:
    """Return the message and lowest rank that fail a run in which ranks gave up
    on a lock file, from each rank's account of its wait, such as `lock-0.held,
    which did not change in 60 s`, None for a rank that did not, or None when no
    rank did."""
    ranks = [(r, what) for r, what in enumerate(stalled) if what is not None]
    if not ranks:
        return None
    r, what = ranks[0]
    return f"lock waits given up: {len(ranks)}, first rank {r} on {what}", r


def _no_defect(_: object) -> None:
    """Judge a read that can show no defect, such as a `coord.lock` op that met no
    storage error, as one that holds. Raises nothing."""


def _defect(words: str | None) -> str | None:
    """Return `words`, the defect that the caller of a `Check.read` found in the
    read, or None for a read that holds. Raises nothing."""
    return words


class LockParams(ParamsBase):
    """The params of `coord.lock`."""

    added_at_defaults: ClassVar[Mapping[int, Mapping[str, Any]]] = {
        7: {"procs_per_rank": 1}
    }

    lock_kind: LockKind = "fcntl"
    """`fcntl` locks the counter's fd with `fcntl.lockf`, `flock` with `fcntl.flock`,
    and `excl_file` creates `lock-<i>.held` with `O_EXCL`."""
    lock_files: PositiveInt = 1
    """Counters, each behind its own lock."""
    ops_per_rank: PositiveInt = 1_000_000_000
    """Locked increments each rank makes, one op each, dealt to its
    `procs_per_rank` processes in turn, a cap when `duration_s` is set, above what
    a rank on tmpfs makes in 300 s."""
    duration_s: PositiveSeconds | None = 300.0
    """Seconds after which each rank starts no new locked increment, the
    stonewall. An increment waiting for the lock then waits until it takes it, or
    under `excl_file` gives up as `timeout_s` says, so a rank can stop long after
    the stonewall. Null runs every op."""
    durability: Literal["close", "fsync"] = "close"
    """`fsync` syncs the counter before each release, and `close` adds nothing."""
    timeout_s: PositiveSeconds = 90.0
    """Applies to `excl_file` only. Seconds between two readings of the inode and
    ctime of a `lock-<i>.held` that a rank waits on. The first comes `timeout_s`
    after the rank's first failed create, and the rank gives up when a reading
    equals the one before it, so after waiting at least 2 x `timeout_s`, which
    fails the run. A `stat` that fails gives no reading, and the next try stats
    again. When every `stat` fails for `timeout_s`, the wait ends too. On NFS it
    must exceed the mount's attribute cache time, the larger of `acregmax` and
    `acdirmax`, 60 s by default (nfs(5)), or two readings could return the same
    cached attributes while other ranks take the file, so setup raises
    `ContextConflict` (exit 2) when it does not. The default is above that
    60 s."""
    hold_ms: Annotated[float, Field(ge=0, le=60_000)] = 0.0
    """Milliseconds each holder keeps the lock after it updates the counter and
    applies `durability`, and before it clears the owner slot and releases. It
    stands for work done under a lock, such as rewriting a queue file. At most
    60000."""
    procs_per_rank: Annotated[int, Field(ge=1, le=64)] = 1
    """Processes per rank that take the lock, 1 by default. With 2 or more, the
    rank forks that many processes during setup and deals its ops to them in turn.
    Each opens the counters itself, so it is its own lock owner under `fcntl` and
    holds its own open file under `flock`. The rank runs no op itself. Processes
    of one rank share one client, so the wait fields compare handoffs within a
    client with handoffs across clients. At most 64, and above 1 only with
    `lock_kind` `fcntl` or `flock`."""

    @model_validator(mode="after")
    def _procs_lock(self) -> LockParams:
        if self.procs_per_rank > self.ops_per_rank:
            raise ValueError(
                "procs_per_rank must not exceed ops_per_rank, got "
                f"{self.procs_per_rank} and {self.ops_per_rank}, so every process "
                "takes the lock"
            )
        if self.procs_per_rank > 1 and self.lock_kind == "excl_file":
            raise ValueError(
                "procs_per_rank above 1 needs lock_kind fcntl or flock, because a "
                "forked excl_file holder that dies keeps lock-<i>.held and stalls "
                "every other contender"
            )
        return self


class LockScenario:
    """Check for lost updates under a lock.

    Every rank opens each counter file `counter-<i>` in setup. Under `fcntl` and `flock`
    it keeps the file open, and under `excl_file` it closes it at once. In the
    phase `lock` an op takes the `lock_kind` lock, by `fcntl.lockf`, `fcntl.flock`, or
    an exclusive create of `lock-<i>.held`, marks the counter's owner slot with its rank
    and op number, `pread`s the counter and `pwrite`s it plus one, applies `durability`,
    sleeps `hold_ms`, clears the slot, and releases. With `procs_per_rank` above 1 each
    forked process is a contender of its own. In verify rank 0 reopens each counter,
    takes a shared lock of `lock_kind`, none under `excl_file`, and reads the counter
    and the slot. The property is `fcntl_exclusion`, `flock_exclusion`, or `excl_create`
    by `lock_kind`. Each lost update is one violation, and so is each op that found
    another holder's mark and each counter whose slot still holds a value. Under
    `excl_file` so is each release whose unlink of `lock-<i>.held` raises ENOENT,
    since only a holder's release removes that file during the phase, and a create
    of it that raises ESTALE fails only its op, as a storage error. A promised
    violation, or a counter that is not 16 bytes once an op reached it, fails the run
    with `verify_mismatch` (exit 4). ENOSYS, EOPNOTSUPP, or ENOLCK from a lock call
    before any lock worked, or any other failed create or unlink of a `lock-<i>.held`
    file, fails the run with `io_error` (exit 4). A wait on `lock-<i>.held` given up
    fails the run with `scenario_error` (exit 4).

    See the benchmark page.
    """

    name: ClassVar[str] = "coord.lock"
    version: ClassVar[int] = 18
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one locked increment that met no storage error",
        synchronized=False,
        param_scale={"ops_per_rank": "per_rank"},
    )
    Params = LockParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self._fds: list[HeldFd] = []
        self._lock = FdLock("flock")
        self._excl: list[tuple[str, str]] = []
        self._uses: list[int] = []
        self._unsure: list[int] = []
        self._opened: list[tuple[int, int]] = []
        self._left: list[tuple[int, _Kept]] = []
        self._torn: list[int] = []
        self._overlaps: list[tuple[int, int, int, bool, bool]] = []
        self._cuts: list[tuple[int, int, list[tuple[int, list[int]]]]] = []
        self._attempts = 0
        self._check: Check | None = None
        self._gone: PropertyCheck | None = None
        self._faults = FaultTally()
        self._waits = WaitTally()
        self._contender = 0
        self._ops = 0
        self._label = ""
        self._workers: Workers | None = None
        self._states: list[dict[str, Any]] = []
        self._stalled: str | None = None

    def phases(self, params: LockParams) -> list[PhaseSpec]:
        return _phase("lock", params.ops_per_rank, params.duration_s)

    def _contend(self, params: LockParams, rank: int, k: int) -> None:
        """Make this process contender `rank * procs_per_rank + k`, which runs its
        share of the rank's ops, one in every `procs_per_rank` from the k-th, as its
        own ops 0, 1, and so on, op n on counter (contender + n) mod `lock_files`."""
        procs = params.procs_per_rank
        self._contender = rank * procs + k
        self._ops = len(range(k, params.ops_per_rank, procs))
        self._label = _label(self._contender, procs)

    def setup(self, ctx: RunContext, params: LockParams) -> None:
        check_shared_mounts(ctx.rank, ctx.mounts, self.name)
        if params.lock_kind == "excl_file":
            check_wait_timeout(ctx.mounts, params.timeout_s, self.name)
        ctx.record_data(IoMode.BUFFERED, Durability(params.durability), None)
        (phase,) = self.phases(params)
        self._check = ctx.check(phase.name, unit="ops")
        self._uses = [0] * params.lock_files
        self._unsure = [0] * params.lock_files
        self._opened = [(0, 0)] * params.lock_files
        if params.lock_kind != "excl_file":
            self._lock = FdLock(params.lock_kind)
        workdir = ctx.workdir
        self._excl = [
            (f"{workdir}/counter-{i}", f"{workdir}/lock-{i}.held")
            for i in range(params.lock_files)
        ]
        for counter, _ in self._excl:
            fd = os.open(counter, os.O_RDWR | os.O_CREAT, 0o644)
            if params.procs_per_rank == 1 and params.lock_kind != "excl_file":
                self._fds.append(HeldFd(counter, fd))
            else:
                # Each contender opens the counters itself, so the rank holds none
                # at the fork, whose close in a contender it would not see.
                # Each excl_file op opens its counter afresh, and the Linux NFS client
                # keeps the cached data of a file it holds open for writing
                # (fs/nfs/inode.c), so a held fd would hide other clients' increments
                # from that open.
                close_named(fd, counter)
        if ctx.rank.rank == 0:
            ctx.read_set("verify", [counter for counter, _ in self._excl])
        rank = ctx.rank.rank
        if params.procs_per_rank == 1:
            self._contend(params, rank, 0)
            return

        def init(k: int) -> None:
            # fcntl(2) record locks belong to a process and flock(2) locks to an
            # open file description, so each process opens the counters itself.
            self._contend(params, rank, k)
            self._fds = [HeldFd(c, os.open(c, os.O_RDWR)) for c, _ in self._excl]

        def report() -> dict[str, Any]:
            assert self._check is not None
            # Closed here and not by Workers after the report, so a close that
            # fails moves the increments made through its fd, those since the
            # contender last opened the counter, to unsure before the report
            # gives them. Under fsync each of them was synced before its slot
            # clear, so a failed close leaves them counted.
            for i, counter in enumerate(self._fds):
                if (fault := counter.drop()) is not None:
                    where = f"{self._label} counter-{i} close"
                    self._faults.add(where, fault)
                    self._check.met(fault, where)
                    if params.durability == "fsync":
                        continue
                    uses, finds = self._opened[i]
                    self._unsure[i] += self._uses[i] - uses
                    self._uses[i] = uses
                    for index in range(finds, len(self._overlaps)):
                        counter_i, found, owner, _, whole = self._overlaps[index]
                        if counter_i == i:
                            self._overlaps[index] = (i, found, owner, False, whole)
            self._judge_landed()
            return self._state()

        self._workers = Workers(
            params.procs_per_rank, lambda k: f"contender {k} of rank {rank}"
        )
        self._workers.start(
            ctx,
            self.phases(params),
            init,
            lambda phase, rec: self._run_ops(phase, ctx, params, rec),
            report,
        )

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: LockParams, rec: Recorder
    ) -> None:
        if self._workers is None:
            # Queued before the ops, so a phase that raises still keeps the raw doc.
            ctx.defer_call(functools.partial(self._keep_raw, ctx))
            try:
                self._run_ops(phase, ctx, params, rec)
            finally:
                ctx.defer_call(self._judge_landed)
            return
        # Queued after `Workers.run_phase`, which defers the end of the phase that
        # takes the contenders' reports once it has released them.
        try:
            self._workers.run_phase(ctx, phase, rec)
        finally:
            ctx.defer_call(functools.partial(self._keep_raw, ctx))

    def _run_ops(
        self, phase: PhaseSpec, ctx: RunContext, params: LockParams, rec: Recorder
    ) -> None:
        fsync = params.durability == "fsync"
        hold = None
        if params.hold_ms:
            hold = functools.partial(ctx.sleep, round(params.hold_ms * 10**6))
        now = ctx.clock.now_ns
        names = [f"counter-{i}" for i in range(params.lock_files)]
        take = functools.partial(
            _take_excl,
            timeout_ns=round(params.timeout_s * 10**9),
            clock=ctx.clock,
            sleep=_nap,
            check_alive=ctx.comm.check_alive,
        )
        w = self._contender
        for n in op_range(self._ops, phase, ctx):
            i = (w + n) % params.lock_files
            owner = owner_mark(w, n)
            if self._fds and self._fds[i].fd is None:
                # This op opens counter i again, so the close of the new fd
                # judges only the ops from here.
                self._opened[i] = (self._uses[i], len(self._overlaps))
            with rec.op(0) as op:
                if params.lock_kind == "excl_file":
                    took, step = _increment_excl(
                        *self._excl[i], fsync, owner, hold, take, now
                    )
                else:
                    took, step = self._locked_increment(i, fsync, owner, hold, now)
                op.set_bytes(step.moved)
                if step.stalled:
                    op.discard()
                elif step.fault is not None:
                    op.fail(step.fault.errno)
            if step.stalled:
                # The file stays, so the rank stops rather than wait on it again.
                self._stalled = f"lock-{i}.held, which {step.stalled}"
                break
            if step.fault is None:
                start = op.t0_ns - rec.t0_ns
                self._waits.add(start, took - op.t0_ns, op.t1_ns - took, names[i])
            where = f"{self._label} counter-{i} op {n}"
            if step.gone is not None:
                if self._gone is None:
                    gone = frozenset({"unlink ENOENT"})
                    self._gone = ctx.check(
                        phase.name, "excl_create", evidence=gone, unit="ops"
                    )
                self._gone.met(step.gone, where)
            self._keep_step(where, i, owner, step)

    def _keep_step(self, where: str, i: int, owner: int, step: _Step) -> None:
        """Keep for verify what the op named `where`, which marked counter i's slot
        with `owner`, did, as `step`, and record its storage errors in the phase's
        check: one that kept its increment from landing as leaving the op
        unjudged, one met after the increment landed as a fault, and a close of
        the counter's fd that failed as a fault."""
        self._attempts += 1
        if step.fault is not None:
            assert self._check is not None
            if step.found is None:
                # Part of an 8-byte slot or counter proves no holder or count.
                self._check.read(
                    step.fault, _no_defect, where, prefix=prefix_proves_nothing
                )
            else:
                self._check.met(step.fault, where)
            self._check.met(step.closed, where)
            for fault in (step.fault, step.closed):
                if fault is not None:
                    self._faults.add(where, fault)
        self._unsure[i] += step.unsure
        if step.left is not None:
            self._left.append((i, step.left))
        if step.torn:
            self._torn.append(i)
        self._uses[i] += step.found is not None
        # An op that read the slot saw it as a holder, whether or not its
        # increment then completed, so a value it found counts either way.
        if found := step.seen if step.found is None else step.found:
            counted = step.found is not None
            self._overlaps.append((i, found, owner, counted, step.whole))
        if step.cuts:
            self._cuts.append((i, owner, list(step.cuts)))

    def _judge_landed(self) -> None:
        """Record each op of this contender whose increment landed as judged in the
        phase's check, after `t1`, so the window holds no bookkeeping."""
        assert self._check is not None
        for _ in range(sum(self._uses)):
            self._check.read(None, _no_defect)

    def _kept(self) -> tuple[Any, ...]:
        """Return what this contender kept for verify, in the order `judge_lock`
        takes it, then its fault doc and what ended a wait it gave up."""
        return (
            self._uses,
            self._unsure,
            self._left,
            self._torn,
            self._overlaps,
            self._cuts,
            self._faults.doc(),
            self._stalled,
        )

    def _locked_increment(
        self,
        i: int,
        fsync: bool,
        owner: int,
        hold: Callable[[], None] | None,
        now: Callable[[], int],
    ) -> tuple[int, _Step]:
        """Take the rank's `FdLock` on the held fd of counter i, opened again when an
        op dropped it, `_increment` the counter as `owner` with `hold`, release, and
        return `now()` read when the lock call returned, which only a step with no
        fault uses, and the `_Step`, whose fault is the first of the `open`, the lock
        call, the increment, and the unlock call. A step with a fault drops the fd
        after the release, so the next op on counter i opens it again and the ops
        after the error are checked as the ops before it. The close also drops a
        lock that a failed unlock left held. A close that fails is the step's
        `closed`, and after a landed increment it leaves the increment unsure, since
        the close flushes the write. An increment that raises drops the fd before
        the error propagates, so the close releases the lock that other contenders
        wait on, and a close that fails joins the error by `close_failed`."""
        held = self._fds[i]
        fd = held.get()
        if isinstance(fd, Fault):
            return -1, _Step(0, None, fd)
        locked = self._lock.call(fd, fcntl.LOCK_EX, held.path)
        if locked is not None:
            return -1, _Step(0, None, locked, closed=held.drop())
        took = now()
        try:
            step = _increment(fd, held.path, fsync, owner, hold)
        except BaseException as err:  # noqa: BLE001, re-raised with its close
            shut = held.drop()
            raise err if shut is None else close_failed(err, shut)
        unlocked = self._lock.call(fd, fcntl.LOCK_UN, held.path)
        fault = step.fault or unlocked
        if fault is None:
            return took, step
        shut = held.drop()
        if shut is not None and step.found is not None:
            step = step._replace(found=None, unsure=True, seen=step.found)
        return took, step._replace(fault=fault, closed=shut)

    def _state(self) -> dict[str, Any]:
        """Return what verify gathers of this process's ops: `kept`, its `_kept`,
        `attempts`, and `waits`, the `WaitTally.doc` of the ops that met no
        storage error, which buckets every wait, so it runs after the phase
        window."""
        return {
            "kept": self._kept(),
            "attempts": self._attempts,
            "waits": self._waits.doc(),
        }

    def _keep_raw(self, ctx: RunContext) -> None:
        """Keep the `_state` of each contender of the rank for verify, and the
        rank's raw doc of `lock`: `attempts`, its ops, `increments`, those that
        completed, the `FaultTally.doc` fields of the storage errors that ended the
        rest, and the `WaitTally.doc` fields of the ops that met none, or with
        `procs_per_rank` above 1, those of each process under `contenders` when
        every contender reported."""
        if self._workers is None:
            self._states = [self._state()]
        elif (reports := self._workers.complete_reports()) is None:
            return
        else:
            self._states = reports
        docs = [
            {"attempts": s["attempts"], "increments": sum(s["kept"][0])}
            | s["kept"][6]
            | s["waits"]
            for s in self._states
        ]
        ctx.keep_raw("lock", docs[0] if self._workers is None else {"contenders": docs})

    def exchange(self, ctx: VerifyContext, params: LockParams) -> Json:
        """Return what rank 0's verify needs from this rank before it judges a
        counter it reads: for each contender of the rank, the first four parts of
        its `_kept`, its increments and its unsure ops on each counter, the steps it
        kept whose clear and the clear after it failed, and the counters whose
        write it tore."""
        return [list(state["kept"][:4]) for state in self._states]

    def verify(self, ctx: VerifyContext, params: LockParams) -> Json:
        """Return what rank 0's `judge` needs from this rank: `states`, the
        `_state` of each contender of the rank. Rank 0 first reads each counter
        again and adds `held`, the count of each, `slots`, its owner slot,
        `faults`, the storage errors of those reads by `Fault.key`, and
        `recorded`, the violations its check recorded, as `_read_counters` gives
        them, and `paths`, the counters' paths."""
        doc: dict[str, Any] = {"states": self._states}
        if ctx.rank.rank == 0:
            held, slots, faults, recorded = self._read_counters(ctx, params)
            paths = [counter for counter, _ in self._excl]
            doc |= {"held": held, "slots": slots, "faults": faults, "paths": paths}
            doc["recorded"] = recorded
        return doc

    def _read_counters(
        self, ctx: VerifyContext, params: LockParams
    ) -> tuple[list[int | None], list[int | None], dict[str, int], int]:
        """Read each counter again by path, through a new fd under a shared lock of
        `lock_kind`, none under `excl_file`, whose ops need no lock support from
        the mount, and return the count and the owner slot of each, both None for
        a counter whose read met a storage error or that holds no count, the
        storage errors of the reads and their closes by `Fault.key`, and the
        violations that its check of the lock's property recorded. Each read is
        judged as it is made, with every rank's share from `exchange`: a counter
        whose bytes are not its 16 once an op reached it is wrong data, as
        `_counter_damage` words it, and the storage error of a read or a close is
        a fault of verify. With every rank's share, a check of the lock's
        property records a count outside its range, and a slot that still holds
        a value that no kept step of the counter may have left, each as one
        violation, as `check_lock` words it, in the `Check.read` of the counter,
        which the storage error of verify counts once, as `counters`. It judges
        no counter that holds, since only `judge` sees the overlaps. A read
        whose only violation is a slot left is judged after the others, also
        when a later read raises, so the check's first violation is a count out
        of range when there is one, as in `check_lock`'s example. A read that
        raises counts as skipped with every counter read after it
        (`Check.planned`). Without every rank's share no count or slot is judged,
        and only increments that landed decide whether an empty counter was
        reached."""
        shares = list(ctx.shared)
        known = None not in shares
        kept = [part for share in shares if share is not None for part in share]
        files = params.lock_files
        reached = [sum(c) for c in zip(*(k[0] for k in kept))] if kept else [0] * files
        maybe = [sum(c) for c in zip(*(k[1] for k in kept))] if kept else [0] * files
        torn = {i for k in kept for i in k[3]}
        left: dict[int, list[_Kept]] = {}
        for k in kept:
            for i, (back, found, owner, pins) in k[2]:
                left.setdefault(i, []).append(_Kept(back, found, owner, pins))
        check = ctx.check("verify", unit="counters")
        holds: list[PropertyCheck] = []
        shared = None if params.lock_kind == "excl_file" else self._lock
        held: list[int | None] = []
        slots: list[int | None] = []
        faults: Counter[str] = Counter()
        recorded = 0
        marked: list[tuple[bytes, Callable[[bytes], str | None], str, list[str]]] = []

        def judge(
            got: bytes | Fault,
            damage: Callable[[bytes], str | None],
            where: str,
            words: Sequence[str],
        ) -> None:
            if words and not holds:
                prop = LOCK_PROPERTY[params.lock_kind]
                holds.append(ctx.check("verify", prop, unit="counters"))
            also = [(holds[0], w, _defect) for w in words]
            # Verify needs a whole read to judge the counter and its slot.
            check.read(got, damage, where, also=also, prefix=prefix_proves_nothing)

        with check.planned(len(self._excl)):
            try:
                for i, (path, _) in enumerate(self._excl):
                    got, shut = _read_counter_file(path, shared)
                    where = f"verify counter-{i}"
                    faults.update(f.key for f in (got, shut) if isinstance(f, Fault))
                    damage = functools.partial(_counter_damage, path, reached[i])
                    if isinstance(got, Fault) or damage(got) is not None:
                        held.append(None)
                        slots.append(None)
                        judge(got, damage, where, [])
                        check.met(shut, where)
                        continue
                    value = int.from_bytes(got[:8], "little")
                    slot = int.from_bytes(got[8:], "little")
                    held.append(value)
                    slots.append(slot)
                    words: list[str] = []
                    lost = False
                    if known and i not in torn:
                        top = reached[i] + maybe[i]
                        lost = _lost(value, reached[i], top) > 0
                        if lost:
                            words.append(_range_words(path, value, reached[i], top))
                        if slot and not _left_by(slot, left.get(i, ())):
                            words.append(_slot_words(path, slot, params.procs_per_rank))
                    recorded += len(words)
                    if words and not lost:
                        marked.append((got, damage, where, words))
                    else:
                        judge(got, damage, where, words)
                    check.met(shut, where)
            finally:
                for later in marked:
                    judge(*later)
        return held, slots, dict(sorted(faults.items())), recorded

    @staticmethod
    def judge(ctx: JudgeContext, params: LockParams, docs: Sequence[Json]) -> None:
        """Judge the lock's property from every rank's doc as `judge_lock` does,
        with rank 0's counts and slots, and keep its tally, with the storage
        errors of the ops and of rank 0's reads, and the lock waits of phase
        `lock` as its hazards. Then raise `ScenarioError` (`scenario_error`, exit
        4) when a rank gave up a wait on `lock-<i>.held`."""
        lead = docs[0]
        ranks = [doc["states"] for doc in docs]
        states = [state for mine in ranks for state in mine]
        kept = [state["kept"] for state in states]
        tally, judged = judge_lock(
            params.lock_kind,
            lead["held"],
            kept,
            lead["slots"],
            lead["paths"],
            params.procs_per_rank,
        )
        faults: Counter[str] = Counter(lead["faults"])
        for state in states:
            faults.update(state["kept"][6]["faults"])
        if residue := sum(judged):
            faults[RESIDUE] = residue
        # Rank 0's verify recorded one violation and one judged counter for each
        # count out of range and each slot left, so the tally keeps the rest.
        recorded = lead["recorded"]
        ctx.tally(
            tally._replace(
                checked=max(tally.checked - recorded, 0),
                violations=tally.violations - recorded,
                faults=dict(sorted(faults.items())),
            )
        )
        stalled = [
            next((s["kept"][7] for s in mine if s["kept"][7]), None) for mine in ranks
        ]
        failed = _gave_up(stalled)
        kind, files = params.lock_kind, params.lock_files
        lock = f"{kind} locks of {files} counters"
        if files == 1:
            lock = f"{kind} lock of counter-0"
        waits = lock_wait(
            lock, [state["waits"] for state in states], params.procs_per_rank
        )
        ctx.record_hazards("lock", PhaseHazards(lock_wait=waits))
        if failed is not None:
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, failed[0], rank=failed[1])

    def release(self, ctx: RunContext, params: LockParams) -> None:
        stop = [] if self._workers is None else [partial(self._workers.stop, ctx)]
        call_each([*stop, partial(close_all, self._fds)])

    def teardown(self, ctx: RunContext, params: LockParams) -> None:
        remove_shared(
            ctx,
            *(f"counter-{i}" for i in range(params.lock_files)),
            *(f"lock-{i}.held" for i in range(params.lock_files)),
        )


_STAMP = struct.Struct("<QQ16s")
"""Two counters, a replaced file's writer and version or an appended record's rank
and sequence number, then the 16-byte blake2b digest of the counters and the body
after the stamp, so a header torn from its body fails the digest."""


def _sealed(a: int, b: int, body: bytes) -> bytes:
    """Return the stamp of counters `a` and `b`, then `body`."""
    counters = struct.pack("<QQ", a, b)
    return counters + blake2b(counters + body, digest_size=16).digest() + body


def _seal_holds(data: memoryview | bytes) -> bool:
    """Return whether the digest in the stamp at the start of `data` matches the
    stamp's counters and the rest of `data`."""
    digest = blake2b(data[:16], digest_size=16)
    digest.update(data[_STAMP.size :])
    return digest.digest() == bytes(data[16 : _STAMP.size])


Miss = Literal["short file", "long file", "bad header", "digest mismatch", "wrong file"]
"""Why the bytes of a `coord.replace` read hold no version, `wrong file` for bytes
whose digest holds but whose body another file or tree member's seed draws, or
why the size that a lookup by `stat` or `open` found is not `file_size`."""

PRESENT: Final = "present"
"""What a `coord.replace` lookup by `stat` or `open` got when it found the file at
`file_size` bytes, which shows no version."""

FileObs = int | Miss | Literal["present"] | Fault
"""What one `coord.replace` file op got: the version it read, why its bytes or size
hold none, `PRESENT`, or the `Fault` of the storage error that ended it, a
`CutFile` when the bytes before it start a version. The checks count
an ESTALE in `no_estale`, a path lookup's ENOENT as a missing file in
`atomic_replace`, a `CutFile` that names a version below an earlier
read's as an older version in `atomic_replace`, and leave out any
other fault, which the reader's `FaultTally` names."""


def _judged_read(got: object) -> bool:
    """Return whether the checks of a `coord.replace` reader judge `got`, what one
    read got: anything but a fault other than an ESTALE or a path lookup's
    ENOENT. Raises nothing."""
    return not isinstance(got, Fault) or got.errno == "ESTALE" or missing(got)


_HEAD = 16
"""The bytes of a `coord.replace` body that `_version` compares with those its own
seed draws first, enough to tell one file's body from another's."""


def _version(
    view: memoryview,
    got: int,
    writer: int,
    replaces: int,
    seed: int,
    key: tuple[int, int],
) -> int | Miss:
    """Return the version a read of `got` bytes into `view` holds, or why it is torn.
    `view` is one byte longer than a version, so a read that fills it found a file
    longer than any version. Bytes whose digest holds are `wrong file` unless the
    first `_HEAD` bytes of the body are those `_body` draws for `seed`, `writer`,
    and `key`, the file or tree index and the file index in the tree, at that
    version, so a valid version of another file is not taken for one of this
    file's."""
    size = len(view) - 1
    if got < size:
        return "short file"
    if got > size:
        return "long file"
    owner, version, _ = _STAMP.unpack_from(view)
    if owner != writer or version > replaces:
        return "bad header"
    if not _seal_holds(view[:size]):
        return "digest mismatch"
    head = _body(seed, writer, key[0], version, key[1], _HEAD)
    if view[_STAMP.size : _STAMP.size + _HEAD] != head:
        return "wrong file"
    return int(version)


Held = dict[tuple[int, int], tuple[bytes, int]]
"""For each file a `coord.replace` reader judges, keyed by file or tree index and
then file index in the tree, 0 for a file, the bytes of the last read of it that
held a version whole, and that version."""


def _held_version(
    view: memoryview,
    got: int,
    writer: int,
    replaces: int,
    seed: int,
    held: Held,
    key: tuple[int, int],
) -> int | Miss:
    """Return `_version(view, got, writer, replaces, seed, key)`, but judge a read
    whose bytes equal those kept in `held` under `key` by that byte compare,
    without the digest, since the same bytes hold the same version. Keep under
    `key` the bytes and version of each read that held a version, so a reader
    digests each version of a file once, and a torn or new read once each, however
    often it reads the file, and `held` takes one file's bytes for each key."""
    size = len(view) - 1
    if got != size:
        return _version(view, got, writer, replaces, seed, key)
    data = bytes(view[:size])
    kept = held.get(key)
    if kept is not None and kept[0] == data:
        return kept[1]
    result = _version(view, got, writer, replaces, seed, key)
    if isinstance(result, int):
        held[key] = (data, result)
    return result


ReplaceKind = Literal["missing", "estale", "torn", "older"]
"""How a judged `coord.replace` read violated a check or was wrong data: a path
lookup's ENOENT, an ESTALE, bytes that hold no version, or a version older than
one the reader read before."""


def _violation(
    where: str, got: FileObs, n: int, below: int | None
) -> tuple[ReplaceKind, str]:
    """Return the kind and the example of read `n` of the file that `where` names,
    which got `got`, a judged fault, a `Miss`, or a version less than `below`, the
    highest version the reader read of the file before it."""
    if isinstance(got, Fault):
        kind: ReplaceKind = "estale" if got.errno == "ESTALE" else "missing"
        return kind, f"{where}: {got.text} on read {n}"
    if isinstance(got, str):
        return "torn", f"{where}: {got} on read {n}"
    return "older", f"{where}: version {got} after {below}"


class ReplaceWitness(NamedTuple):
    """The first read of one `ReplaceKind` in a `coord.replace` reader's log:
    `text`, its example as `check_replace` words it, the versions of the reader's
    last read of that file before it and its first read after it that held one,
    and the inodes of its last lookup of that file before it and its first after
    it that found one, each None when there is none."""

    text: str
    version_before: int | None
    version_after: int | None
    ino_before: int | None
    ino_after: int | None


def replace_witnesses(
    reader: int,
    log: Sequence[tuple[int, FileObs]],
    root: str,
    inodes: Sequence[int | None],
) -> tuple[dict[ReplaceKind, int], dict[ReplaceKind, ReplaceWitness]]:
    """Return how many reads of `log`, reader `reader`'s reads in order, each the
    index of a file in `root` and what the read got, violated a check or were wrong
    data, counted by kind with every kind present, and the first read of each kind as a
    `ReplaceWitness`, whose inodes come from `inodes`, the inode each read of `log`
    found, None for a read that found none. The reads are judged and numbered as
    `check_replace` judges and numbers them, so a read whose fault has another
    errno counts in no kind."""
    kinds: dict[ReplaceKind, int] = dict.fromkeys(get_args(ReplaceKind), 0)
    first: dict[ReplaceKind, tuple[int, str]] = {}
    floors: dict[int, Floor] = {}
    count: Counter[int] = Counter()
    for n, (i, got) in enumerate(log):
        if isinstance(got, Fault) and not _judged_read(got):
            continue
        count[i] += 1
        below = None
        if isinstance(got, int):
            below = floors.setdefault(i, Floor(-1)).see(got)
            if below is None:
                continue
        if got == PRESENT:
            continue
        where = f"reader {reader} {root}/f{i}"
        kind, text = _violation(where, got, count[i], below)
        kinds[kind] += 1
        first.setdefault(kind, (n, text))
    versions = [got if isinstance(got, int) else None for _, got in log]
    witnesses = {
        kind: ReplaceWitness(
            text,
            _value_at(log, versions, n, -1),
            _value_at(log, versions, n, 1),
            _value_at(log, inodes, n, -1),
            _value_at(log, inodes, n, 1),
        )
        for kind, (n, text) in first.items()
    }
    return kinds, witnesses


def _value_at(
    log: Sequence[tuple[int, FileObs]], values: Sequence[int | None], n: int, step: int
) -> int | None:
    """Return the first of `values`, one per read of `log`, that is not None and
    belongs to a read of the file of read n, walking from read n + `step` by
    `step`, back for -1 and on for 1, or None."""
    end = -1 if step < 0 else len(log)
    for m in range(n + step, end, step):
        if log[m][0] == log[n][0] and values[m] is not None:
            return values[m]
    return None


@dataclass(frozen=True)
class MixedTree:
    """A `coord.replace` tree read whose files hold other versions than its pointer
    named, are torn, or are longer than `file_size`, with `version`, the version the
    pointer named, or one whose pointer names no version of the tree, with
    `version` None."""

    version: int | None


@dataclass(frozen=True, slots=True)
class Retry:
    """A `coord.replace` phase op's tree read that `_retry` took for a writer's
    removal of `version`, the version its pointer named, with `path`, the file of
    that version whose `open` raised ENOENT, and `index`, that file's place among
    the version's files, from 0: what `_disprove` and verify's `_judge_retries`
    judge it by."""

    version: int
    path: str
    index: int

    def missing(self) -> CutTree:
        """Return the `CutTree` of the ENOENT, the missing file that `_judge`
        counts when no removal explains it. Raises nothing."""
        cut = CutTree("open", "ENOENT", self.path)
        cut.version = self.version
        return cut


TreeObs = int | MixedTree | Retry | Fault
"""What one `coord.replace` tree read got: the version whose files it read whole, a
`MixedTree`, a `Retry`, or the `Fault` of any other storage error, the `CutTree` of
one that the `open` or `read` of a version file met. The reader's `FaultTally`
names every fault, a retry's too."""


def _named(got: FileObs | TreeObs) -> int | None:
    """Return the version that `got`, what a read of a file or tree got, names: the
    version it read whole, or the version that the pointer of a `MixedTree`, a
    `CutTree`, or a `Retry` named, or the version whose start a `CutFile` read,
    or None. Raises nothing."""
    if isinstance(got, int):
        return got
    if isinstance(got, (MixedTree, CutTree, Retry, CutFile)):
        return got.version
    return None


def _see_version(got: FileObs | TreeObs, floor: Floor) -> int | None:
    """Return `floor.see` of the version that `got` names, or None when it names
    none."""
    named = _named(got)
    return None if named is None else floor.see(named)


def _missed(where: str, reread: FileObs | TreeObs, top: int, final: int) -> str | None:
    """Return the `close_to_open` example of the file or tree that `where` names,
    whose last version is `final`, when `top`, the highest version the reader read
    of it, its reread included, is below `final`, as `never saw version 2`, or
    else when its reread got `reread`, which names a version below `final`
    (`_named`), as `reread version 1, not 2`, since the reread opened it after the
    last rename, also when an op read `final` before, or None. Raises nothing."""
    if top < final:
        return f"{where}: never saw version {final}"
    named = _named(reread)
    if named is not None and named < final:
        return f"{where}: reread version {named}, not {final}"
    return None


class ReplaceParams(ParamsBase):
    """The params of `coord.replace`."""

    added_at_defaults: ClassVar[Mapping[int, Mapping[str, Any]]] = {
        9: {"lookup": "read"},
        10: {"holder": "none", "writers_at": "first"},
    }

    writers: PositiveInt = 1
    """How many ranks write, the lowest ones unless `writers_at` is `last`, while
    the rest read. It must be below the world size."""
    files: PositiveInt = 1
    """Files `f<i>`, or trees `t<i>` under `unit=tree`, writer w owning those with
    `i % writers == w`."""
    file_size: Annotated[ByteCount, Field(ge=64)] = 65536
    """Bytes in each file, a tree's files too, such as `64KiB`, at least 64."""
    replaces: PositiveInt = 200
    """Rounds each writer runs after version 0, each a new version of every file or
    tree it owns unless `mutate` is `siblings` or `none`, a cap when `duration_s` is
    set. A reader's op count is the reads it makes while writers replace, so the
    record's `param_scale` makes no claim for `replaces`."""
    duration_s: PositiveSeconds | None = None
    """Seconds after which each writer stops starting rounds and each reader stops
    starting reads, the stonewall. Null, the default, runs every round, since
    `replaces` also bounds the versions a tree swap keeps and readers stop at
    `timeout_s`."""
    timeout_s: PositiveSeconds = 30.0
    """A reader's timeout in seconds. With `duration_s` null it counts from the
    reader's last read that showed a newer version, or from its start before one,
    and a reader that stops on it while a writer still runs fails the run with
    `scenario_error` (exit 4), which names the storage errors when any read of
    that last `timeout_s` met one. With `duration_s` set it counts from the
    reader's start. Verify rereads every file or tree the reader judges."""
    read_interval_ms: Millis = 0.0
    """Milliseconds a reader sleeps after each op, outside its span, as a reader
    that opens the file once per request does."""
    replace_interval_ms: Millis = 0.0
    """Milliseconds a writer sleeps between rounds, as a service that rewrites an
    endpoint file on a timer does."""
    placement: Pairing = "same_node"
    """`same_node` has every reader judge every file. `cross_node` has a reader judge
    only files or trees whose writer is on another node, and needs 2 or more nodes
    and a reader on another node for every writer."""
    unit: Literal["file", "tree"] = "file"
    """`file` replaces each file by rename. `tree` keeps versions `t<i>.v<n:06d>/` of
    `tree_files` files and a pointer file `t<i>.CURRENT` replaced by `os.replace`."""
    mutate: Literal["swap", "siblings", "none"] = "swap"
    """A tree writer's round: `swap` writes a new version and repoints, `siblings`
    creates and removes a private tree beside the unchanged ones, `none` does
    nothing."""
    tree_files: PositiveInt = 16
    """Files in each tree version."""
    keep_versions: NonNegativeInt | None = None
    """Old versions a swap keeps; null keeps all; 0 is a stress setting."""
    lookup: Literal["read", "stat", "open"] = "read"
    """How a reader's op looks up a file by path: `read` opens it, reads it whole,
    and closes it, `stat` calls `stat` on the path, and `open` opens it read-only,
    calls `fstat` on the fd, and closes it. A `stat` or `open` lookup shows no
    version, so `close_to_open` then rests on verify's reread of every judged file,
    and it needs `unit=file` and `duration_s`. Set `replaces` high, such as 1000000,
    so writers rename until the stonewall too, because a lookup after the last
    rename counts in `checked` but races no rename."""
    holder: Literal["none", "writer_node", "reader_node"] = "none"
    """Who holds a file open across its renames. `none` adds no holder beyond the
    readers' own ops. `writer_node` has the writer open the file before each rename
    and close it after, so the file is open on the renaming client. `reader_node`
    has each reader keep the fd of its last read or open of a file until its next
    lookup of that file succeeds, which closes the old fd inside its op, so it
    keeps one fd open per file it judges, and needs a reader on another node than
    each writer. On an `nfs` mount across nodes, `writer_node` drops the
    `atomic_replace` promise, because a client that renames over a file it holds
    open can leave the name missing for other clients. It needs `unit=file`, and
    `reader_node` needs `lookup` read or open."""
    writers_at: Literal["first", "last"] = "first"
    """Which ranks write: `first`, the lowest `writers` ranks, or `last`, the
    highest, which puts the writers on the last node, so a run can swap the roles
    of two nodes without choosing hosts."""
    seed: int = 0
    """The seed of every file body, so the same params write the same bytes."""

    @model_validator(mode="after")
    def _consistent(self) -> ReplaceParams:
        """Reject tree params without `unit=tree`, `keep_versions` without a swap,
        an interval that outlasts the readers, who stop at `timeout_s`, so their
        reads would miss the last versions, a `stat` or `open` lookup without
        `unit=file` or `duration_s`, a holder without `unit=file`, and a reader
        holder with a `stat` lookup, which opens no fd to hold."""
        if self.unit == "file":
            for name, default in (
                ("mutate", "swap"),
                ("keep_versions", None),
                ("tree_files", 16),
            ):
                if getattr(self, name) != default:
                    raise ValueError(f"{name} needs unit=tree")
        if self.keep_versions is not None and self.mutate != "swap":
            raise ValueError("keep_versions needs mutate=swap")
        interval_ns = round(self.replace_interval_ms * 10**6)
        if self.replaces * interval_ns > round(self.timeout_s * 10**9):
            raise ValueError(
                "timeout_s must cover replaces * replace_interval_ms, or readers stop "
                "before the last version"
            )
        if self.lookup != "read" and self.unit == "tree":
            raise ValueError(f"lookup={self.lookup} needs unit=file")
        if self.lookup != "read" and self.duration_s is None:
            raise ValueError(
                f"lookup={self.lookup} needs duration_s, since a stat or an open "
                "shows no version, so a reader cannot follow the writers to their "
                "last one"
            )
        if self.holder != "none" and self.unit == "tree":
            raise ValueError(f"holder={self.holder} needs unit=file")
        if self.holder == "reader_node" and self.lookup == "stat":
            raise ValueError(
                "holder=reader_node needs lookup read or open, since a stat holds no "
                "file open"
            )
        return self

    def roles(self, world_size: int) -> tuple[range, range]:
        """Return the writer ranks and the reader ranks of a job of `world_size`
        ranks. A writer's index in the first is its writer number, which stamps
        its versions and picks the files it owns."""
        if self.writers_at == "first":
            return range(self.writers), range(self.writers, world_size)
        split = world_size - self.writers
        return range(split, world_size), range(split)

    def world_error(self, world_size: int, nodes: tuple[int, int] | None) -> str | None:
        writers, readers = self.roles(world_size)
        msg = more_ranks_error(
            "coord.replace", "writers", self.writers, world_size
        ) or roles_error(writers, readers, nodes, self.placement, ("writer", "reader"))
        if msg or self.holder != "reader_node" or nodes is None:
            return msg
        for w in writers:
            if not cross_readers(w, readers, nodes[1], "cross_node"):
                return (
                    f"holder=reader_node needs a judging reader on another node than "
                    f"writer {w}; set placement=cross_node on 2 or more nodes"
                )
        return None


def _put(path: Path, data: bytes) -> None:
    """Create or truncate `path`, write `data`, and close it."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    with closing_on_error(fd):
        write_full(fd, memoryview(data))
    close_named(fd, path)


def _body(seed: int, writer: int, i: int, version: int, j: int, n: int) -> bytes:
    """Return the first `n` bytes of the body of file j of file or tree i at
    `version`, which `seed`, `writer`, i, `version`, and j fix. A longer body
    starts with the bytes of a shorter one, since `randbytes` draws its first
    bytes first."""
    return seeded_bytes(random.Random(f"{seed}:{writer}:{i}:{version}:{j}"), n)


def _stamped(size: int, seed: int, writer: int, i: int, version: int, j: int) -> bytes:
    """Return file j of file or tree i, `size` bytes: the stamp of `writer` and
    `version`, then `_body` of the rest."""
    body = _body(seed, writer, i, version, j, size - _STAMP.size)
    return _sealed(writer, version, body)


def _write_tree(
    path: Path, params: ReplaceParams, writer: int, i: int, version: int
) -> None:
    os.mkdir(path)
    for j in range(params.tree_files):
        data = _stamped(params.file_size, params.seed, writer, i, version, j)
        _put(path / f"f{j:05d}", data)


class CutTree(Fault):
    """The `Fault` of the `open` or `read` of a file that ended a `_read_tree`,
    with `version`, the version the tree's pointer named, and `got`, the bytes the
    read of each earlier file of that version returned, which `_tree_obs` judges
    outside the op's span. It is a `Fault` in every other way, and a reader keeps
    only what `_tree_obs` makes of it."""

    version: int = 0
    got: tuple[int, ...] = ()


class CutFile(CutRead):
    """The `CutRead` of a `coord.replace` read of file i whose bytes before its
    fault are the start of `version` of that file, which `_named` reads as the
    version the read names (`_file_version`)."""

    version: int = 0


def _read_tree(
    root: str, i: int, params: ReplaceParams, view: memoryview, closes: list[Fault]
) -> tuple[int, int, int] | MixedTree | Fault:
    """Read `t<i>.CURRENT` in directory `root`, then each file of the version it
    names into the next `file_size + 1` bytes of `view`. Return that version, the
    bytes the pointer read returned, and the bytes the file reads returned, a
    `MixedTree` when the pointer holds no name of a version of tree i in the form
    `_write` writes or a file is longer than `file_size`, the `Fault` of a failed
    `open` or `read` of the pointer, or the `CutTree` of the first failed `open` or
    `read` of a file. It adds the `Fault` of each close that failed after its
    file's reads to `closes`, the caller's, as it meets it, so a later open that
    raises leaves the caller what it met."""
    pointer = memoryview(bytearray(64))
    named, shut = read_into_and_close(f"{root}/t{i}.CURRENT", pointer)
    closes += [] if shut is None else [shut]
    if isinstance(named, Fault):
        return named
    name = bytes(pointer[:named]).decode(errors="replace")
    number = name.rpartition(".v")[2]
    # Only the name of a version as `_write` writes it names one, so a torn
    # pointer, such as `t0.v0`, names no version and finds no file to retry.
    if not number.isdecimal() or name != f"t{i}.v{int(number):06d}":
        return MixedTree(None)
    slot, version = params.file_size + 1, int(number)
    reads: list[int] = []
    for j in range(params.tree_files):
        got, shut = read_into_and_close(
            f"{root}/{name}/f{j:05d}", view[j * slot : (j + 1) * slot]
        )
        closes += [] if shut is None else [shut]
        if isinstance(got, Fault):
            cut = CutTree(*got)
            cut.version, cut.got = version, tuple(reads)
            return cut
        if got == slot:
            return MixedTree(version)
        reads.append(got)
    return version, named, sum(reads)


def _fill(view: memoryview, fd: int) -> int:
    """Fill `view` from `fd` by `os.readv` calls until it is full or at end of
    file, and return the bytes read."""
    got = 0
    while got < len(view) and (n := os.readv(fd, [view[got:]])):
        got += n
    return got


def _held(
    path: str, look: Callable[[int], T], syscall: Syscall
) -> tuple[tuple[int, T] | Fault, Fault | None]:
    """Open `path` read-only and return the fd, still open for the caller to
    close, and what `look` returns of it, or the `Fault` of the `open`, or of
    `syscall` when `look` raised, which closes the fd, and the `Fault` of that
    close, or None. Any other error of `look` or of `classify` closes the fd and
    is raised with a failed close after it by `close_after`."""
    fd = open_fd(path)
    if isinstance(fd, Fault):
        return fd, None
    try:
        try:
            return (fd, look(fd)), None
        except OSError as err:
            fault = classify(err, syscall, path)
    except BaseException as err:  # noqa: BLE001, re-raised with its closes
        raise close_after(err, [(fd, path)])
    return fault, close_fault(fd, path)


def _look_up(
    path: str, lookup: Literal["stat", "open"]
) -> tuple[os.stat_result | Fault, Fault | None]:
    """Return what `stat` of `path` reports, or under `lookup=open` what `fstat`
    reports of an fd of `path` that this opens and closes by `read_and_close`, or
    the `Fault` of the call that failed, and the `Fault` of a close that failed,
    or None."""
    if lookup == "open":
        return read_and_close(path, os.fstat, syscall="fstat")
    try:
        return os.stat(path), None
    except OSError as err:
        return classify(err, "stat", path), None


def _file_version(
    params: ReplaceParams, i: int, got: int | Fault, view: memoryview, held: Held
) -> FileObs:
    """Return what a `read_into_and_close` of `f<i>` into `view` that got `got`
    holds, judged with `held` as `_held_version` does. A cut read whose bytes
    match the start of a version returns a `CutFile` that names it."""
    writer = i % params.writers
    if isinstance(got, Fault):
        if isinstance(got, CutRead) and len(data := read_before(got)) >= 16:
            owner, version = struct.unpack_from("<QQ", data)
            if (
                owner == writer
                and version <= params.replaces
                and _stamped(
                    params.file_size, params.seed, writer, i, version, 0
                ).startswith(data)
            ):
                cut = CutFile(*got)
                cut.held, cut.version = data, version
                return cut
        return got
    return _held_version(view, got, writer, params.replaces, params.seed, held, (i, 0))


def _tree_obs(
    params: ReplaceParams,
    i: int,
    read: tuple[int, int, int] | MixedTree | Fault,
    view: memoryview,
    held: Held,
) -> TreeObs:
    """Return what a `_read_tree` of tree i into `view` that gave `read` holds,
    judging each file with `held` as `_held_version` does. A read that a file's
    fault cut is a `MixedTree` of the version its pointer named when a file it read
    before the fault is short or holds another version, since that file was read
    whole, and any other fault stays itself."""
    if isinstance(read, CutTree) and not _cut_holds(params, i, read, view, held):
        return MixedTree(read.version)
    if isinstance(read, (Fault, MixedTree)):
        return read
    return _tree_version(params, i, read[0], read[2], view, held)


def _cut_holds(
    params: ReplaceParams, i: int, cut: CutTree, view: memoryview, held: Held
) -> bool:
    """Return whether each file of tree i that the read `cut` got into `view`
    before its fault holds the version its pointer named whole, judged with
    `held` as `_held_version` judges it."""
    size, slot = params.file_size, params.file_size + 1
    return all(
        got == size
        and _held_version(
            view[j * slot : (j + 1) * slot],
            size,
            i % params.writers,
            params.replaces,
            params.seed,
            held,
            (i, j),
        )
        == cut.version
        for j, got in enumerate(cut.got)
    )


def _removed(params: ReplaceParams, version: int, final: int) -> bool:
    """Return whether a writer's rounds remove `version` of a tree whose last
    version is `final`. Under `keep_versions` k the round that writes version
    v + k + 1 removes version v (`_write`), so no round removes a version above
    `final - k - 1`, the last one included. Raises nothing."""
    keep = params.keep_versions
    return keep is not None and version + keep + 1 <= final


def _retry(
    params: ReplaceParams, read: tuple[int, int, int] | MixedTree | Fault, named: int
) -> bool:
    """Return whether `read`, what the `_read_tree` of a phase op gave, is a retry:
    the `CutTree` of an ENOENT of the `open` of a file of a version that a round up
    to `replaces` removes (`_removed`), when that version is not below `named`, the
    highest version that a pointer of the tree named in the reader's earlier reads
    (`_named`). No other ENOENT can be that removal's, since a writer creates
    every file of a version before it renames the pointer to it (`_write`), a
    pointer that names an older version than an earlier one named is a violation
    that no removal explains, and a removal unlinks names, which only the `open`
    looks up, while a file opened before stays readable (unlink(2)). So the
    ENOENT of a `read` or of the pointer, which no round removes, and any other
    errno are no retry, and `_disprove` takes back a retry that a later read
    disproves. Raises nothing."""
    return (
        isinstance(read, CutTree)
        and read.syscall == "open"
        and read.errno == "ENOENT"
        and read.version >= named
        and _removed(params, read.version, params.replaces)
    )


def _disprove(log: list[TreeObs], keep: int | None) -> None:
    """Replace each `Retry` of `log`, one reader's reads of one tree in the order it
    made them, by its missing file (`Retry.missing`) when a later read of `log`
    other than a `MixedTree` opened that file (`_opened`), or, when `keep` is not
    None, when a later read's pointer named a version at most `keep` above the
    retry's (`_named`). The round that writes version v + k + 1 under
    `keep_versions` k renames the pointer to it before it removes version v, and
    no round writes a version again (`_write`). So no removal explains the
    ENOENT of a file that the reader then opened. Where a later open of the
    pointer shows every rename made before it, as `close_to_open` promises, none
    explains it either when the reader then found the pointer naming a version
    at most k above the retry's. `keep` is the run's `keep_versions` when the
    mount promises `close_to_open`, and None otherwise. Raises nothing."""
    opened: dict[int, float] = {}
    lowest = math.inf
    for n in reversed(range(len(log))):
        got = log[n]
        if isinstance(got, Retry) and (
            opened.get(got.version, 0) > got.index
            or (keep is not None and lowest <= got.version + keep)
        ):
            log[n] = got.missing()
        if (version := _named(got)) is not None:
            opened[version] = max(opened.get(version, 0), _opened(got))
            lowest = min(lowest, version)


def _opened(got: TreeObs) -> float:
    """Return how many files of the version that `got`, what a tree read got, names
    (`_named`), counted from the first, that read opened: every file for a whole
    read, and for a `Retry` or a `CutTree`, which `_tree_obs` keeps only when
    each file before the fault held that version whole, the files before the
    fault, and for the `CutTree` of a `read` the file it read too. Any other read
    counts 0, a `MixedTree` too. Raises nothing."""
    if isinstance(got, int):
        return math.inf
    if isinstance(got, Retry):
        return got.index
    if isinstance(got, CutTree):
        return len(got.got) + (got.syscall == "read")
    return 0


def _final_versions(params: ReplaceParams, rounds: Sequence[int]) -> list[int]:
    """Return the last version of each file or tree, given `rounds`, the rounds each
    writer ran, by writer number: its writer's rounds under `swap`, else 0, since
    `siblings` and `none` never write a new version."""
    if params.mutate != "swap":
        return [0] * params.files
    return [rounds[i % params.writers] for i in range(params.files)]


def _tree_version(
    params: ReplaceParams,
    i: int,
    version: int,
    got: int,
    view: memoryview,
    held: Held,
) -> TreeObs:
    """Return `version` when the `got` bytes of the file reads of a `_read_tree` of
    tree i are `file_size` per file and every file holds `version` whole, each
    judged with `held` as `_held_version` does, and a `MixedTree` of `version`
    otherwise."""
    size, slot = params.file_size, params.file_size + 1
    versions = {
        _held_version(
            view[j * slot : (j + 1) * slot],
            size,
            i % params.writers,
            params.replaces,
            params.seed,
            held,
            (i, j),
        )
        for j in range(params.tree_files)
    }
    whole = got == size * params.tree_files and versions == {version}
    return version if whole else MixedTree(version)


class _ReadChecks(NamedTuple):
    """The checks of a `coord.replace` reader's reads in one stage: `torn`, of
    `atomic_replace`, which a path lookup's ENOENT breaks, `stale`, of `no_estale`,
    which an ESTALE breaks, and `wrong`, of wrong data, which a read that holds no
    whole version breaks, where `held_rename_unpromised` holds, or else None."""

    torn: PropertyCheck
    stale: PropertyCheck
    wrong: Check | None

    @classmethod
    def of(
        cls, ctx: VerifyContext, stage: str, check_wrong: bool = False
    ) -> _ReadChecks:
        return cls(
            ctx.check(stage, "atomic_replace", unit="reads"),
            # `no_estale` judges only reads that `atomic_replace` judges, in the
            # same `Check.read`, so it takes that check's unit.
            ctx.check(stage, "no_estale", unit="reads"),
            ctx.check(stage, unit="reads") if check_wrong else None,
        )


def _torn(got: FileObs | TreeObs, below: int | None, n: int) -> str | None:
    """Return why `got`, what read `n` of a file or tree got, breaks
    `atomic_replace`, or None when it holds: `version 1 after 2` when `below` is
    not None, whatever a tree read's files held and whatever fault cut it, and
    else `mixed versions` for a `MixedTree`, the words of a path lookup's ENOENT,
    or the `Miss` of bytes that hold no version, each followed by `on read <n>`.
    `below` is what `Floor.see` gave for the version that `got` names (`_named`),
    the highest version the reader's reads of it named before when that one is
    less. Raises nothing."""
    if below is not None:
        return f"version {_named(got)} after {below}"
    if isinstance(got, MixedTree):
        what = "mixed versions"
    elif isinstance(got, Fault):
        if not missing(got):
            return None
        what = got.text
    elif isinstance(got, (int, Retry)) or got == PRESENT:
        return None
    else:
        what = got
    return f"{what} on read {n}"


class ReplaceScenario:
    """Check atomic replace under readers.

    The `writers` lowest ranks write, or under `writers_at=last` the highest, and record
    no ops. In the phase `replace` writers replace each file `f<i>` they own by writing
    `f<i>.tmp` and renaming it over `f<i>`, or under `unit=tree` with `mutate=swap`
    write a version directory `t<i>.v<n:06d>/` and rename `t<i>.CURRENT.tmp` over the
    pointer `t<i>.CURRENT`. A reader's op reads one file whole, or one tree version, or
    under `lookup=stat` or `open` looks the file up by path. Between ops the reader
    checks each read's header, and its blake2b digest when the bytes differ from the
    last read of that file. Verify rereads every file or tree a reader judges.
    `atomic_replace` counts torn, mixed, missing, and older reads, `no_estale` counts
    ESTALE, and `close_to_open` counts a last version that no read showed. Where
    `renamed_while_open` takes `atomic_replace` from mounts that promise it, a torn
    or mixed read is wrong data instead, since each writer closes its new file before
    the rename. A promised violation or wrong data fails the run with `verify_mismatch`
    (exit 4). Any other storage error of a read fails the run with `io_error` in the
    phase and `scenario_error` in verify (exit 4), and with `duration_s` null a reader
    that stopped while a writer still ran fails it with `scenario_error`.

    See the benchmark page.
    """

    name: ClassVar[str] = "coord.replace"
    version: ClassVar[int] = 16
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit=(
            "one reader's read of a whole file or tree version, or under lookup stat "
            "or open one lookup of a file by path"
        ),
        synchronized=False,
        param_scale={
            "files": "total",
            "file_size": "per_rank",
            "tree_files": None,
            "replaces": None,
        },
    )
    Params = ReplaceParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self._root = ""
        self._writer = False
        self._index = 0
        self._hold_faults: Counter[str] = Counter()
        self._kept_fds: dict[int, int] = {}
        self._rounds = 0
        self._loop_ns = 0
        self._timed_out = False
        self._stop: tuple[int, int, str] | None = None
        self._met: str | None = None
        self._owned: Sequence[int] = ()
        self._judged: list[int] = []
        self._reads: list[tuple[int, FileObs]] = []
        self._inodes: list[int | None] = []
        self._trees: dict[int, list[TreeObs]] = {}
        self._top: list[int] = []
        self._pointed: list[int] = []
        self._seen: list[int] = []
        self._checks: _ReadChecks | None = None
        self._check_wrong = False
        self._reader = ""
        self._rank = 0
        self._faults = FaultTally()
        self._held: Held = {}

    def phases(self, params: ReplaceParams) -> list[PhaseSpec]:
        # Only readers record ops, as many reads as they make.
        return _phase("replace", params.replaces, params.duration_s, ops_vary=True)

    @staticmethod
    def unpromised(
        params: ReplaceParams,
        rank: RankContext,
        mounts: Sequence[Mount],
        promises: frozenset[Property],
    ) -> frozenset[Property]:
        """Return `atomic_replace` when `renamed_while_open` holds for the writers
        and the judging readers of `rank`'s job on `mounts`, each distinct mount of the
        job, and nothing otherwise."""
        writers, readers = params.roles(rank.world_size)
        judges = judging_readers(rank, writers, readers, params.placement)
        classes = {mount_class(fs) for fs, _ in mounts}
        holds = params.holder == "writer_node"
        if renamed_while_open(classes, writers, judges, rank, holds):
            return frozenset({"atomic_replace"})
        return frozenset()

    def setup(self, ctx: RunContext, params: ReplaceParams) -> None:
        check_world(ctx.rank, params)
        check_shared_mounts(ctx.rank, ctx.mounts, self.name)
        ctx.record_data(IoMode.BUFFERED, Durability.CLOSE, params.seed)
        rank = ctx.rank.rank
        writers, readers = params.roles(ctx.rank.world_size)
        judges = judging_readers(ctx.rank, writers, readers, params.placement)
        self._root = str(ctx.workdir)
        self._writer = rank in writers
        self._reader = f"reader r{rank}"
        self._rank = rank
        if self._writer:
            self._index = writers.index(rank)
            self._owned = range(self._index, params.files, params.writers)
            for i in self._owned:
                self._write(ctx, params, i, 0)
            return
        self._check_wrong = held_rename_unpromised(ctx)
        judged = {w for w, judged_by in enumerate(judges) if rank in judged_by}
        self._judged = [i for i in range(params.files) if i % params.writers in judged]
        self._top = [0] * params.files
        self._pointed = [0] * params.files
        self._seen = [-1] * params.files
        self._trees = {i: [] for i in self._judged}
        if params.unit == "file":
            reads = [ctx.workdir / f"f{i}" for i in self._judged]
        else:
            # The pointer names version 0, which setup wrote, at the phase start.
            ends = (".CURRENT", ".v000000")
            reads = [ctx.workdir / f"t{i}{end}" for i in self._judged for end in ends]
        ctx.read_set("replace", reads)

    def _write(
        self, ctx: RunContext, params: ReplaceParams, i: int, version: int
    ) -> None:
        """Write `version` of file or tree i, then, for a tree, repoint it and remove
        the version that `keep_versions` drops. Under `holder=writer_node` hold the
        file open across the rename and count storage faults returned by its open or
        close in `_hold_faults`. A rename that fails closes the held fd, by
        `close_after`."""
        root, w = ctx.workdir, self._index
        if params.unit == "file":
            data = _stamped(params.file_size, params.seed, w, i, version, 0)
            _put(root / f"f{i}.tmp", data)
            # Version 0 creates the file, so there is nothing to hold yet.
            holds = version > 0 and params.holder == "writer_node"
            hold = open_fd(root / f"f{i}") if holds else None
            try:
                os.rename(root / f"f{i}.tmp", root / f"f{i}")
            except BaseException as err:
                if isinstance(hold, int):
                    raise close_after(err, [(hold, root / f"f{i}")])
                raise
            if isinstance(hold, Fault):
                self._hold_faults[hold.key] += 1
            elif hold is not None and (shut := close_fault(hold, root / f"f{i}")):
                self._hold_faults[shut.key] += 1
            return
        _write_tree(root / f"t{i}.v{version:06d}", params, w, i, version)
        _put(root / f"t{i}.CURRENT.tmp", f"t{i}.v{version:06d}".encode())
        os.replace(root / f"t{i}.CURRENT.tmp", root / f"t{i}.CURRENT")
        keep = params.keep_versions
        if keep is not None and version > keep:
            shutil.rmtree(root / f"t{i}.v{version - keep - 1:06d}")

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ReplaceParams, rec: Recorder
    ) -> None:
        # Queued first, so a phase that raises keeps the raw doc.
        ctx.defer_call(functools.partial(self._keep_raw, ctx, params))
        if self._writer:
            self._mutate(phase, ctx, params)
        else:
            try:
                self._read_versions(phase, ctx, params, rec)
            finally:
                judge = functools.partial(self._judge_reads, params, ctx.promises)
                ctx.defer_call(judge)

    def _mutate(self, phase: PhaseSpec, ctx: RunContext, params: ReplaceParams) -> None:
        """Run the writer's rounds, counting them in `_rounds`, and keep the length
        of its loop in `_loop_ns`. The writer starts no round at or after the
        stonewall, also when its `replace_interval_ms` pause wakes there, so every
        round that `_rounds` counts wrote its version."""
        start = ctx.clock.now_ns()
        stop = None if phase.stonewall_ns is None else start + phase.stonewall_ns
        for k in op_range(phase.iterations, phase, ctx):
            if k:
                ctx.sleep(round(params.replace_interval_ms * 10**6))
                if stop is not None and ctx.clock.now_ns() >= stop:
                    break
            self._rounds = k + 1
            if params.mutate == "swap":
                for i in self._owned:
                    self._write(ctx, params, i, k + 1)
            elif params.mutate == "siblings":
                w = self._index
                path = ctx.workdir / f"s{w}.v{k + 1:06d}"
                _write_tree(path, params, w, w, k + 1)
                shutil.rmtree(path)
        self._loop_ns = ctx.clock.now_ns() - start

    def _read_versions(
        self, phase: PhaseSpec, ctx: RunContext, params: ReplaceParams, rec: Recorder
    ) -> None:
        """Poll the judged files or trees until each shows the version of round
        `replaces`, until `timeout_s` passes, or until `op_range` passes the
        stonewall, and keep the length of the loop in `_loop_ns`. When `timeout_s`
        ended it, keep in `_stop` the reads since `timeout_s` last started counting,
        how many met a storage error, and the first such, when any did, since the
        reader may have missed a newer version to the storage, and else set
        `_timed_out`. Under the stonewall `timeout_s` counts
        from the loop's start. Without one it counts from the end of the last read
        that showed a newer version of a file or tree than this reader had seen,
        where setup's version 0 counts as seen, or from the loop's start before such
        a read, so the reader follows writers whose every new version shows within
        `timeout_s`. A reader that judges nothing takes no index from `op_range`.
        The fds that `holder=reader_node` keeps go to `ctx.defer_close` when the
        loop ends, also when a read raised."""
        timeout_ns = round(params.timeout_s * 10**9)
        start = ctx.clock.now_ns()
        deadline = start + timeout_ns
        sleep_ns = round(params.read_interval_ms * 10**6)
        view = self._view(params)
        read = self._file_op if params.unit == "file" else self._tree_op
        checks = self._checks = _ReadChecks.of(ctx, phase.name, self._check_wrong)
        top = self._top
        done: set[int] = set()
        window, faults, first = 0, 0, ""
        reads = op_range(sys.maxsize, phase, ctx)
        try:
            for i, _ in zip(itertools.cycle(self._judged), reads):
                if params.mutate == "swap" and len(done) == len(self._judged):
                    break
                if ctx.clock.now_ns() >= deadline:
                    if faults:
                        self._stop = (window, faults, first)
                    else:
                        self._timed_out = True
                    break
                got = read(checks, params, rec, i, view)
                window += 1
                if self._met is not None:
                    faults += 1
                    first = first or self._met
                if isinstance(got, int) and got > top[i]:
                    top[i] = got
                    if params.duration_s is None:
                        deadline = ctx.clock.now_ns() + timeout_ns
                        window, faults, first = 0, 0, ""
                    if got == params.replaces:
                        done.add(i)
                if sleep_ns:
                    ctx.sleep(sleep_ns)
            self._loop_ns = ctx.clock.now_ns() - start
        finally:
            for fd in self._kept_fds.values():
                ctx.defer_close(fd)

    def _file_prefix(
        self, i: int, got: Fault, below: int | None
    ) -> Callable[[bytes], str | None]:
        """Return the `prefix` judge of `got`, a cut read of `f<i>`, given `below`,
        what `_see_version` gave for it. It ignores the bytes it gets, which
        `_file_version` already found to start version `v` (`_named`), and returns
        `reader <rank> <root>/f<i>: version <v> after <below>` when `below` is not
        None, else None."""

        def prefix(held: bytes) -> str | None:
            if below is None:
                return None
            v = _named(got)
            return f"reader {self._rank} {self._root}/f{i}: version {v} after {below}"

        return prefix

    def _judge(
        self,
        checks: _ReadChecks,
        params: ReplaceParams,
        i: int,
        got: FileObs | TreeObs,
        below: int | None,
        where: str,
        n: int,
        last: tuple[PropertyCheck, int] | None = None,
    ) -> None:
        """Judge `got`, what read `n` of file or tree i got, in `checks`, with
        `below`, the highest version that this reader's reads of it named before
        (`_named`) when `got` names an older version, or None: an ESTALE as a
        `no_estale` violation, and a path lookup's ENOENT, bytes that hold no
        version, mixed versions, or an older version as an
        `atomic_replace` violation, as `_torn` words it, each read judged by every
        check of `checks` in one `Check.read` of `atomic_replace`, which the storage
        error of the stage counts once, as one of `reads`. So a tree read whose
        pointer named an older version, and that an ESTALE cut, breaks both.
        With `checks.wrong`, bytes that hold no version and mixed versions are wrong
        data in those words instead, and a mixed read whose pointer named an older
        version also breaks `atomic_replace`. Any other fault leaves the read
        unjudged, as a fault of `atomic_replace` met at `where`, unless it is a
        `CutFile` that names an older version, which also breaks
        `atomic_replace`, and a `Retry` counts in no check. With `last`, a check
        of `close_to_open` and the last version of file or tree i, the read is a
        reread, which `last` judges in the same `Check.read` as `_judge_last` says."""
        if isinstance(got, Retry):
            return
        if isinstance(got, int) and got > self._seen[i]:
            self._seen[i] = got
        also = [] if last is None else self._judge_last(*last, params, i, got)
        if isinstance(got, Fault) and not _judged_read(got):
            use: Callable[[bytes], str | None]
            if params.unit == "tree":
                # A pointer name can only be judged whole.
                use = prefix_proves_nothing
            else:
                use = self._file_prefix(i, got, below)
            checks.torn.read(
                got, _no_defect, f"{self._reader} {where}", also=also, prefix=use
            )
            return
        torn = _torn(got, below, n)
        stale = got.text if isinstance(got, Fault) and got.errno == "ESTALE" else None
        wrong = None
        if checks.wrong is not None:
            if isinstance(got, MixedTree):
                wrong = f"mixed versions on read {n}"
                if below is None:
                    torn = None
            elif isinstance(got, str):
                wrong, torn = torn, None
        # Words only for a defect, so a healthy read adds no formatting.
        if torn is not None or stale is not None or wrong is not None:
            name = f"f{i}" if params.unit == "file" else f"t{i}.CURRENT"
            prefix = f"reader {self._rank} {self._root}/{name}"
            torn = None if torn is None else f"{prefix}: {torn}"
            stale = None if stale is None else f"{prefix}: {stale} on read {n}"
            wrong = None if wrong is None else f"{prefix}: {wrong}"
        also = [(checks.stale, stale, _defect), *also]
        if checks.wrong is not None:
            also.append((checks.wrong, wrong, _defect))
        checks.torn.read(torn, _defect, also=also)

    def _met_cut(
        self,
        checks: _ReadChecks,
        read: tuple[int, int, int] | MixedTree | Fault,
        got: TreeObs,
        where: str,
    ) -> None:
        """Count the fault of a file that cut `read`, a tree read that `_tree_obs`
        made `got`, as a fault of `atomic_replace` met at `where`, when the files
        read before it made the read a `MixedTree` and its errno is not one that
        the checks judge, so the read counts once."""
        if (
            isinstance(read, Fault)
            and isinstance(got, MixedTree)
            and not _judged_read(read)
        ):
            checks.torn.met(read, f"{self._reader} {where}")

    def _judge_reads(
        self, params: ReplaceParams, promises: frozenset[Property]
    ) -> None:
        """Judge each read of the phase by `_judge`, after `t1`, in the checks that
        `_read_versions` made, each read of a file or tree with the highest version
        that this reader's reads of it named before (`_named`), setup's version 0
        included, after `_disprove` took back each retry that a later read of the
        tree disproves, by its pointer too when `promises`, the run's, hold
        `close_to_open`. A read whose fault the checks do not judge counted as
        unjudged when the op met it."""
        if (checks := self._checks) is None:
            return
        floors = [Floor() for _ in range(params.files)]
        count = [0] * params.files
        reads: list[tuple[int, FileObs | TreeObs, int]] = []
        for i, obs in self._reads:
            count[i] += _judged_read(obs)
            reads.append((i, obs, count[i]))
        fresh = "close_to_open" in promises
        for i, log in self._trees.items():
            _disprove(log, params.keep_versions if fresh else None)
            reads += [(i, read, n) for n, read in enumerate(log, 1)]
        for i, got, n in reads:
            below = _see_version(got, floors[i])
            if _judged_read(got):
                self._judge(checks, params, i, got, below, "", n)

    def _keep_raw(self, ctx: RunContext, params: ReplaceParams) -> None:
        """Keep this rank's raw doc of `replace`. A writer's holds its `rounds`, the
        length of its loop in `loop_ns`, `owned`, the files or trees it owns, and
        `hold_faults`, the storage faults that the hold's open or close returned
        under `holder=writer_node`, by `Fault.key`.
        A reader's holds `reads`, every read op it made, and the `FaultTally.doc`
        fields of the storage errors those reads met, and under `unit=file` also
        the `kinds` and `witnesses` of `replace_witnesses`."""
        if self._writer:
            doc: dict[str, Any] = {
                "role": "writer",
                "rounds": self._rounds,
                "loop_ns": self._loop_ns,
                "owned": len(self._owned),
                "hold_faults": dict(self._hold_faults),
            }
        else:
            reads = len(self._reads) + sum(map(len, self._trees.values()))
            doc = {"role": "reader", "reads": reads, **self._faults.doc()}
            if params.unit == "file":
                kinds, witnesses = replace_witnesses(
                    ctx.rank.rank, self._reads, self._root, self._inodes
                )
                doc["kinds"] = kinds
                doc["witnesses"] = {k: w._asdict() for k, w in witnesses.items()}
        ctx.keep_raw("replace", doc)

    def _view(self, params: ReplaceParams) -> memoryview:
        """Return a buffer for one read of a file or tree, one byte longer than each
        file, so a read that fills a file's slot found a file too long."""
        files = params.tree_files if params.unit == "tree" else 1
        return memoryview(bytearray((params.file_size + 1) * files))

    def _file_op(
        self,
        checks: _ReadChecks,
        params: ReplaceParams,
        rec: Recorder,
        i: int,
        view: memoryview,
    ) -> FileObs:
        """Run one op that reads `f<i>` whole, or looks it up as `lookup` says, then
        log and return what it holds, `PRESENT` for a lookup that found `file_size`
        bytes and a short or long file for one that found another size, with the
        inode a lookup found, keeping the witness of its storage error, if any, in
        `_met`. An op that met a storage error fails with its errno. A close that
        fails after the read or lookup, or of the fd it replaces, is the op's
        storage error, and the read is still judged."""
        path = f"{self._root}/f{i}"
        got: int | os.stat_result | Fault
        with rec.op(0) as op:
            if params.holder == "reader_node":
                got, shut = self._look_up_held(params, i, path, view)
            elif params.lookup == "read":
                got, shut = read_into_and_close(path, view)
            else:
                got, shut = _look_up(path, params.lookup)
            errors = [f for f in (got, shut) if isinstance(f, Fault)]
            if isinstance(got, int):
                op.set_bytes(got)
            if errors:
                op.fail(errors[0].errno)
        self._inodes.append(got.st_ino if isinstance(got, os.stat_result) else None)
        where = f"f{i} op {len(self._reads) + 1}"
        witnesses = [self._fault(where, fault) for fault in errors]
        self._met = witnesses[0] if witnesses else None
        result: FileObs
        if not isinstance(got, os.stat_result):
            result = _file_version(params, i, got, view, self._held)
        elif got.st_size == params.file_size:
            result = PRESENT
        else:
            result = "short file" if got.st_size < params.file_size else "long file"
        self._reads.append((i, result))
        if isinstance(result, Fault) and not _judged_read(result):
            checks.torn.read(
                result,
                _no_defect,
                f"{self._reader} {where}",
                prefix=self._file_prefix(
                    i, result, _see_version(result, Floor(self._top[i]))
                ),
            )
        checks.torn.met(shut, f"{self._reader} {where}")
        return result

    def _look_up_held(
        self, params: ReplaceParams, i: int, path: str, view: memoryview
    ) -> tuple[int | os.stat_result | Fault, Fault | None]:
        """Read `f<i>` at `path` into `view`, or under `lookup=open` open it and
        `fstat` it, and return the bytes read, what `fstat` reports, or the `Fault`
        of the call that failed, and the `Fault` of a close that failed, or None.
        Keep the fd of a lookup that succeeds in `_kept_fds` and close the one it
        replaces, so the reader holds its last fd of each file."""
        opened: tuple[int, int | os.stat_result] | Fault
        if params.lookup == "read":
            opened, shut = _held(path, functools.partial(_fill, view), "read")
        else:
            opened, shut = _held(path, os.fstat, "fstat")
        if isinstance(opened, Fault):
            return opened, shut
        fd, got = opened
        old = self._kept_fds.get(i)
        self._kept_fds[i] = fd
        return got, None if old is None else close_fault(old, path)

    def _tree_op(
        self,
        checks: _ReadChecks,
        params: ReplaceParams,
        rec: Recorder,
        i: int,
        view: memoryview,
    ) -> TreeObs:
        """Run one op that reads tree i's pointer and version, then judge the files
        outside the span, and log and return what they hold, keeping the witness of
        its storage error, if any, in `_met`, and the version its pointer named in
        `_pointed` when it is the highest yet. An op that met a storage error fails
        with its errno, except one whose fault `_retry` accepts, given `_pointed`,
        which is no op, and which the log holds as a `Retry` unless the files read
        before the fault make the read a `MixedTree`. A close that fails after a
        file's reads is a storage error of the op too, a retry's included, and the
        files are still judged. An op whose read raises counts the closes that
        failed before the raise as storage errors."""
        self._met = None
        where = f"t{i} read {len(self._trees[i]) + 1}"
        closes: list[Fault] = []
        try:
            with rec.op(0) as op:
                read = _read_tree(self._root, i, params, view, closes)
                retry = _retry(params, read, self._pointed[i])
                errors = (
                    closes if retry or not isinstance(read, Fault) else [read, *closes]
                )
                if errors:
                    op.fail(errors[0].errno)
                elif retry:
                    op.discard()
                elif not isinstance(read, (Fault, MixedTree)):
                    op.set_bytes(read[1] + read[2])
        except BaseException:
            for shut in closes:
                self._fault(where, shut)
                checks.torn.met(shut, f"{self._reader} {where}")
            raise
        if isinstance(read, Fault):
            self._met = self._fault(where, read)
        for shut in closes:
            met = self._fault(where, shut)
            self._met = self._met or met
        obs = _tree_obs(params, i, read, view, self._held)
        result: TreeObs = obs
        if retry and isinstance(obs, CutTree):
            result = Retry(obs.version, obs.path, len(obs.got))
        self._trees[i].append(result)
        if (named := _named(result)) is not None and named > self._pointed[i]:
            self._pointed[i] = named
        self._met_cut(checks, read, result, where)
        if isinstance(result, Fault) and not _judged_read(result):
            # A pointer name can only be judged whole.
            checks.torn.read(
                result,
                _no_defect,
                f"{self._reader} {where}",
                prefix=prefix_proves_nothing,
            )
        for shut in closes:
            checks.torn.met(shut, f"{self._reader} {where}")
        return result

    def _fault(self, where: str, fault: Fault) -> str:
        """Count `fault`, met at `where` by this reader, and return its witness."""
        self._faults.add(f"{self._reader} {where}", fault)
        return f"{self._reader} {where}: {fault.text}"

    def _reread_files(
        self, ctx: VerifyContext, params: ReplaceParams, final: Sequence[int]
    ) -> None:
        """Read again, outside every span, each judged file, and judge each read by
        `_judge`, as the read after the phase's reads of the file, and by
        `_judge_last`, in checks of verify, which it makes before the first
        reread when it judges any file. A reread that raises counts as skipped
        with every reread after it (`Check.planned`)."""
        if not self._judged:
            return
        view = self._view(params)
        checks = _ReadChecks.of(ctx, "verify", self._check_wrong)
        # It judges each reread in the `Check.read` of `checks.torn` (`_judge`), so
        # it takes that check's unit.
        last = ctx.check("verify", "close_to_open", unit="reads")
        count = Counter(i for i, got in self._reads if _judged_read(got))
        with checks.torn.planned(len(self._judged)):
            for i in self._judged:
                got, shut = read_into_and_close(f"{self._root}/f{i}", view)
                where = f"f{i} reread"
                for fault in (got, shut):
                    if isinstance(fault, Fault):
                        self._faults.add(f"{self._reader} {where}", fault)
                obs = _file_version(params, i, got, view, self._held)
                reread = count[i] + 1
                below = _see_version(obs, Floor(self._top[i]))
                self._judge(
                    checks, params, i, obs, below, where, reread, (last, final[i])
                )
                checks.torn.met(shut, f"{self._reader} {where}")

    def _reread_trees(
        self, ctx: VerifyContext, params: ReplaceParams, final: Sequence[int]
    ) -> None:
        """Read again, outside every span, each judged tree, and judge each read by
        `_met_cut`, by `_judge`, as the read after the phase's reads of the tree,
        and by `_judge_last`, in checks of verify. Before it allocates the reread
        buffer, it judges every tree's retries again by `_judge_retries`, which
        the writers' last rounds decide without a read. A reread is never a retry:
        writers remove versions only in their rounds (`_mutate`) and in teardown,
        after verify, so an open's ENOENT of a version file is an `atomic_replace`
        violation under every `keep_versions`. A reread whose pointer names an
        older version than the last is a `close_to_open` violation whatever its
        files hold and whatever fault cut it (`_named`). It makes the checks
        before the first reread when it judges any tree. When the buffer or a
        reread raises, each planned reread that the check had not accounted for
        counts as skipped (`Check.planned`). When `_read_tree` raises, the closes
        it met before the raise count as storage errors."""
        if not self._trees:
            return
        checks = _ReadChecks.of(ctx, "verify", self._check_wrong)
        # It judges each reread in the `Check.read` of `checks.torn` (`_judge`), so
        # it takes that check's unit.
        last = ctx.check("verify", "close_to_open", unit="reads")
        floors: dict[int, Floor] = {}
        for i, log in self._trees.items():
            floors[i] = self._judge_retries(checks, params, i, log, final[i])
        with checks.torn.planned(len(self._trees)):
            view = self._view(params)
            for i, log in self._trees.items():
                where = f"t{i} reread"
                closes: list[Fault] = []
                try:
                    read = _read_tree(self._root, i, params, view, closes)
                except BaseException:
                    for shut in closes:
                        self._faults.add(f"{self._reader} {where}", shut)
                        checks.torn.met(shut, f"{self._reader} {where}")
                    raise
                faults = [read] if isinstance(read, Fault) else []
                for fault in faults + closes:
                    self._faults.add(f"{self._reader} {where}", fault)
                obs = _tree_obs(params, i, read, view, self._held)
                self._met_cut(checks, read, obs, where)
                reread = len(log) + 1
                last_of = (last, final[i])
                below = _see_version(obs, floors[i])
                self._judge(checks, params, i, obs, below, where, reread, last_of)
                for shut in closes:
                    checks.torn.met(shut, f"{self._reader} {where}")

    def _judge_retries(
        self,
        checks: _ReadChecks,
        params: ReplaceParams,
        i: int,
        log: Sequence[TreeObs],
        final: int,
    ) -> Floor:
        """Judge by `_judge`, in `checks`, the missing file of each `Retry` of `log`,
        the phase's reads of tree i, whose version no round removed, given `final`,
        the tree's last version (`_removed`), since under `duration_s` a writer may
        stop before round `replaces`, which `_retry` assumed. `_judge_reads` already
        took back each retry that a later read disproved, so none counts twice.
        Return the `Floor` of the highest version that a pointer of tree i named
        in `log` (`_named`), setup's version 0 included."""
        floor = Floor()
        for n, got in enumerate(log, 1):
            below = _see_version(got, floor)
            if isinstance(got, Retry) and not _removed(params, got.version, final):
                self._judge(checks, params, i, got.missing(), below, "", n)
        return floor

    def _judge_last(
        self,
        last: PropertyCheck,
        final: int,
        params: ReplaceParams,
        i: int,
        got: FileObs | TreeObs,
    ) -> list[Judgment]:
        """Return the judgment by `last`, a check of `close_to_open`, of whether
        this reader saw `final`, the last version of file or tree i, once its
        reread got `got`: a violation when no read showed `final`, or when the
        reread names an older version (`_named`), as `_missed` words it. Return
        none when `close_to_open` leaves the file or tree out
        (`_shows_nothing`)."""
        if self._shows_nothing(i, got, final):
            return []
        name = f"f{i}" if params.unit == "file" else f"t{i}.CURRENT"
        where = f"reader {self._rank} {self._root}/{name}"
        return [(last, self._seen[i], lambda top: _missed(where, got, top, final))]

    def _shows_nothing(self, i: int, got: FileObs | TreeObs, final: int) -> bool:
        """Return whether `close_to_open` leaves file or tree i out: no read of it
        showed `final`, its last version, and its reread got `got`, a fault other
        than a path lookup's ENOENT. The `CutTree` of a pointer, or the `CutFile`
        of a file, that names an older version than `final` (`_named`) is no such
        fault, since the reread read that stale pointer or version after
        the last rename, whatever fault then cut it."""
        named = _named(got)
        stale = named is not None and named < final
        unread = isinstance(got, Fault) and not missing(got)
        return unread and not stale and self._seen[i] < final

    @staticmethod
    def _reader_ends(
        params: ReplaceParams,
        ends: Sequence[tuple[int, int, bool, tuple[int, int, str] | None]],
    ) -> tuple[str, int] | None:
        """Return the message and rank that fail a run whose reader stopped while a
        writer's loop ran longer than the reader's, or None, given `ends`, each
        rank's rounds, loop length in ns, whether `timeout_s` ended its reads, and
        its `_stop`. A reader whose `_stop` holds storage errors stopped on the
        storage, and the message names their count and the first. The message names
        the lowest such reader as its rank and the lowest such writer."""
        above = (
            "one writer round" if params.mutate == "swap" else "the writer's whole run"
        )
        writers, readers = params.roles(len(ends))
        for r in readers:
            _, read_ns, timed_out, stop = ends[r]
            for w in writers:
                write_ns = ends[w][1]
                if write_ns <= read_ns or not (timed_out or stop):
                    continue
                ran = (
                    f"stopped after {read_ns / 10**9:g} s, while writer {w} ran "
                    f"{write_ns / 10**9:g} s"
                )
                if stop:
                    window, faults, first = stop
                    message = (
                        f"reader {r} saw no newer version and {ran}: {faults} of "
                        f"its {window} reads in its last timeout_s "
                        f"{params.timeout_s:g} s met a storage error, first {first}"
                    )
                else:
                    message = (
                        f"reader {r} saw no newer version for timeout_s "
                        f"{params.timeout_s:g} s and {ran}; raise timeout_s above "
                        f"{above} or set duration_s"
                    )
                return message, r
        return None

    def exchange(self, ctx: VerifyContext, params: ReplaceParams) -> Json:
        """Return what every reader's verify needs from this rank before its reread:
        its rounds, from which a reader takes the last version of each file or tree,
        the length of its loop in ns, whether `timeout_s` ended its reads, and its
        `_stop`, which `_reader_ends` reads."""
        return [self._rounds, self._loop_ns, self._timed_out, self._stop]

    def verify(self, ctx: VerifyContext, params: ReplaceParams) -> Json:
        """On a reader, reread every file or tree it judges, with the last version
        of each from the writers' rounds that `exchange` gave it, judging each
        reread as it gets it. Return what rank 0's `judge` needs from this rank:
        `end`, its share of `exchange`. Without every rank's share no reread is
        made."""
        shares = list(ctx.shared)
        if not self._writer and None not in shares:
            # The runner's barrier after the phase means every writer has made its
            # last rename, so a reread opens each file after the close and rename
            # of its last version, which close-to-open makes it read (nfs(5)
            # "Close-to-open cache consistency"). Under the stonewall a reader that
            # ran out of `timeout_s` first may only have been faster than the
            # writer.
            writers, _ = params.roles(ctx.rank.world_size)
            final = _final_versions(params, [shares[w][0] for w in writers])
            if params.unit == "tree":
                self._reread_trees(ctx, params, final)
            else:
                self._reread_files(ctx, params, final)
        return {"end": [self._rounds, self._loop_ns, self._timed_out, self._stop]}

    @staticmethod
    def judge(ctx: JudgeContext, params: ReplaceParams, docs: Sequence[Json]) -> None:
        """With `duration_s` null, raise `ScenarioError` (`scenario_error`, exit 4)
        when a reader stopped while a writer ran on, as `_reader_ends` words it
        from every rank's `end`. The readers' checks judged every read."""
        if params.duration_s is not None:
            return
        ended = ReplaceScenario._reader_ends(params, [doc["end"] for doc in docs])
        if ended is not None:
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, ended[0], rank=ended[1])

    def teardown(self, ctx: RunContext, params: ReplaceParams) -> None:
        if not self._writer:
            return
        mine = {f"{c}{i}" for i in self._owned for c in "ft"} | {f"s{self._index}"}
        for entry in os.scandir(ctx.workdir):
            if entry.name.partition(".")[0] in mine:
                with suppress(FileNotFoundError):
                    if entry.is_dir():
                        shutil.rmtree(entry.path)
                    else:
                        os.unlink(entry.path)


def _append_record(writer: int, seq: int, size: int) -> bytes:
    """Return record `seq` of `writer`: the stamp of writer and seq, then writer and
    seq repeated to pad it to `size` bytes."""
    ids = struct.pack("<QQ", writer, seq)
    return _sealed(writer, seq, (ids * (size // len(ids)))[: size - _STAMP.size])


def check_append(
    record_size: int,
    appended: Sequence[int],
    log: bytes,
    path: str,
    unsure: Collection[tuple[int, int]] = frozenset(),
    unwritten: Collection[tuple[int, int]] = frozenset(),
    procs: int = 1,
    whole: bool = True,
) -> Tally:
    """Judge `append_atomic` from the bytes of `log`, the file at `path`, read in
    `record_size` chunks, against the records the writers appended, sequence 0 to
    `appended[w] - 1` of each writer w, process `w % procs` of rank `w // procs`,
    apart from the `(writer, seq)` of `unwritten`, whose `open` failed so no write
    was made, and of `unsure`, whose write or a later close of its fd failed, so it
    may or may not be in the log. `checked` is the appended records apart from
    both.

    Each chunk that is short or fails its digest, each intact chunk that holds a
    record no writer appended, an unwritten one, or one a chunk before it holds,
    and each appended record outside `unsure` that no chunk holds count one
    violation each, so a record torn across two chunks counts the chunks and
    itself. The example names the first such chunk, numbering chunks from 1, else
    the first missing record by writer and sequence, and names `path`.

    `whole` False says `log` holds only the bytes a read got before it failed. Then
    only its whole chunks are judged, by the same rules, a short last chunk and a
    record no chunk holds count nothing, since the rest of the file is unread, and
    `checked` is the whole chunks.
    """
    seen: set[tuple[int, int]] = set()
    bad = []
    end = len(log) if whole else len(log) - len(log) % record_size
    for n, start in enumerate(range(0, end, record_size), 1):
        chunk = log[start : start + record_size]
        at = f"chunk {n} of {path}"
        if len(chunk) < record_size:
            bad.append(f"{at} holds {len(chunk)} of {record_size} bytes")
            continue
        w, seq, _ = _STAMP.unpack_from(chunk)
        record = f"record {seq} of {_label(w, procs)}"
        if not _seal_holds(chunk):
            bad.append(f"{at} fails its digest")
        elif w >= len(appended) or seq >= appended[w] or (w, seq) in unwritten:
            bad.append(f"{at} holds {record}, never appended")
        elif (w, seq) in seen:
            bad.append(f"{at} repeats {record}")
        else:
            seen.add((w, seq))
    if not whole:
        first = next(iter(bad), None)
        return Tally("append_atomic", end // record_size, len(bad), first)
    bad += [
        f"record {s} of {_label(w, procs)} is missing from {path}"
        for w, count in enumerate(appended)
        for s in range(count)
        if (w, s) not in seen and (w, s) not in unsure and (w, s) not in unwritten
    ]
    checked = sum(appended) - len(unsure) - len(unwritten)
    return Tally("append_atomic", checked, len(bad), next(iter(bad), None))


def append_outcomes(
    record_size: int,
    appended: Sequence[int],
    log: bytes,
    unsure: Collection[tuple[int, int]],
    unwritten: Collection[tuple[int, int]],
    local_world_size: int,
    path: str,
    procs: int = 1,
) -> AppendOutcome:
    """Sort what `check_append` counts as violations, from the same arguments, into
    `lost`, `torn`, `duplicated`, and `foreign`, which sum to its violations, and
    count `out_of_order`, which it does not judge, all as docs/metrics.md defines
    them. `local_world_size` places each rank on its node, and `path` names the log
    in each witness."""
    found: list[tuple[str, int | None, str]] = []
    seen: dict[tuple[int, int], int] = {}
    top: dict[int, tuple[int, int]] = {}
    for n, start in enumerate(range(0, len(log), record_size), 1):
        chunk = log[start : start + record_size]
        at = f"chunk {n} of {path}"
        if len(chunk) < record_size:
            text = f"{at} at byte {start} holds {len(chunk)} of {record_size} bytes"
            found.append(("torn", None, text))
            continue
        w, seq, _ = _STAMP.unpack_from(chunk)
        node = node_of(w // procs, local_world_size) if w < len(appended) else None
        record = f"record {seq} of {_label(w, procs)}"
        if not _seal_holds(chunk):
            found.append(("torn", node, f"{at} at byte {start} fails its digest"))
        elif node is None or seq >= appended[w] or (w, seq) in unwritten:
            found.append(("foreign", None, f"{at} holds {record}, never appended"))
        elif (w, seq) in seen:
            text = f"{at} repeats {record}, first at chunk {seen[w, seq]}"
            found.append(("duplicated", node, text))
        else:
            seen[w, seq] = n
            last, last_at = top.get(w, (-1, 0))
            if seq < last:
                text = f"{at} holds {record} after record {last} at chunk {last_at}"
                found.append(("out_of_order", node, text))
            else:
                top[w] = (seq, n)
    left_out = Counter(w for w, _ in (*unsure, *unwritten))
    kept: Counter[int] = Counter()
    for w, count in enumerate(appended):
        node = node_of(w // procs, local_world_size)
        kept[node] += count - left_out[w]
        where = f"on node {node} is missing from {path}"
        found += [
            ("lost", node, f"record {s} of {_label(w, procs)} {where}")
            for s in range(count)
            if (w, s) not in seen and (w, s) not in unsure and (w, s) not in unwritten
        ]
    total = Counter(kind for kind, _, _ in found)
    per_node = Counter((kind, node) for kind, node, _ in found)
    witness: dict[str, str] = {}
    for kind, _, text in found:
        witness.setdefault(kind, text)
    by_node = [
        AppendNode(
            node=node,
            writers=local_world_size * procs,
            appended=kept[node],
            lost=per_node["lost", node],
            torn=per_node["torn", node],
            duplicated=per_node["duplicated", node],
            out_of_order=per_node["out_of_order", node],
            lost_share=per_node["lost", node] / kept[node] if kept[node] else None,
        )
        for node in sorted(kept)
    ]
    return AppendOutcome(
        writers=len(appended),
        appended=kept.total(),
        lost=total["lost"],
        torn=total["torn"],
        duplicated=total["duplicated"],
        out_of_order=total["out_of_order"],
        foreign=total["foreign"],
        lost_share=total["lost"] / kept.total() if kept.total() else None,
        by_node=by_node,
        witness=witness,
    )


def _append_to(fd: int, record: bytes, path: str) -> int | Fault:
    """Return the bytes one `os.write` of `record` to the `fd` of `path` wrote, or
    its `Fault`."""
    try:
        return os.write(fd, record)
    except OSError as err:
        return classify(err, "write", path)


class AppendParams(ParamsBase):
    """The params of `coord.append`."""

    added_at_defaults: ClassVar[Mapping[int, Mapping[str, Any]]] = {
        v: {"procs_per_rank": 1} for v in (5, 7)
    }

    record_size: Annotated[ByteCount, Field(ge=32)] = 512
    """Bytes in each record, such as `4KiB`, at least 32."""
    records_per_rank: PositiveInt = 1000
    """Records each rank appends, one op each, dealt to its `procs_per_rank`
    processes in turn, a cap when `duration_s` is set."""
    duration_s: PositiveSeconds | None = None
    """Seconds after which each rank stops appending, the stonewall. Null, the
    default, appends every record, since setup makes every record."""
    procs_per_rank: Annotated[int, Field(ge=1, le=64)] = 1
    """Processes per rank that append, 1 by default. With 2 or more, the rank forks
    that many processes during setup and deals its records to them in turn, and
    each opens `log` with `O_APPEND` itself. The rank then runs no op itself.
    Processes of one rank share one client, as agents on one host do, so the
    outcome fields compare loss within a client and across clients. At most 64."""

    @model_validator(mode="after")
    def _procs_append(self) -> AppendParams:
        if self.procs_per_rank > self.records_per_rank:
            raise ValueError(
                "procs_per_rank must not exceed records_per_rank, got "
                f"{self.procs_per_rank} and {self.records_per_rank}, so every "
                "process appends at least one record"
            )
        return self


class AppendScenario:
    """Check concurrent `O_APPEND`.

    Setup makes the rank's `records_per_rank` records and opens the shared `log` with
    `O_APPEND`, untimed. In the phase `append` an op is one `os.write` of one
    `record_size` record, and a short write raises `IoError` (`io_error`, exit 4). A
    write that meets a storage error leaves its record unsure, and the next op opens
    `log` again. With `procs_per_rank` above 1 each process of the rank opens `log` and
    appends its share of the records as a writer of its own. In verify rank 0 reads
    `log`, and `check_append` counts torn, foreign, repeated, and missing records as
    `append_atomic` violations, which rank 0 also sorts into the phase's
    `hazards.append`. `append_atomic` is promised only on `local`, and a promised
    violation fails the run with `verify_mismatch` (exit 4).

    See the benchmark page.
    """

    name: ClassVar[str] = "coord.append"
    version: ClassVar[int] = 7
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one record append",
        synchronized=False,
        param_scale={"records_per_rank": "per_rank", "record_size": "per_rank"},
    )
    Params = AppendParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self._records: list[bytes] = []
        self._held: HeldFd | None = None
        self._ops: Check | None = None
        self._label = ""
        self._appended = 0
        # The records written through the held fd since it was opened, which a
        # failed close of it leaves unsure.
        self._since: list[int] = []
        self._unsure: list[int] = []
        self._unwritten: list[int] = []
        self._faults = FaultTally()
        self._workers: Workers | None = None

    def phases(self, params: AppendParams) -> list[PhaseSpec]:
        return _phase("append", params.records_per_rank, params.duration_s)

    def setup(self, ctx: RunContext, params: AppendParams) -> None:
        check_shared_mounts(ctx.rank, ctx.mounts, self.name)
        ctx.record_data(IoMode.BUFFERED, Durability.NONE, None)
        (phase,) = self.phases(params)
        self._ops = ctx.check(phase.name, unit="records")
        log = str(ctx.workdir / "log")
        if ctx.rank.rank == 0:
            ctx.read_set("verify", [log])
        rank = ctx.rank.rank
        if params.procs_per_rank == 1:
            self._write_as(params, log, rank, 0)
            return

        def report() -> dict[str, Any]:
            self._close_last()
            return self._state()

        self._workers = Workers(
            params.procs_per_rank, lambda k: f"writer {k} of rank {rank}"
        )
        self._workers.start(
            ctx,
            self.phases(params),
            lambda k: self._write_as(params, log, rank, k),
            lambda phase, rec: self._append(phase, ctx, rec),
            report,
        )

    def _write_as(self, params: AppendParams, log: str, rank: int, k: int) -> None:
        """Make this process writer k of `rank`, which appends every
        `procs_per_rank`-th record of the rank from record k, stamped with its own
        writer index and sequence, and open `log` with `O_APPEND` for it."""
        procs = params.procs_per_rank
        w = rank * procs + k
        self._label = _label(w, procs)
        self._records = [
            _append_record(w, seq, params.record_size)
            for seq in range(len(range(k, params.records_per_rank, procs)))
        ]
        flags = os.O_WRONLY | os.O_APPEND
        self._held = HeldFd(log, os.open(log, flags | os.O_CREAT, 0o644), flags)

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: AppendParams, rec: Recorder
    ) -> None:
        if self._workers is not None:
            self._workers.run_phase(ctx, phase, rec)
            return
        try:
            self._append(phase, ctx, rec)
        finally:
            ctx.defer_call(self._close_last)

    def _append(self, phase: PhaseSpec, ctx: RunContext, rec: Recorder) -> None:
        """Append this writer's records, one op each. A record whose `open` or
        `write` met a storage error is left unjudged in the phase's check by that
        error, and a failed `write` closes its fd at once through `_settle`."""
        assert self._held is not None and self._ops is not None
        held, ops = self._held, self._ops
        for seq in op_range(len(self._records), phase, ctx):
            record = self._records[seq]
            with rec.op(0) as op:
                fd = held.get()
                got = fd if isinstance(fd, Fault) else _append_to(fd, record, held.path)
                if not isinstance(got, Fault):
                    # A partial record shifts every later chunk of the log off its
                    # record boundary, so check_append could no longer judge the
                    # rest. Raising here also keeps the op out of the record.
                    if got < len(record):
                        raise IoError(
                            f"append of {len(record)} bytes to {held.path} wrote {got}"
                        )
                    op.set_bytes(got)
                else:
                    op.fail(got.errno)
            self._appended = seq + 1
            if not isinstance(got, Fault):
                self._since.append(seq)
                continue
            where = f"{self._label} record {seq}"
            ops.read(got, _no_defect, where)
            self._faults.add(where, got)
            if got.syscall == "open":
                self._unwritten.append(seq)
                continue
            self._unsure.append(seq)
            self._settle(held.drop(), where)

    def _settle(self, shut: Fault | None, where: str) -> None:
        """Record in the phase's check, once the held fd closed with `shut`, each
        record written whole through it as judged, outside the phase's window
        unless a fault closed the fd early, and count a close that failed as one
        fault at `where`, which leaves those records unsure."""
        assert self._ops is not None
        for seq in self._since:
            self._ops.read(seq, _no_defect)
        if shut is not None:
            self._faults.add(where, shut)
            self._ops.met(shut, where)
            self._unsure += self._since
        self._since = []

    def _close_last(self) -> None:
        """Close the held log fd that the phase leaves open, after `t1` and
        untimed, as durability `none` requires. On NFS a close is where the
        error of a buffered write shows, so a close that fails is one fault,
        counted as `close <ERRNO>`, and leaves unsure the records written through
        that fd, and the check judges the rest."""
        assert self._held is not None
        held = self._held
        last, held.fd = held.fd, None
        if last is not None:
            self._settle(close_fault(last, held.path), f"{self._label} log close")

    def _state(self) -> dict[str, Any]:
        """Return what rank 0's verify needs of this writer: its records attempted,
        those left unsure and unwritten, and the `FaultTally.doc` of its faults."""
        return {
            "appended": self._appended,
            "unsure": self._unsure,
            "unwritten": self._unwritten,
            "faults": self._faults.doc(),
        }

    def exchange(self, ctx: VerifyContext, params: AppendParams) -> Json:
        """Return what rank 0's verify needs from this rank before it judges the
        log: the `_state` of each writer of the rank."""
        mine = (
            [self._state()]
            if self._workers is None
            else self._workers.complete_reports()
        )
        assert mine is not None, "verify runs only after every phase passed"
        return mine

    def verify(self, ctx: VerifyContext, params: AppendParams) -> Json:
        """On rank 0, read `log` whole and judge it, with every writer's `_state`
        that `exchange` gave it, as `check_append` does, in a check of
        `append_atomic`, and return for rank 0's `judge` the `tally`, with the
        writers' storage errors as its faults, and the `outcome` that
        `append_outcomes` sorts the log into. A storage error of the read or its
        close is a fault of verify, and a read cut by one is judged by the whole
        chunks it got, judging the check and returning its tally only on a
        violation among them, since the rest is unread. Without every rank's
        share no record can be judged, so verify reads nothing. Every other rank
        returns None."""
        shares = list(ctx.shared)
        if ctx.rank.rank != 0 or None in shares:
            return None
        writers = [state for share in shares for state in share]
        appended = [state["appended"] for state in writers]
        maybe = {(w, seq) for w, s in enumerate(writers) for seq in s["unsure"]}
        never = {(w, seq) for w, s in enumerate(writers) for seq in s["unwritten"]}
        path = str(ctx.workdir / "log")
        check = ctx.check("verify")
        log, shut = read_whole_and_close(path)
        data = None if isinstance(log, Fault) else log
        tally = check_append(
            params.record_size,
            appended,
            read_before(log) if data is None else data,
            path,
            maybe,
            never,
            params.procs_per_rank,
            whole=data is not None,
        )
        doc: dict[str, Any] = {}
        also: list[Judgment] = []
        if data is not None or tally.violations:
            faults: Counter[str] = Counter()
            for state in writers:
                faults.update(state["faults"]["faults"])
            tally = tally._replace(faults=dict(sorted(faults.items())))
            # Rank 0 judged each record the tally checked, so a run whose judge
            # does not run keeps those counts. A torn record counts its chunks
            # too, so violations can exceed the records, and each of these
            # judgments judges one record, at least one when it breaks the
            # property. They judge the one read of the log that `check` counts in
            # the storage error of verify, in its `Check.read`, so the check
            # takes its unit.
            holds = ctx.check("verify", "append_atomic")
            words = tally.example or ""
            broken = min(tally.violations, max(tally.checked, 1))
            for k in range(max(tally.checked, broken)):
                also.append((holds, words if k < broken else None, _defect))
            # The judge's tally keeps what these judgments could not count: the
            # violations past one per record and the writers' storage errors.
            doc["tally"] = tally._replace(
                checked=0, violations=tally.violations - broken
            )
        check.read(log, _no_defect, "verify", also=also)
        check.met(shut, "verify")
        if data is not None:
            outcome = append_outcomes(
                params.record_size,
                appended,
                data,
                maybe,
                never,
                ctx.rank.local_world_size,
                path,
                params.procs_per_rank,
            )
            doc["outcome"] = outcome.model_dump(mode="json")
        return doc

    @staticmethod
    def judge(ctx: JudgeContext, params: AppendParams, docs: Sequence[Json]) -> None:
        """Keep the tally of rank 0's doc and record its outcome as the hazards
        of phase `append`, each when rank 0's verify returned it."""
        lead = docs[0]
        if lead is None:
            return
        if (tally := lead.get("tally")) is not None:
            ctx.tally(Tally(*tally))
        if (outcome := lead.get("outcome")) is not None:
            hazards = PhaseHazards(append=AppendOutcome.model_validate(outcome))
            ctx.record_hazards("append", hazards)

    def release(self, ctx: RunContext, params: AppendParams) -> None:
        stop = [] if self._workers is None else [partial(self._workers.stop, ctx)]
        call_each(
            [*stop, partial(close_all, [] if self._held is None else [self._held])]
        )

    def teardown(self, ctx: RunContext, params: AppendParams) -> None:
        remove_shared(ctx, "log")
