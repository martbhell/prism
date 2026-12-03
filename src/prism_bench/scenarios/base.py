# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The contract every scenario codes against: the `Scenario` protocol, the params base
class, the phases a scenario declares, the context the runner hands it with the
`Store` of its findings and the `Check` that records them, the `VerifyContext` and
`JudgeContext` views of that context, `Floor`, the highest value that one reader
read of one unit, and `op_range`, the one stonewall stop rule."""

from __future__ import annotations

import os
import resource
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Literal,
    NamedTuple,
    NoReturn,
    Protocol,
    TypeVar,
    overload,
)

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from prism_bench.clock import Clock
from prism_bench.dist.calibrate import Calibration, on_rank0
from prism_bench.dist.comm import Comm
from prism_bench.dist.context import ContextConflict, RankContext
from prism_bench.errors import (
    ErrorKind,
    PrismError,
    StepFailed,
    UsageError,
    error_chain,
    error_words,
)
from prism_bench.hostfiles import host_listing
from prism_bench.measure import Recorder, SpanKind
from prism_bench.record import (
    ChildRecord,
    Pass,
    PhaseHazards,
    Property,
    RevisitTally,
    ScanTally,
    WorkloadInfo,
    WritebackStage,
)
from prism_bench.storage.cache import CachePolicy, Cursor, Durability, Flush, IoMode
from prism_bench.storage.faults import CutRead, Fault
from prism_bench.storage.posix import MOUNTINFO, mount_entry
from prism_bench.units import parse_bytes
from prism_bench.verdict import (
    EVIDENCE,
    Finding,
    Kept,
    Kind,
    StoreDoc,
    Tallied,
    Tally,
    TeardownTally,
)

if TYPE_CHECKING:
    # The runner imports this module, so the custody it keeps is named for types only.
    from prism_bench.runner import _Custody

Requirement = Literal[
    "torch", "numpy", "fio", "git", "gpu", "root", "direct_io", "conda", "fsspec"
]


def _bytes(value: object) -> object:
    return parse_bytes(value) if isinstance(value, str) else value


ByteCount = Annotated[
    int, Field(ge=0), BeforeValidator(_bytes, json_schema_input_type=int | str)
]
"""A params field holding a byte count, given as an int or as text such as `4KiB`."""


class ParamsBase(BaseModel):
    """The base of every scenario's `Params`: frozen, with unknown fields and
    infinite or NaN numbers rejected, and each field's docstring as its description
    in `prism describe`."""

    model_config = ConfigDict(
        frozen=True, extra="forbid", use_attribute_docstrings=True, allow_inf_nan=False
    )
    added_at_defaults: ClassVar[Mapping[int, Mapping[str, Any]]] = {}
    """The params that the scenario gained without a version bump, keyed by its
    `version` when it gained them, each at the default it was added with, as JSON.
    `prism report` keys a record of that `scenario_version` that lacks one of them
    as if it held that default."""

    def unscaled(self) -> frozenset[str]:
        """Return the work params that these params leave with no scale claim, which
        `workload_for` records as null. Empty unless a scenario's params override
        it, because a declared `param_scale` holds for every value of the others."""
        return frozenset()

    def phase_op_units(self) -> Mapping[str, str]:
        """Return the op of each phase that these params change, by phase name,
        which `workload_for` adds to the scenario's `phase_op_unit`. Empty unless a
        scenario's params override it, because a declared op holds for every value
        of the params."""
        return {}

    def tools(self) -> Mapping[str, str]:
        """Return each tool that these params run, by name, as the command that runs
        it, a name to find on `PATH` or a path, which the runner identifies in
        `node_facts[].tools`. Empty unless a scenario's params override it."""
        return {}

    def world_error(self, world_size: int, nodes: tuple[int, int] | None) -> str | None:
        """Return why these params cannot run on `world_size` ranks, or None. `nodes`
        is the node count and the ranks per node, as `nodes_for` returns them, or
        None when no site gives them, and a rule that needs them then passes.

        Setup raises the message as `ContextConflict` (kind `context_conflict`, exit
        2) through `coord.check_world`, and `validate_plan` reports it for each
        cell. None unless a scenario's params override it.
        """
        return None


P = TypeVar("P", bound=ParamsBase)


@dataclass(frozen=True)
class PhaseSpec:
    """One phase a scenario runs. `iterations` is its op count, a cap when
    `stonewall_ns` is set, which only a scenario with a `duration_s` param does. A
    scenario whose op count depends on the world size or on what it finds on storage
    says in its docstring what `iterations` holds, as `DataRead` does.
    `aligned_start` makes every rank read the phase's `t0` at one instant of rank
    0's clock, picked after the last agreement (docs/timing-protocol.md), for a
    phase whose ranks must hit the target together, such as a hot-file herd.

    A co-phase names in `window` its lead, the phase whose window it shares. It
    follows the lead, with only other co-phases of the same lead between, has the
    lead's `kind`, `cache`, and `stonewall_ns`, and has `iterations` 0, since the
    lead's `run_phase` runs its ops through `RunContext.co_recorders`. Its ops keep
    their own latency population in the lead's window, and its docstring says what
    its op count holds.

    `ops_vary` is true when a rank's op count in the phase depends on its role, on
    what it finds, or on the world size, as when only rank 0 saves, a reader reads
    until a writer's last version, or every rank reads every rank's files, so
    `iterations` is not every rank's op count."""

    name: str
    kind: SpanKind
    cache: CachePolicy
    iterations: int
    stonewall_ns: int | None = None
    window: str | None = None
    aligned_start: bool = False
    ops_vary: bool = False


Json = Any
"""A value that crosses the hub between ranks as `json` encodes it: None, a bool,
an int, a float, a str, or a list or str-keyed dict of them, where a tuple arrives
as a list. An `exchange` share, a `verify` doc, or a raw doc of `keep_raw` that
`json` cannot encode, such as bytes, fails a step of its rank as `internal`
(exit 70) before any rank sends it."""

Mount = tuple[str, Mapping[str, str]]
"""One rank's mount of its target: its filesystem type and its mount options, as
`TargetInfo.fs_type` and `TargetInfo.mount_options` name them."""

T = TypeVar("T")
R = TypeVar("R")
C = TypeVar("C")


class Store:
    """This rank's findings, each counted under its `verdict.Finding` as a
    `verdict.Kept`, in the order first recorded: this rank's own, which each `Check`
    records, and, by job rank, the ones kept for another rank, a `verify_mismatch`
    caught on this rank that names it, and the tallies of a judge on rank 0. The
    runner sets `_pass`, the pass it is in, which each finding and tally records,
    and `_stage`, the stage of the step it runs, which a finding records when its
    caller names no stage. `doc` and `tallied` are its reads. Its writes are
    private, `_add`, `_read`, `_add_doc`, `_tally`, and `_keep_raised`, with
    `_delta`, which marks what a worker sent: `Check`, the `RunContext` methods
    that record, the runner, and `workers.Workers` call them, so scenario code
    records only through those methods. Counts only grow, tallies are only
    added, and nothing clears the store during a run."""

    def __init__(self) -> None:
        self._pass: Pass | None = None
        self._stage = ""
        self._found: dict[Finding, Kept] = {}
        self._named: dict[int, dict[Finding, Kept]] = {}
        self._sent: dict[tuple[int | None, Finding], int] = {}
        self._tallies: list[Tallied] = []
        self._readers: dict[tuple[Pass | None, str, str], Check] = {}

    def _add(
        self,
        stage: str,
        kind: Kind,
        prop: Property | None,
        detail: str,
        words: str,
        n: int = 1,
        rank: int | None = None,
        unit: str = "files",
        name: str = "",
    ) -> None:
        """Count `n` findings of `kind` about `prop`, with `detail`, `unit`, and
        `name`, in `stage` of this pass, the first in words `words`: as this rank's
        own, or with `rank` as that job rank's. While the runner is in its teardown
        step, of `release` and `teardown`, the stage is `teardown` whatever `stage`
        says, so a check made earlier or named otherwise counts its findings there
        as the teardown stage's. Raises `PrismError` with kind `internal` (exit 70),
        a bug in the caller, and counts nothing, when `n` is below 0."""
        if self._stage == "teardown":
            stage = "teardown"
        found = Finding(self._pass, stage, kind, prop, detail, unit, name)
        self._count(rank, found, n, words)

    def _read(
        self, check: Check, kind: Kind, n: int, fault: tuple[str, str] = ("", "")
    ) -> None:
        """Count `n` reads of `check`'s stage in its unit that came to `kind`,
        `read`, `skipped`, or `unread` with `fault`, its key and the words of the
        first, as findings of no property, as `_add` counts them. The reads of
        one unit in one pass and stage are one check's within this process:
        raises `PrismError` with kind `internal` (exit 70), a bug in the
        scenario, and counts nothing, when another check of this store already
        counted reads of that unit there, since a read that several checks judge
        is one `Check.read` with `also`. The counts of a worker's checks, which
        `_add_doc` adds, pass no such test."""
        stage = self._read_owner(check)
        self._readers.setdefault((self._pass, stage, check._unit), check)
        key, words = fault
        self._add(stage, kind, None, key, words, n=n, unit=check._unit)

    def _read_owner(self, check: Check) -> str:
        """Return the stage of `check`'s reads, raising `PrismError` with kind
        `internal` (exit 70) when another check of this store owns its unit in
        the same pass and stage."""
        stage = "teardown" if self._stage == "teardown" else check._stage
        unit = check._unit
        key = (self._pass, stage, unit)
        owner = self._readers.get(key, check)
        if owner is not check:
            raise PrismError(
                ErrorKind.INTERNAL,
                f"a check of {check._prop or 'wrong data'} counts {unit} in {stage}, "
                f"which a check of {owner._prop or 'wrong data'} counts there, where "
                "a read that several checks judge is one Check.read with also",
            )
        return stage

    def _add_doc(self, doc: StoreDoc) -> None:
        """Add each count of `doc`, what `_delta` returned in a worker process of
        this rank, to this store, each finding under the pass and stage the worker
        recorded. A delta holds only what the worker counted since its last one, so
        its counts add, with no test of which check counted the reads of a unit,
        since the worker's checks are not this process's (`_read`)."""
        for rank, *key, n, first in doc:
            self._count(rank, Finding(*key), n, first)

    def _count(self, rank: int | None, key: Finding, n: int, words: str) -> None:
        if n < 0:
            self._refuse_negative(n, key.kind, key.stage)
        found = self._found if rank is None else self._named.setdefault(rank, {})
        kept = found.get(key, Kept(0, words))
        found[key] = kept._replace(n=kept.n + n)

    @staticmethod
    def _refuse_negative(n: int, kind: Kind, stage: str) -> NoReturn:
        """Raise `PrismError` with kind `internal` for the negative count `n`
        of `kind` findings in `stage`."""
        raise PrismError(
            ErrorKind.INTERNAL,
            f"cannot count {n} findings of {kind} in {stage}, since the "
            "counts of a store only grow",
        )

    def doc(self) -> StoreDoc:
        """Return a new copy of the store as it crosses the hub, a
        `verdict.StoreDoc`: this rank's findings, then each named rank's, each in
        the order first recorded."""
        doc: StoreDoc = [[None, *key, *kept] for key, kept in self._found.items()]
        for rank, found in self._named.items():
            doc += [[rank, *key, *kept] for key, kept in found.items()]
        return doc

    def _delta(self) -> StoreDoc:
        """Return what the store counted since the last `_delta`, as `doc` lists
        it with each count less what an earlier delta sent, and each finding first
        recorded since then with its count, 0 included. A worker process sends one
        with each frame it writes, and its rank adds it with `_add_doc`."""
        out: StoreDoc = []
        for rank, *key, n, first in self.doc():
            sent = self._sent.get((rank, Finding(*key)))
            if sent is None or n > sent:
                out.append([rank, *key, n - (sent or 0), first])
                self._sent[rank, Finding(*key)] = n
        return out

    def _tally(self, t: Tally, rank: int | None) -> None:
        """Keep `t`, what a pure checker found for one property, under job rank
        `rank`, None for no single rank, with this pass, as a
        `verdict.TeardownTally` while `_stage` is `teardown`."""
        kept = TeardownTally(*t) if self._stage == "teardown" else t
        self._tallies.append((self._pass, rank, kept))

    def tallied(self) -> tuple[Tallied, ...]:
        """Return every tally kept, in the order kept."""
        return tuple(self._tallies)

    def _keep_raised(self, err: BaseException, rank: int) -> None:
        """Keep each `verify_mismatch` of `err` and of its chain
        (`errors.error_chain`) that no store has kept before, as wrong data of
        `_stage` in its words, `errors.error_words` with its notes so far: under
        the job rank it names when that is another rank than `rank`, this rank,
        and as this rank's own otherwise. It marks each mismatch it keeps, so one
        exception counts once, in the words of its first catch, however often it
        is caught, as when the deferred calls raise a phase's mismatch again with
        a deferred close in its notes. A `StepFailed`, which the agreement that
        decided it already carried, it never keeps. Raises nothing."""
        for found in error_chain(err):
            if (
                isinstance(found, PrismError)
                and found.kind is ErrorKind.VERIFY_MISMATCH
                and not isinstance(found, StepFailed)
                and not hasattr(found, _KEPT)
            ):
                setattr(found, _KEPT, True)
                named = None if found.rank in (None, rank) else found.rank
                self._add(
                    self._stage, "wrong", None, "", error_words(found), rank=named
                )


_KEPT = "prism_kept"
"""The attribute that `Store._keep_raised` sets on each `verify_mismatch` it keeps."""


Judgment = tuple["Check", Any, Callable[[Any], str | None]]
"""Another check's judgment of the read that `Check.read` judges: that check, what
it judges of the read, a value or a `Fault`, and its judge."""


class _Judged(NamedTuple):
    """One check's judgment of one read before it counts: each finding of the
    check's property it records, `(kind, detail, words, n)`, and what the read came
    to in the words of its stage's storage error, `read`, `unread` with `fault`,
    the fault's key and words, or "" for no read."""

    found: list[tuple[Kind, str, str, int]]
    came: Literal["read", "unread", ""]
    fault: tuple[str, str] = ("", "")


def prefix_proves_nothing(held: bytes) -> None:
    """Return None for `held`, the bytes a cut read returned before its fault: the
    `prefix` judge of `Check.read` for a read whose bytes prove nothing alone,
    such as part of a field that only a whole read decides."""


class Check:
    """One check's judgments on this rank, which it records in the rank's `Store` as
    it makes them, under the stage, the property, the unit, and the name that
    `RunContext.check` gave it: each read it judged, and a read judged wrong as
    wrong data when the check names no property, or as a violation of the property
    otherwise. A storage fault that a read or a close meets is a violation only
    when the check's `evidence` names its key, so unread data never invents one. A
    read's fault that the check's `expected` names counts as no event, and any
    other fault as a storage error. Each call of `read` counts once in the words
    of its stage's storage error, as `read` says, and within one process only one
    check counts the reads of a unit in a pass and stage, as `Store._read` says.
    A cut read's bytes before its fault can show a defect too, as `read` says.
    Each planned read that a raise kept unmade counts there once, as skipped, as
    `planned` says. `verdict.outcome` decides what each finding does to the run.
    Nothing here raises for a finding, and nothing removes what it recorded. A
    check raises `PrismError` with kind `internal` (exit 70), a bug in the
    scenario, when it is made with `evidence` but no property, since a fault is
    never wrong data, or with a key in both `evidence` and `expected`, since no
    fault is both a violation and no event."""

    def __init__(
        self,
        store: Store,
        stage: str,
        prop: Property | None,
        evidence: frozenset[str],
        expected: frozenset[str],
        unit: str,
        name: str = "",
    ) -> None:
        if prop is None and evidence:
            raise PrismError(
                ErrorKind.INTERNAL,
                f"check of {stage} names evidence {', '.join(sorted(evidence))} "
                "but no property",
            )
        if both := evidence & expected:
            raise PrismError(
                ErrorKind.INTERNAL,
                f"check of {prop} in {stage} names {', '.join(sorted(both))} as "
                "both evidence and expected",
            )
        self._store = store
        self._stage = stage
        self._prop = prop
        self._evidence = evidence
        self._expected = expected
        self._unit = unit
        self._name = name
        self._defect: Kind = "wrong" if prop is None else "violation"
        self._made = 0
        store._add(stage, "judged", prop, "", "", n=0, name=name)
        store._add(stage, "read", None, "", "", n=0, unit=unit)

    def read(
        self,
        got: T | Fault,
        judge: Callable[[T], str | None],
        where: str = "",
        reads: int = 1,
        also: Sequence[Judgment] = (),
        prefix: Callable[[bytes], str | None] | None = None,
    ) -> T | None:
        """Judge `got`, what one read returned, and return it, or return None for a
        `Fault`, which `judge` never sees. `judge` returns None for a value that
        holds, or the words of what is wrong with it. A fault counts under its
        key, the first in words `<where>: <syscall> of <path> raised <errno>`,
        where `where` names the reader, such as `verify`. A value that stands for
        several of the check's reads, such as the entries one listing showed,
        counts as `reads` reads judged, 0 for a judgment whose reads count
        elsewhere, and a `Fault` as one read, whatever `reads` says.

        `prefix` judges the `held` of a `CutRead`, the bytes the read returned
        before its fault, when they are not empty and the check does not take the
        fault's key as evidence. Words from it count one judged read with its
        defect, in the words `<words> before <syscall> of <path> raised <errno>`,
        beside the fault, which counts as above, and None counts the fault alone.

        `also` holds the judgments of the same read by other checks, each
        `(check, got, judge)` as this check's, which each of them records as its
        own, with no `prefix`. The call is one read of its stage, which the words
        of its storage error count once, in this check's unit, as `reads` reads,
        one for a `Fault`: unread when a fault left the read unread in any of its
        checks, else judged when one of them judged it, and no read when each
        check expected its fault and no `prefix` found a defect. Each judgment
        counts as its judge returns, so a judge that raises keeps the judgments
        before it, the read counts as those judgments made it, and its error
        propagates. Raises `PrismError` with kind `internal` (exit 70) before any
        judge runs: as `Store._read` does, when two checks of the same property
        in one call have different names, and when `got` is a `CutRead` with bytes
        whose key the check neither expects nor takes as evidence, with no
        `prefix` and no `read_before` that took its bytes."""
        if also:
            names = {} if self._prop is None else {self._prop: self._name}
            for check, _, _ in also:
                prop = check._prop
                if prop is not None:
                    name = names.setdefault(prop, check._name)
                    if name != check._name:
                        raise PrismError(
                            ErrorKind.INTERNAL,
                            f"checks of {prop} have different names in one read: "
                            f"{name!r} and {check._name!r}",
                        )
        n = 1 if isinstance(got, Fault) else reads
        cut = got if isinstance(got, CutRead) and got.held else None
        judgments = ((self, got, judge), *also)
        if n > 0 and (
            (cut is not None and prefix is not None and cut.key not in self._evidence)
            or any(
                not isinstance(value, Fault) or value.key not in check._expected
                for check, value, _ in judgments
            )
        ):
            self._store._read_owner(self)
        if (
            cut is not None
            and prefix is None
            and not cut.taken
            and cut.key not in self._expected
            and cut.key not in self._evidence
        ):
            raise PrismError(
                ErrorKind.INTERNAL,
                f"a check of {self._prop or 'wrong data'} in {self._stage} got the "
                f"bytes that a read of {cut.path} returned before {cut.errno}, "
                "with no prefix judge to judge them",
            )
        if n < 0:
            stage = "teardown" if self._store._stage == "teardown" else self._stage
            self._store._refuse_negative(n, "read", stage)
        recorded: list[_Judged] = []
        try:
            for i, (check, value, use) in enumerate(judgments):
                made = check._judged(
                    value, use, where, reads, prefix if i == 0 else None
                )
                for kind, detail, words, k in made.found:
                    check._store._add(
                        check._stage,
                        kind,
                        check._prop,
                        detail,
                        words,
                        n=k,
                        name="" if kind == "unjudged" else check._name,
                    )
                recorded.append(made)
        finally:
            if n and recorded:
                unread = next((r.fault for r in recorded if r.came == "unread"), None)
                if unread is not None:
                    self._store._read(self, "unread", n, unread)
                elif any(r.came == "read" for r in recorded):
                    self._store._read(self, "read", n)
                self._made += n
        return None if isinstance(got, Fault) else got

    def read_events(self, reads: int, violations: int, example: str | None) -> None:
        """Record `reads` judged events as `reads` calls of `read` with a value
        would, with no work per event. The first `violations` violate the
        property, or show wrong data when the check names no property, in the
        words of `example`, and the rest hold. Raises `PrismError` with kind
        `internal` (exit 70) as `Store._read` does, or when `violations` is
        outside [0, reads], or above 0 with no `example`."""
        if not 0 <= violations <= reads or (violations and example is None):
            raise PrismError(
                ErrorKind.INTERNAL,
                f"invalid tally in {self._stage}: {violations} violations of "
                f"{reads} reads with example {example!r}",
            )
        if reads == 0:
            return
        self._store._read(self, "read", reads)
        self._made += reads
        self._store._add(
            self._stage, "judged", self._prop, "", "", n=reads, name=self._name
        )
        if violations and example is not None:
            self._store._add(
                self._stage,
                self._defect,
                self._prop,
                "",
                example,
                n=violations,
                name=self._name,
            )

    def _judged(
        self,
        got: object,
        judge: Callable[[Any], str | None],
        where: str,
        reads: int,
        prefix: Callable[[bytes], str | None] | None = None,
    ) -> _Judged:
        """Return this check's judgment of `got`, what one read returned, by
        `judge`, or of the bytes of a cut read by `prefix`, as `read` records it."""
        if not isinstance(got, Fault):
            words = judge(got)
            found: list[tuple[Kind, str, str, int]] = [("judged", "", "", reads)]
            if words is not None:
                found.append((self._defect, "", words, 1))
            return _Judged(found, "read")
        text = f"{where}: {got.text}" if where else got.text
        if got.key in self._evidence:
            return _Judged([("judged", "", "", 1), ("violation", "", text, 1)], "read")
        facts: list[tuple[Kind, str, str, int]] = []
        if prefix is not None and isinstance(got, CutRead) and got.held:
            words = prefix(got.held)
            if words is not None:
                facts.extend(
                    [
                        ("judged", "", "", 1),
                        (self._defect, "", f"{words} before {got.text}", 1),
                    ]
                )
        came: Literal["read", ""] = "read" if facts else ""
        facts.append(("unjudged", got.key, text, 1))
        if got.key in self._expected:
            return _Judged(facts, came)
        return _Judged(facts, "unread", (got.key, text))

    def leading(self, faults: Sequence[Fault]) -> int:
        """Return the index in `faults`, the storage errors that one read met, of
        the one to judge the read by: the first whose key the check does not
        expect, else 0. A fault whose key the check neither expects nor takes as
        evidence leaves the read unread (`read`)."""
        return next((i for i, f in enumerate(faults) if f.key not in self._expected), 0)

    def skip(self, n: int) -> None:
        """Count `n` reads of the check that it never made and that no fault of
        their own counts, such as the entries that a listing a fault cut short
        never showed, or a file whose read raised and the files after it, which
        add to the total of its stage's storage error words (`verdict._faults`),
        in the check's unit, and to nothing else. Raises `PrismError` with kind
        `internal` (exit 70) as `Store._read` does."""
        if n:
            self._store._read(self, "skipped", n)
            self._made += n

    @contextmanager
    def planned(self, n: int) -> Iterator[None]:
        """Run the block, which plans `n` reads of this check. When the block
        raises, count as skipped each planned read that no `read`, `read_events`,
        or `skip` call counted, before the error propagates. A read that raised and
        every planned read after it so count once each in the words of the
        stage's storage error. However the block ends, it then counts as its `n`
        reads in a block of the check around it. So the reads that it found
        beyond its plan, such as the files a walk finds that a manifest does not
        list, never change what the outer block skips."""
        start = self._made
        try:
            yield
        except BaseException:
            self.skip(max(0, n - (self._made - start)))
            raise
        finally:
            self._made = start + n

    def met(self, fault: Fault | None, where: str = "") -> bool:
        """Count `fault`, which a call outside a judged read met, such as the close
        after one, at `where`, and return whether there was one."""
        if fault is None:
            return False
        words = f"{where}: {fault.text}" if where else fault.text
        if fault.key in self._evidence:
            self._store._add(
                self._stage, "violation", self._prop, "", words, name=self._name
            )
        else:
            self._store._add(self._stage, "fault", self._prop, fault.key, words)
        return True


class PropertyCheck(Check):
    """A `Check` of a property, which can also count a wait that ended late. A
    check of wrong data has no `late`, since a wait proves no data wrong and
    names no property whose check could count it as unproved."""

    def __init__(
        self,
        store: Store,
        stage: str,
        prop: Property,
        evidence: frozenset[str],
        expected: frozenset[str],
        unit: str,
        name: str = "",
    ) -> None:
        super().__init__(store, stage, prop, evidence, expected, unit, name)
        self._property = prop

    def late(self, words: str) -> None:
        """Count a wait that passed its deadline before any read broke the check's
        property, which leaves the property unproved, in words `words`."""
        self._store._add(
            self._stage, "late", self._property, "", words, name=self._name
        )


class Floor:
    """The highest value that one reader read of one unit, from `start`, which a
    later read of the unit must not fall below. Nothing lowers or resets it."""

    def __init__(self, start: int = 0) -> None:
        self._value = start

    def see(self, value: int) -> int | None:
        """Return the floor when `value` is below it, which leaves the floor, and
        else raise the floor to `value` and return None."""
        if value < self._value:
            return self._value
        self._value = value
        return None

    def below(self, value: int) -> bool:
        """Return whether `value` is below the floor, which leaves the floor."""
        return value < self._value


@dataclass(frozen=True)
class RunContext:
    """What one rank's scenario sees of the run. `sleep` waits the given ns, and
    `workdir` is `<target>/prism-<run_id>`, which the runner creates and removes.
    `proc_stat` maps each phase this rank ran to the texts of `/proc/stat` that the
    runner read before its last agreement ahead of `t0` and just after `t1`, each
    None where the file cannot be read, so a call the phase deferred finds the
    phase's entry. `proc_io` maps each such phase to the two texts of
    `/proc/self/io`, each of one read(2), that the runner read last before that
    agreement and first after `t1`, each None where the file cannot be read.
    `counter_reads` maps each such phase to the two values of each read passed to
    `read_around`, taken beside the texts of `/proc/stat`. All three keep the
    readings of a shared window under its lead's name only.
    `indexed` holds the phases in which `op_range` gave this rank an
    index under a stonewall, and the runner removes a phase's name once the phase
    ends. On rank 0, `calibrations` holds the run's start calibration and, once
    the runner has made it before the last `verify`, its end calibration, and on
    any other rank it stays empty. While the runner runs a lead phase,
    `co_recorders` maps the name of each of its co-phases to the co-phase's
    `Recorder`, and it is empty otherwise. `cursor` is the fd of this rank's
    target that the runner opened before the job wrote, through which each
    `storage.cache.sync_filesystems` of the run runs the `syncfs` of the target's
    filesystem, or None when that open failed or the caller passes none.
    `writeback` holds each `syncfs` fault that `record_writeback` kept, with its
    stage, in order, which the record keeps in `writeback_errors`.

    `store` holds this rank's findings, which each `check` records, and the
    tallies of each `tally`, and nothing clears it during the run. `mounts` holds each
    distinct `Mount` of the job's ranks once, in the order of the lowest rank that holds
    it, as the runner reads them before the run id, and `promises` the properties that
    all of them promise (`runner.common_promises`), less what the scenario's optional
    `unpromised` returns for this rank (`runner._JobLayout.context`), which
    `verdict.fold` and `verdict.outcome` read for a property unless a mark of `witness`
    decides it (`verdict.Kind`). Both are empty unless the caller passes them, and so
    is `declared`, the properties the site declares for the job's targets
    (`JobSpec.promises`), which a mount of class `other` promises. `step`
    refuses to run when `per_rank` is True, as the runner sets it for a scenario
    of `runner.PER_RANK_SCENARIOS`. `shared` holds what the runner gathered of
    every rank's `exchange` share, in rank order, with None for a rank whose
    `exchange` failed, and is empty while it gathered none. What rank 0 holds of
    every rank's findings and failures, which `verdict.outcome` decides the run
    from, the runner keeps in `_custody`, which only `step` reads, to agree on a
    step (`runner.agree_step`)."""

    rank: RankContext
    comm: Comm
    clock: Clock
    sleep: Callable[[int], None]
    target: Path
    run_id: str
    promises: frozenset[Property] = frozenset()
    mounts: tuple[Mount, ...] = ()
    per_rank: bool = False
    declared: frozenset[Property] = frozenset()
    deferred_fds: list[int] = field(default_factory=list, init=False, repr=False)
    deferred_calls: list[Callable[[], None]] = field(
        default_factory=list, init=False, repr=False
    )
    next_calls: list[Callable[[], None]] = field(
        default_factory=list, init=False, repr=False
    )
    verified_calls: list[Callable[[], None]] = field(
        default_factory=list, init=False, repr=False
    )
    data_fields: dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    phase_files: dict[str, list[str]] = field(
        default_factory=dict, init=False, repr=False
    )
    phase_writeback: dict[str, list[str]] = field(
        default_factory=dict, init=False, repr=False
    )
    phase_trees: dict[str, list[str]] = field(
        default_factory=dict, init=False, repr=False
    )
    read_sets: dict[str, list[str]] = field(
        default_factory=dict, init=False, repr=False
    )
    raw_docs: dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    scan_tallies: dict[str, ScanTally] = field(
        default_factory=dict, init=False, repr=False
    )
    revisit_tallies: dict[str, RevisitTally] = field(
        default_factory=dict, init=False, repr=False
    )
    proc_stat: dict[str, tuple[str | None, str | None]] = field(
        default_factory=dict, init=False, repr=False
    )
    proc_io: dict[str, tuple[bytes | None, bytes | None]] = field(
        default_factory=dict, init=False, repr=False
    )
    child_records: dict[str, ChildRecord] = field(
        default_factory=dict, init=False, repr=False
    )
    counters: dict[str, Callable[[], int | None]] = field(
        default_factory=dict, init=False, repr=False
    )
    counter_reads: dict[str, dict[str, tuple[int | None, int | None]]] = field(
        default_factory=dict, init=False, repr=False
    )
    hazards: dict[str, PhaseHazards] = field(
        default_factory=dict, init=False, repr=False
    )
    indexed: set[str] = field(default_factory=set, init=False, repr=False)
    co_recorders: dict[str, Recorder] = field(
        default_factory=dict, init=False, repr=False
    )
    calibrations: list[Calibration] = field(
        default_factory=list, init=False, repr=False
    )
    offload_phases: set[str] = field(default_factory=set, init=False, repr=False)
    writeback: list[tuple[WritebackStage, Fault]] = field(
        default_factory=list, init=False, repr=False
    )
    store: Store = field(default_factory=Store, init=False, repr=False)
    shared: list[Json] = field(default_factory=list, init=False, repr=False)
    _custody: _Custody | None = field(default=None, repr=False, kw_only=True)
    cursor: Cursor | None = field(default=None, repr=False, kw_only=True)

    @property
    def workdir(self) -> Path:
        return self.target / f"prism-{self.run_id}"

    @overload
    def check(
        self,
        stage: str,
        prop: None = None,
        *,
        expected: frozenset[str] = frozenset(),
        unit: str = "files",
        name: str = "",
    ) -> Check: ...

    @overload
    def check(
        self,
        stage: str,
        prop: Property,
        *,
        evidence: frozenset[str] | None = None,
        expected: frozenset[str] = frozenset(),
        unit: str = "files",
        held_open: bool = False,
        name: str = "",
    ) -> PropertyCheck: ...

    def check(
        self,
        stage: str,
        prop: Property | None = None,
        *,
        evidence: frozenset[str] | None = None,
        expected: frozenset[str] = frozenset(),
        unit: str = "files",
        held_open: bool = False,
        name: str = "",
    ) -> Check:
        """Return the `Check` that records in `store` the judgments made in `stage`,
        the stage of the step that makes them, such as a phase name, `setup`, or
        `verify`, of wrong data when `prop` is None, or else the `PropertyCheck`
        of `prop`, the only kind of check with `late`. `name` keeps the judgments
        of two checks of one stage and property under keys of their own, and
        leaves out the stage's reads and storage faults. `evidence` names the
        fault keys, such as `open ENOENT`, that count as a violation of `prop`,
        `verdict.EVIDENCE` of `prop` when None, and `expected` those that a read
        meets which count as no event, such as an ENOENT of a name that a
        listing's race removed. A check of wrong data takes no `evidence`, which
        its overload makes a type error. `unit` names what one judged read
        reads, as the words of a storage error count it, such as `3 of 4 files
        checked`, where each `Check.read` counts once, in the unit of its check,
        and within one process only one check counts the reads of a unit in a
        pass and stage, so a read that several checks judge is one `read` with
        `also` (`Store._read`). Each planned read that a raise kept unmade counts there
        once, as skipped (`Check.planned`). A check that judges nothing still
        names `prop` as checked, with no event judged, and its unit in those
        words. Raises `PrismError` with kind `internal` (exit 70), as `Check`
        does, when `evidence` names a key and `prop` is None, or when a key is
        both evidence, `verdict.EVIDENCE`'s included, and expected. `held_open`
        says that the check's reads race a rename over a file that a client
        holds open, and when the promise table then takes `prop` from every
        rank's mount (`coord.HELD_OPEN`), the check records a `held_open` mark,
        so `prop` is not promised in the run (`verdict.Kind`)."""
        if prop is None:
            return Check(
                self.store, stage, None, evidence or frozenset(), expected, unit, name
            )
        if evidence is None:
            evidence = EVIDENCE.get(prop, frozenset())
        check = PropertyCheck(self.store, stage, prop, evidence, expected, unit, name)
        if held_open and held_open_unpromised(self, prop):
            self.store._add(stage, "held_open", prop, "", "", n=0)
        return check

    def tally(self, t: Tally, rank: int | None = None) -> None:
        """Keep `t`, what a pure checker in rank 0's `judge` found for one property
        from every rank's doc, under job rank `rank`, or None for no single rank,
        in `store` (`Store._tally`), with the pass the runner is in."""
        self.store._tally(t, rank)

    @overload
    def step(self, fn: Callable[[], R], *, bound: str | None = None) -> list[R]: ...

    @overload
    def step(
        self,
        fn: Callable[[], R],
        combine: Callable[[list[R]], C],
        *,
        bound: str | None = None,
    ) -> C: ...

    def step(
        self,
        fn: Callable[[], Any],
        combine: Callable[[list[Any]], Any] | None = None,
        *,
        bound: str | None = None,
    ) -> Any:
        """Run `fn` on this rank under the runner's capture, as one step that every
        rank takes, and agree on it as the runner agrees on its own steps: raise
        on every rank the failure the ranks agreed on, or return on every rank
        every rank's result in rank order, or what rank 0's `combine` made of
        them. A scenario calls it in setup or a phase for a collective that
        follows work that can fail, so a rank that failed still meets the others.

        With `bound`, words that name `fn`'s call such as torch group start, `fn`
        runs in a thread of its own and this rank waits for it at most
        `PRISM_RDZV_TIMEOUT_S`, checking every second that every rank is alive. A
        rank whose `fn` still runs then fails its part with kind `scenario_error`
        and words that name the stage, the call, each rank whose `fn` still runs,
        and the innermost Python frame of each, grouped by frame, with at most
        four groups listed, each naming at most eight ranks or ranges of ranks
        and then a count of its other ranks (runner._bounded).
        The call goes on in its thread, so the runner leaves the scenario's
        `release` out, and `prism run` ends the process with `os._exit` once its
        output is flushed.

        Each result crosses the hub as JSON, and so does what `combine` made, on
        rank 0 too, so a tuple arrives as a list. A result that JSON cannot
        encode fails its rank's part with kind `internal`, and a `combine` that
        raises fails rank 0's part. The failure raised is a `StepFailed` of what
        rank 0 decides from every rank's failure in the step and every rank's
        findings, which the agreement carries to rank 0 (`runner.agree_step`):
        `verdict.outcome` of them until the ranks agreed on a failure, and from
        then on that failure with what came after it as a note, or wrong data
        found after it, when that failure is no wrong data, with that failure as
        its note (`runner._decide`).
        A scenario of `runner.PER_RANK_SCENARIOS` takes no step, since a target
        list, a neighbor, or `node_sweep` runs it on only some of the job's
        ranks: there `step` raises `PrismError` with kind `internal` before it
        meets any rank (`per_rank`)."""
        # The runner holds the capture and the agreement of every step, and it
        # imports this module.
        from prism_bench.runner import agree_step

        failure, value = agree_step(self, fn, combine, bound=bound)
        if failure is not None:
            raise StepFailed(failure)
        return value

    def defer_close(self, fd: int) -> None:
        """Queue `fd`, which the runner closes after `t1` and before the closing
        barrier, untimed, as durability `none` requires (docs/timing-protocol.md)."""
        self.deferred_fds.append(fd)

    def defer_call(self, fn: Callable[[], None]) -> None:
        """Queue `fn`, which the runner calls once after it closes the deferred fds,
        so after `t1` and before the closing barrier, untimed, also after a failed
        phase, and also on a survivor after a lost rank ended the phase, with no
        collective, since each collective then raises `RankLost` at once. A
        `verify_mismatch` that `fn` raises is kept in `store`, also behind the
        phase's own error."""
        self.deferred_calls.append(fn)

    def defer_next(self, fn: Callable[[], None]) -> None:
        """Queue `fn`, work that readies a later phase, such as a warmup, or that
        judges the phase's reads with heavy work, such as hashing, which the
        runner calls once every node has read the phase's closing counters, after
        a barrier, untimed, also after a failed phase, so neither those counters
        nor another rank's window holds it. When a lost rank ends the phase before
        then, a survivor calls it alone as it meets the loss, after the deferred
        fds and the `defer_call` work, with no barrier and no collective, as
        `defer_call` says. A `verify_mismatch` that `fn` raises is kept in `store`,
        also behind the phase's own error. Work that another rank waits for inside
        the phase, such as a count that ends its wait, goes to `defer_call`, which
        runs before the closing barrier."""
        self.next_calls.append(fn)

    def read_around(self, name: str, read: Callable[[], int | None]) -> None:
        """Have the runner call `read`, which must raise nothing, beside each of its
        two reads of `/proc/stat` around every phase, before its last agreement
        ahead of `t0` and just after `t1`, so outside the phase window, and keep
        the two values as `counter_reads[<phase>][name]`. A scenario calls it in
        `setup`, and a call the phase deferred finds the phase's values."""
        self.counters[name] = read

    def after_verify(self, fn: Callable[[], None]) -> None:
        """Queue `fn`, which the runner calls only once every rank's `verify` of the
        pass has passed, as a step of its own whose failure fails the run. A
        failed `verify` on any rank drops it uncalled."""
        self.verified_calls.append(fn)

    def witness(
        self,
        text: str,
        prop: Property | None = None,
        promised: bool = True,
        count: int = 1,
    ) -> None:
        """Keep `count` defects that a read showed, the first in words `text`, such
        as a reader's read of bytes that the writer never wrote, in `store`, in the
        stage of the step the runner is in: with no `prop` as wrong data, which
        always fails the run, else as `witnessed` violations of `prop`, which the
        scenario's verify may count again in its checks (`verdict.fold`), with a
        `promised` finding of `prop` when `promised`, so that `verdict.outcome`
        fails the run on them, and with an `unpromised` one otherwise, which takes
        `prop` out of `promises` unless some rank made a `check` of `prop`
        (`verdict.Kind`). A scenario that judges its reads with `check` does not
        call it, as the runner decides what its mounts promise. In a worker process
        of `workers.Workers` the defects reach the rank with the next frame the
        worker writes."""
        stage = self.store._stage
        if prop is None:
            self.store._add(stage, "wrong", None, "", text, count)
            return
        self.store._add(stage, "witnessed", prop, "", text, count)
        mark: Kind = "promised" if promised else "unpromised"
        self.store._add(stage, mark, prop, "", "", 0)

    def record_data(
        self,
        io_mode: IoMode,
        durability: Durability | Flush | None,
        seed: int | None,
        distinct: int | None = None,
    ) -> None:
        """Set the record's `io_mode`, `durability`, and `data_pattern`, which is
        `seeded:<seed>`, then `; distinct<=<distinct>` when `distinct` is set. A
        scenario that moves file data calls it in `setup`, the record keeps rank
        0's values, and all three stay null without a call. `durability` None
        records null, for a scenario whose ops apply no durability action. `seed`
        None records a null `data_pattern`, for a scenario whose bytes no seed
        param sets. `distinct` bounds the distinct bytes among the bytes that the
        record counts, for a scenario whose files repeat data, so storage that
        deduplicates or compresses can store far fewer bytes. A scenario that
        learns it only from a file it wrote may call again in `verify`, and a
        run that fails before that call records no bound."""
        pattern = None if seed is None else f"seeded:{seed}"
        if pattern is not None and distinct is not None:
            pattern += f"; distinct<={distinct}"
        self.data_fields.update(
            io_mode=io_mode.value,
            durability=None if durability is None else durability.value,
            data_pattern=pattern,
        )

    def record_writeback(self, stage: WritebackStage, fault: Fault) -> None:
        """Keep `fault`, a `syncfs` fault of `stage`, in `writeback`, for the
        record's `writeback_errors`. A scenario that calls
        `storage.cache.sync_filesystems` passes `cursor` and this method, bound
        to its stage, as `keep`."""
        self.writeback.append((stage, fault))

    def cache_files(self, phase: str, paths: Sequence[str]) -> None:
        """Name files that phase `phase` reads, which the runner brings to the
        phase's cache policy. A scenario that reads a dataset it did not write
        under `workdir` calls it in `setup`, once per phase, or, for files an
        earlier phase writes, in a call that phase queues with `defer_call`,
        which runs before the runner prepares the next phase. Every cache policy
        opens or stats each named file on each node that names it, just before the
        phase, which leaves its name and attributes cached on that node. A named
        file that does not exist has nothing to prepare, and the phase's
        `cache.missing` counts it."""
        self.phase_files[phase] = list(paths)

    def write_back(self, phase: str, paths: Sequence[str]) -> None:
        """Name files this rank wrote and another node reads under `cold` in
        phase `phase`, replacing any list named before for that phase. At the
        start of the phase's preparation, before any node's drop hook and before
        any rank advises a file, this rank writes them back with
        `storage.cache.sync_filesystems`, which keeps each `syncfs` fault with
        the stage `prepare`. When one of the named files reports the error, the
        phase fails in preparation with kind `io_error` naming the file, and the
        record keeps the phases before it. A missing file has nothing to write
        back. Call this in `setup`, in an earlier phase, or in a call that
        earlier phase defers, before the runner prepares `phase`. A rank that
        does not run `phase` never writes the files back."""
        self.phase_writeback[phase] = list(paths)

    def cache_trees(self, phase: str, dirs: Sequence[str]) -> None:
        """Name the directories whose files phase `phase` reads, replacing any list
        named before. A directory stands for every regular file under it when the
        phase is prepared. A rank that never calls this for a phase stands for its
        workdir. An empty list stands for nothing. A co-phase is prepared with its
        lead, so name its reads under the lead's name. Name only directories that
        exist when the phase is prepared. A missing one has nothing to prepare,
        so the phase runs, its readers meet the missing path, and the phase's
        `cache.missing` counts it. Call it in `setup`, or from a call that an earlier
        phase passes to `defer_call`."""
        self.phase_trees[phase] = list(dirs)

    def read_set(self, stage: str, paths: Sequence[str | os.PathLike[str]]) -> None:
        """Name the files and directories this rank reads in `stage`, a phase name
        or `verify`, each read judged by a check, the file a check judges most
        directly first. A directory names every file under it. A scenario calls
        it in `setup`, once per stage. The runner never reads it:
        `tools/fault_matrix.py` lands its faults in stored data on these files,
        and `tools/check_scenario.py` checks that `verify` reads each path named
        for it."""
        self.read_sets[stage] = [os.fspath(p) for p in paths]

    def keep_raw(self, phase: str, doc: Any) -> None:
        """Keep `doc`, the JSON output of the external tool that ran phase `phase` on
        this rank. The runner gathers it with the phase, and rank 0 writes it to
        `<out>/<run_id>-<family>/r<rank>-<phase>.json`, where `<family>` is the
        scenario name up to its first dot, such as `fio`. The name `verify` keeps a
        doc of the verify stage, which the runner gathers once every rank's verify
        has passed, and rank 0 writes as `r<rank>-verify.json` in the same
        directory. A failed verify writes no such doc. So no phase is named
        `verify`, and `fio.job` refuses a job file section of that name."""
        self.raw_docs[phase] = doc

    def keep_scans(self, phase: str, tally: ScanTally) -> None:
        """Keep `tally`, this rank's paced scans of phase `phase`. The runner gathers
        it with the phase, and rank 0 reduces every rank's to the phase's `scans`
        and to the `per_call` of its client counters."""
        self.scan_tallies[phase] = tally

    def keep_revisit(self, phase: str, tally: RevisitTally) -> None:
        """Keep `tally`, this rank's revisit schedule of phase `phase`. The runner
        gathers it with the phase, and rank 0 reduces every rank's to the phase's
        `revisit`."""
        self.revisit_tallies[phase] = tally

    def keep_child(self, phase: str, record: ChildRecord) -> None:
        """Keep `record`, the child processes of this rank's ops in phase `phase`. The
        runner gathers it with the phase, and rank 0 sums every rank's into the
        phase's `child`. A scenario calls it from a call it passed to `defer_call`,
        which finds the phase's `proc_io`."""
        self.child_records[phase] = record

    def judge_offload(self, phase: str) -> None:
        """Have rank 0 judge from the NFS client counters of phase `phase` whether
        the server did the phase's `copy_file_range` copies itself, as the
        phase's `copy_offload`. A scenario whose ops copy with `copy_file_range`
        calls it in `setup`, once per such phase."""
        self.offload_phases.add(phase)

    def record_hazards(self, phase: str, hazards: PhaseHazards) -> None:
        """Set the `hazards` of measured phase `phase` of the record, which keeps
        rank 0's whether the run passes or fails. The record gives them to every
        measured phase of that name, such as each sub-phase of a `node_sweep` job.
        `JudgeContext` offers it to a scenario's `judge`, which runs on rank 0 only,
        and `VerifyContext` has none. Raises `PrismError` with kind `internal`
        (exit 70) when `phase` already has hazards, and the runner raises it after
        `verify` and after `judge` when `phase` names no measured phase
        (`runner._check_hazards`), both bugs in the scenario."""
        if phase in self.hazards:
            raise PrismError(
                ErrorKind.INTERNAL, f"hazards of phase {phase!r} recorded twice"
            )
        self.hazards[phase] = hazards

    def to_rank0(self, rank: int, t_ns: int) -> tuple[int, int]:
        """Return the earliest and latest readings of rank 0's clock at the instant
        rank `rank` read `t_ns` on its own, by `calibrate.on_rank0` with
        `calibrations`, so a scenario can bound a delay between events that two
        ranks timed. Only rank 0 holds the offsets, so only rank 0 calls it, and on
        any other rank it raises `PrismError` with kind `internal` (exit 70)."""
        if self.rank.rank != 0:
            raise PrismError(
                ErrorKind.INTERNAL,
                f"to_rank0 is rank 0's, called on rank {self.rank.rank}",
            )
        start, *end = self.calibrations
        return on_rank0(t_ns, rank, start, end[0] if end else None)


def held_open_unpromised(ctx: RunContext, prop: Property) -> bool:
    """Return whether a `RunContext.check` of `prop` made with `held_open` marks
    `prop` unpromised in the run: `ctx.promises` holds `prop`, but the run's mounts
    do not promise it for a file that a client holds open while a rename replaces it
    (`coord.HELD_OPEN`)."""
    # The runner imports this module.
    from prism_bench.runner import common_promises

    return prop in ctx.promises and prop not in common_promises(
        ctx.mounts, held_open=True, declared=ctx.declared
    )


class VerifyContext(Protocol):
    """What a scenario's `verify` and `exchange` see of the run: a view of
    `RunContext`, which satisfies it, with no `comm`, so a collective there fails
    the type check and every collective of the verify step stays the runner's."""

    @property
    def rank(self) -> RankContext: ...

    @property
    def clock(self) -> Clock: ...

    @property
    def sleep(self) -> Callable[[int], None]: ...

    @property
    def target(self) -> Path: ...

    @property
    def workdir(self) -> Path: ...

    @property
    def run_id(self) -> str: ...

    @property
    def promises(self) -> frozenset[Property]: ...

    @property
    def shared(self) -> Sequence[Json]: ...

    @overload
    def check(
        self,
        stage: str,
        prop: None = None,
        *,
        expected: frozenset[str] = frozenset(),
        unit: str = "files",
        name: str = "",
    ) -> Check: ...

    @overload
    def check(
        self,
        stage: str,
        prop: Property,
        *,
        evidence: frozenset[str] | None = None,
        expected: frozenset[str] = frozenset(),
        unit: str = "files",
        held_open: bool = False,
        name: str = "",
    ) -> PropertyCheck: ...

    def keep_raw(self, phase: str, doc: Any) -> None: ...

    def after_verify(self, fn: Callable[[], None]) -> None: ...

    def record_data(
        self,
        io_mode: IoMode,
        durability: Durability | Flush | None,
        seed: int | None,
        distinct: int | None = None,
    ) -> None: ...


class JudgeContext(Protocol):
    """What a scenario's `judge` sees on rank 0: a view of `RunContext`, which
    satisfies it, with no `comm`. `check` records rank 0's own reads, `tally` what
    a pure checker found from every rank's doc, and `record_hazards` the hazards
    of a measured phase."""

    @property
    def promises(self) -> frozenset[Property]: ...

    @overload
    def check(
        self,
        stage: str,
        prop: None = None,
        *,
        expected: frozenset[str] = frozenset(),
        unit: str = "files",
        name: str = "",
    ) -> Check: ...

    @overload
    def check(
        self,
        stage: str,
        prop: Property,
        *,
        evidence: frozenset[str] | None = None,
        expected: frozenset[str] = frozenset(),
        unit: str = "files",
        held_open: bool = False,
        name: str = "",
    ) -> PropertyCheck: ...

    def tally(self, t: Tally, rank: int | None = None) -> None: ...

    def record_hazards(self, phase: str, hazards: PhaseHazards) -> None: ...

    def keep_raw(self, phase: str, doc: Any) -> None: ...

    def to_rank0(self, rank: int, t_ns: int) -> tuple[int, int]: ...


class Scenario(Protocol[P]):
    """A workload PRISM can run. The class docstring's first line is its summary in
    `prism list`. Only `run_phase` is timed, and only inside `rec.op` spans.
    `version`, from 1, goes up by one with each change to what the scenario
    measures, so records of two versions never pool or compare. `workload` says what
    one op is, whether ops are synchronized, and how each work param scales, and
    a record holds what `workload_for` returns for its params. A scenario names the
    phases whose op is one child process in an optional class attribute
    `child_phases` that `tools/check_scenario.py` reads, a frozenset, or a static
    method that returns one for the params when they decide it. A scenario whose
    ranks hold worker processes, threads, descriptors, or connections past `setup`
    stops and closes them in an optional method `release(ctx, params)`, which meets
    no other rank. The runner looks it up by name and calls it before `teardown`.

    A scenario outside `runner.PER_RANK_SCENARIOS` whose ranks must learn each
    other's facts before one can judge its own reads defines an optional method
    `exchange(ctx: VerifyContext, params) -> Json`, this rank's share, which the
    runner gathers from every rank into `ctx.shared` before it calls `verify`. One
    that judges what needs several ranks' reads defines an optional static method
    `judge(ctx: JudgeContext, params, docs: Sequence[Json]) -> None`, which the
    runner calls on rank 0 with every rank's `verify` doc in rank order, and only
    when every rank's `verify` returned one, so no judge sees the data a failed or
    lost rank never sent. One whose check of a property cannot hold the mounts to
    their promise for some params, such as reads that race a rename over a file
    that a reader holds open, defines an optional static method
    `unpromised(params, rank, mounts, promises) -> frozenset[Property]`, whose
    result the runner takes out of `RunContext.promises` before `setup`
    (`runner._JobLayout.context`). `mounts` holds each distinct mount of the job's
    ranks once, in the order of the lowest rank that holds it. The runner looks up
    all three by name."""

    name: ClassVar[str]
    version: ClassVar[int]
    workload: ClassVar[WorkloadInfo]
    Params: type[P]
    requires: ClassVar[frozenset[Requirement]]

    def phases(self, params: P) -> Sequence[PhaseSpec]:
        """Return the phases to run, in order. A warmup phase comes before the
        measured phase it prepares, as `metadata.stat` puts each `warm-<s>` before
        its `stat-<s>`."""

    def setup(self, ctx: RunContext, params: P) -> None:
        """Prepare this rank's files under `ctx.workdir`. A check that depends on
        `params` runs here and raises `RequirementMissing` (`missing_dependency`)."""

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: P, rec: Recorder
    ) -> None:
        """Run `phase`'s ops on this rank, each inside one `rec.op` span, looping over
        `op_range`. Any exception other than a `PrismError` is a
        `scenario_error`."""

    def verify(self, ctx: RunContext, params: P) -> Json | None:
        """Read back what the phases left, record each judgment with `ctx.check` as
        it is made, and return what rank 0's `judge` needs from this rank, or None.
        The runner passes its `RunContext`, and a scenario declares `ctx` as the
        `VerifyContext` view, which has no `comm`. It raises only for a failure
        that ends this rank's verify, and never for a finding."""

    def teardown(self, ctx: RunContext, params: P) -> None:
        """Remove the files that `setup` and the phases made. It runs after the
        optional `release`, also when `release` raised, once every rank agreed that
        the run, or a victim's pass, passed or failed. A rank that leaves the run
        before that, because it met a lost rank, got SIGTERM, or met an exception
        the runner does not catch, does not run it, since rank 0 may still be
        reading that rank's files in verify (docs/timing-protocol.md#the-runner)."""


def workload_for(
    scenario: Scenario[P], params: P, phases: Sequence[PhaseSpec]
) -> WorkloadInfo:
    """Return the `WorkloadInfo` of a run of `scenario` with `params`, whose phases
    are `phases`: its declared `workload`, with each param that `params.unscaled()`
    names scaled null, each phase op that `params.phase_op_units()` names in place of
    the declared one, and in `phase_op_unit` only the phases of `phases`. Raises
    nothing."""
    unscaled = params.unscaled()
    scale = scenario.workload.param_scale
    ops = {**scenario.workload.phase_op_unit, **params.phase_op_units()}
    names = {p.name for p in phases}
    return scenario.workload.model_copy(
        update={
            "param_scale": {p: None if p in unscaled else s for p, s in scale.items()},
            "phase_op_unit": {p: u for p, u in ops.items() if p in names},
        }
    )


def memory_share(rank: RankContext) -> int:
    """Return the bytes of the host's physical memory over `rank.local_world_size`,
    the most memory a scenario's setup lets one rank keep for the run. Raises
    nothing."""
    pages = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return pages // rank.local_world_size


def op_range(n: int, phase: PhaseSpec, ctx: RunContext) -> Iterator[int]:
    """Yield the op indices `0` to `n - 1` of `phase`, cut at its stonewall deadline.

    Every scenario loops over this, so the stop rule lives in one place and every
    scenario stops the same way. With `phase.stonewall_ns` None it is `range(n)` and
    reads no clock. Otherwise its first step reads `ctx.clock` as `start`, and
    before each index after 0 it stops once
    `ctx.clock.now_ns() >= start + phase.stonewall_ns`. When `n` is above 0 it
    always yields 0, and it first adds `phase.name` to `ctx.indexed`, which tells
    the runner that this rank had work in the phase (docs/metrics.md,
    `exhausted_ranks`).
    """
    if phase.stonewall_ns is None:
        yield from range(n)
        return
    deadline = ctx.clock.now_ns() + phase.stonewall_ns
    if n > 0:
        ctx.indexed.add(phase.name)
    for i in range(n):
        if i and ctx.clock.now_ns() >= deadline:
            return
        yield i


def reserve_fds(files: int, lower: str) -> None:
    """Make room under RLIMIT_NOFILE for `files` more open files, beside the
    descriptors this process holds and a margin of 64, by raising the soft limit when
    it is lower. Never lowers a limit. A hard limit below the need, or a soft limit
    that setrlimit refuses to raise, raises `UsageError` (`validation`, exit 2),
    whose message names `lower`, the params that set `files`. Every scenario whose
    phase hands fds to `RunContext.defer_close` under durability `none` calls it in
    `setup` with the most fds one process defers in one phase."""
    # Under `none` every created file stays open until the phase ends, beside the
    # descriptors the rank already holds, such as job rank 0's hub socket to every
    # peer. /dev/fd lists them on Linux, where it links to /proc/self/fd (proc(5)),
    # and on macOS (fd(4)). Linux caps the limit at fs.nr_open (getrlimit(2)), so it
    # is never RLIM_INFINITY, which is -1 there. macOS reports a hard limit of
    # RLIM_INFINITY but refuses a soft limit above kern.maxfilesperproc, so
    # setrlimit can fail below the hard limit.
    held = len(os.listdir("/dev/fd"))
    need = files + held + 64
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    needs = (
        f"durability=none keeps {files} files open until the phase ends, beside "
        f"the {held} file descriptors this rank holds, so it needs {need}, but"
    )
    if hard < need:
        raise UsageError(
            ErrorKind.VALIDATION,
            f"{needs} the hard RLIMIT_NOFILE is {hard}: lower {lower} or raise it "
            "with ulimit -Hn",
        )
    if soft < need:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (need, hard))
        except (ValueError, OSError):
            raise UsageError(
                ErrorKind.VALIDATION,
                f"{needs} setrlimit refused to raise the soft RLIMIT_NOFILE to "
                f"{need}: lower {lower}",
            ) from None


def check_on_target(name: str, path: str, target: str) -> None:
    """Raise `ContextConflict` (kind `context_conflict`, exit 2) naming both mounts
    when `path`, the value of the param `name`, is on another mount than `target`,
    whose filesystem the record names as the one under test. A path that does not
    exist yet is judged by its nearest existing parent, after symlinks resolve, which
    is where creating it would put it. A scenario calls it before it creates or reads
    anything at `path`, so a symlink or a mount below the target cannot move the
    run's work to another filesystem."""
    real = os.path.realpath(path)
    while not os.path.exists(real):
        real = os.path.dirname(real)
    mountinfo = host_listing(MOUNTINFO)
    at, tg = mount_entry(mountinfo, real), mount_entry(mountinfo, target)
    if at.mount_point != tg.mount_point:
        raise ContextConflict(
            f"{name} {path} is on mount {at.mount_point} ({at.fs_type}), "
            f"not on the --target mount {tg.mount_point} ({tg.fs_type})"
        )
