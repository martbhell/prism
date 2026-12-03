# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Promises decided once. `runner.common_promises` gives the POSIX properties that
every rank's mount promises, one case below per row of the promise table and per
mount option that takes a promise away. The runner hands each rank's scenario
that set as `RunContext.promises` and the distinct mounts as `RunContext.mounts`,
before setup, from the mount entry of each rank's target that it reads before the
run id. A check that names no
promise of its own is promised as `RunContext.promises` says, and one that a
scenario judged unpromised itself stays so."""

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest
from support.custody import plan_verdict, record_semantics
from support.fakes import as_is
from support.mounts import rank_mounts, thread_rank
from support.ranks import rank0_frames, run_thread_ranks

import prism_bench.runner
from prism_bench.dist.context import RankContext
from prism_bench.measure import Recorder, SpanKind
from prism_bench.plan.model import JobSpec
from prism_bench.record import Property, SemanticsCheck, WorkloadInfo
from prism_bench.runner import run_job
from prism_bench.scenarios import REGISTRY
from prism_bench.scenarios.base import Mount, ParamsBase, PhaseSpec, RunContext
from prism_bench.storage.cache import CachePolicy

LOCAL: frozenset[Property] = frozenset(
    {
        "append_atomic",
        "atomic_replace",
        "close_to_open",
        "excl_create",
        "fcntl_exclusion",
        "flock_exclusion",
        "link_exclusive",
        "no_estale",
        "rename_exclusive",
        "write_visible",
    }
)
NFS: frozenset[Property] = frozenset(
    {"atomic_replace", "close_to_open", "fcntl_exclusion", "flock_exclusion"}
)
LUSTRE_FLOCK = NFS
LUSTRE: frozenset[Property] = frozenset({"atomic_replace", "close_to_open"})


@pytest.mark.parametrize(
    ("mounts", "expected"),
    [
        pytest.param([("ext4", {})], LOCAL, id="local"),
        pytest.param([("nfs4", {})], NFS, id="nfs"),
        pytest.param([("lustre", {})], LUSTRE, id="lustre"),
        pytest.param([("fuse.sshfs", {})], frozenset(), id="other"),
        pytest.param([("nfs", {"nocto": ""})], NFS - {"close_to_open"}, id="nocto"),
        pytest.param(
            [("nfs4", {"nolock": ""})],
            frozenset({"atomic_replace", "close_to_open"}),
            id="nolock",
        ),
        pytest.param(
            [("nfs4", {"local_lock": "all"})],
            frozenset({"atomic_replace", "close_to_open"}),
            id="local_lock-all",
        ),
        pytest.param(
            [("nfs4", {"local_lock": "flock"})],
            NFS - {"flock_exclusion"},
            id="local_lock-flock",
        ),
        pytest.param(
            [("nfs4", {"local_lock": "posix"})],
            NFS - {"fcntl_exclusion"},
            id="local_lock-posix",
        ),
        pytest.param([("nfs4", {"local_lock": "none"})], NFS, id="local_lock-none"),
        pytest.param([("lustre", {"flock": ""})], LUSTRE_FLOCK, id="lustre-flock"),
        pytest.param([("lustre", {"localflock": ""})], LUSTRE, id="lustre-localflock"),
        pytest.param([("lustre", {"noflock": ""})], LUSTRE, id="lustre-noflock"),
        pytest.param(
            [("lustre", {"flock": "", "nocto": ""})], LUSTRE_FLOCK, id="lustre-nocto"
        ),
    ],
)
def test_one_mount_promises_its_row_less_what_its_options_take(
    mounts: list[Mount], expected: frozenset[Property]
) -> None:
    assert prism_bench.runner.common_promises(mounts) == expected


@pytest.mark.parametrize(
    ("mounts", "expected"),
    [
        pytest.param([("ext4", {}), ("xfs", {})], LOCAL, id="both-local"),
        pytest.param([("ext4", {}), ("nfs4", {})], NFS, id="local-and-nfs"),
        # mount.lustre(8) keeps flock coherent only among clients that all mount
        # with it, so one client without it takes both lock promises from the run.
        pytest.param(
            [("lustre", {"flock": ""}), ("lustre", {"localflock": ""})],
            LUSTRE,
            id="one-localflock",
        ),
        pytest.param(
            [("nfs4", {"nocto": ""}), ("nfs4", {"local_lock": "flock"})],
            frozenset({"atomic_replace", "fcntl_exclusion"}),
            id="nocto-and-local_lock",
        ),
        pytest.param([("nfs4", {}), ("fuse.sshfs", {})], frozenset(), id="other"),
    ],
)
def test_a_run_promises_what_every_ranks_mount_promises(
    mounts: list[Mount], expected: frozenset[Property]
) -> None:
    assert prism_bench.runner.common_promises(mounts) == expected


@pytest.mark.parametrize(
    ("mounts", "expected"),
    [
        pytest.param([("ext4", {})], LOCAL, id="local"),
        pytest.param([("nfs4", {})], NFS - {"atomic_replace"}, id="nfs"),
        pytest.param([("lustre", {})], LUSTRE, id="lustre"),
        pytest.param(
            [("ext4", {}), ("nfs4", {})], NFS - {"atomic_replace"}, id="local-and-nfs"
        ),
    ],
)
def test_a_file_held_open_through_a_rename_takes_the_nfs_atomic_replace(
    mounts: list[Mount], expected: frozenset[Property]
) -> None:
    """For a file that a client holds open while a rename replaces it, an NFS
    mount promises no `atomic_replace`, so one NFS mount takes it from the run,
    and every other mount promises its row as before."""
    assert prism_bench.runner.common_promises(mounts, held_open=True) == expected


DECLARED: frozenset[Property] = frozenset(
    {"atomic_replace", "close_to_open", "fcntl_exclusion", "flock_exclusion"}
)


@pytest.mark.parametrize(
    ("mounts", "expected"),
    [
        pytest.param([("virtiofs", {})], DECLARED, id="other"),
        pytest.param([("virtiofs", {}), ("fuse.sshfs", {})], DECLARED, id="both-other"),
        # A declaration adds nothing to a class whose promises have sources.
        pytest.param([("nfs4", {"nocto": ""})], NFS - {"close_to_open"}, id="nfs"),
        pytest.param([("virtiofs", {}), ("lustre", {})], LUSTRE, id="other-and-lustre"),
        pytest.param([("ext4", {})], LOCAL, id="local"),
    ],
)
def test_a_declared_promise_holds_only_on_a_mount_of_class_other(
    mounts: list[Mount], expected: frozenset[Property]
) -> None:
    """A mount of class `other` promises what the site declares and nothing else,
    and a mount of another class promises its row whatever the site declares."""
    got = prism_bench.runner.common_promises(mounts, declared=DECLARED)
    assert got == expected
    held = prism_bench.runner.common_promises([("virtiofs", {})], True, DECLARED)
    assert held == DECLARED


class Toy:
    """One measured phase `read` of one empty op on every rank, and a setup, a
    verify, and a teardown that do nothing, which each test's subclass changes."""

    name: ClassVar[str] = "test.promises_toy"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one read", synchronized=False, param_scale={}
    )
    Params: ClassVar[type[ParamsBase]] = ParamsBase
    requires: ClassVar[frozenset[Any]] = frozenset()

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [PhaseSpec("read", SpanKind.MEASURED, CachePolicy.AS_IS, 1)]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        pass

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        pass

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        pass


class Sees(Toy):
    """A setup that keeps what this rank's context says of the mounts."""

    name: ClassVar[str] = "test.promises_sees"
    seen: ClassVar[dict[int, tuple[list[str], tuple[Mount, ...]]]] = {}

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        self.seen[thread_rank()] = (sorted(ctx.promises), ctx.mounts)


def run(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    cls: type[Toy] | str,
    world: int,
    job: JobSpec | None = None,
    per_node: int | None = None,
    *,
    params: dict[str, Any] | None = None,
) -> tuple[dict[int, int], dict[str, Any]]:
    """Run a toy class or registered scenario on `world` thread ranks under
    `root`, `per_node` ranks per node, all on one node by default, with `job` or
    `params`. Return the exit code of each rank and the record."""
    if isinstance(cls, str):
        scenario = cls
    else:
        scenario = cls.name
        monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")
        monkeypatch.setattr(Sees, "seen", {})
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "5")
    root.mkdir(parents=True, exist_ok=True)
    out = root / "out"
    local = world if per_node is None else per_node

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": str(world),
            "PRISM_LOCAL_RANK": str(rank % local),
            "PRISM_LOCAL_WORLD_SIZE": str(local),
            "PRISM_RDZV": rdzv,
        }
        target = job.target if job is not None else str(root)
        return run_job(
            scenario,
            target,
            {} if params is None else params,
            out,
            environ=environ,
            job=job,
            prepare_cache=as_is,
        )

    codes = run_thread_ranks(world, rank_main)
    [path] = out.glob("*.json")
    return codes, json.loads(path.read_text())


def test_every_rank_sees_the_promises_of_every_ranks_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1's client mounts Lustre without `flock`, so neither rank's run promises
    a lock exclusion, and both see both mounts in rank order."""
    rank_mounts(monkeypatch, ("lustre", {"flock": ""}), ("lustre", {"localflock": ""}))
    codes, record = run(tmp_path, monkeypatch, Sees, 2)
    mounts = (("lustre", {"flock": ""}), ("lustre", {"localflock": ""}))
    seen = (["atomic_replace", "close_to_open"], mounts)
    assert (codes, record["status"], Sees.seen) == (
        {0: 0, 1: 0},
        "ok",
        {0: seen, 1: seen},
    )


def test_every_rank_sees_distinct_mounts_in_first_rank_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = ("lustre", {"localflock": "", "rw": ""})
    b = ("lustre", {"flock": ""})
    rank_mounts(monkeypatch, a, ("lustre", {"rw": "", "localflock": ""}), b, b)
    codes, record = run(tmp_path, monkeypatch, Sees, 4)
    seen = (["atomic_replace", "close_to_open"], (a, b))
    assert (codes, record["status"], Sees.seen) == (
        {0: 0, 1: 0, 2: 0, 3: 0},
        "ok",
        {0: seen, 1: seen, 2: seen, 3: seen},
    )


@pytest.mark.parametrize("world", [2, 4])
def test_told_sends_one_copy_of_a_shared_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, world: int
) -> None:
    frames = rank0_frames(monkeypatch)
    run_id = "test.promises_sees-20260102T030405Z-12345678"
    monkeypatch.setattr(prism_bench.runner, "new_run_id", lambda name: run_id)
    a = ("lustre", {"localflock": "", "rw": ""})
    rank_mounts(monkeypatch, *([a] * world))
    codes, record = run(tmp_path, monkeypatch, Sees, world)
    assert set(codes.values()) == {0}
    assert record["status"] == "ok"
    [told] = [frame for frame in frames[1] if b'"obj":["' + run_id.encode() in frame]
    assert len(told) == 125


@pytest.mark.parametrize(("world", "xfs_rank"), [(4, 2), (8, 5)], ids=["4", "8"])
def test_a_shared_mount_refusal_names_the_lowest_ranks_local_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, world: int, xfs_rank: int
) -> None:
    mounts: list[Mount] = [("nfs4", {})] * world
    mounts[xfs_rank] = ("xfs", {})
    mounts[-1] = ("ext4", {})
    rank_mounts(monkeypatch, *mounts)
    codes, record = run(tmp_path, monkeypatch, "coord.lock", world, per_node=2)
    assert (codes, record["status"], record["error"]) == (
        {rank: 2 for rank in range(world)},
        "failed",
        {
            "kind": "context_conflict",
            "message": "coord.lock needs a target every node shares, xfs is node-local",
            "rank": 0,
            "capability": None,
        },
    )


def test_a_shared_mount_refusal_keeps_the_first_rank_of_a_repeated_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refusal names ext4 because distinct mounts follow their first rank.
    Rank 0 has ext4, rank 1 has xfs, and rank 2 repeats ext4."""
    rank_mounts(monkeypatch, ("ext4", {}), ("xfs", {}), ("ext4", {}), ("nfs4", {}))
    codes, record = run(tmp_path, monkeypatch, "coord.lock", 4, per_node=2)
    assert (codes, record["status"], record["error"]) == (
        {0: 2, 1: 2, 2: 2, 3: 2},
        "failed",
        {
            "kind": "context_conflict",
            "message": "coord.lock needs a target every node shares, ext4 is node-local",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    "actimeos",
    [("3", "3", "20", "7"), ("3", "3", "7", "3", "7", "20", "3", "7")],
    ids=["4", "8"],
)
def test_a_wait_timeout_refusal_names_the_longest_attribute_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, actimeos: tuple[str, ...]
) -> None:
    world = len(actimeos)
    rank_mounts(monkeypatch, *(("nfs4", {"actimeo": value}) for value in actimeos))
    codes, record = run(
        tmp_path,
        monkeypatch,
        "coord.lock",
        world,
        per_node=2,
        params={"lock_kind": "excl_file", "timeout_s": 10},
    )
    assert (codes, record["status"], record["error"]) == (
        {rank: 2 for rank in range(world)},
        "failed",
        {
            "kind": "context_conflict",
            "message": (
                "coord.lock needs timeout_s above the 20 s that an nfs mount of the "
                "job keeps attributes in its cache (acregmax, acdirmax), got 10"
            ),
            "rank": 0,
            "capability": None,
        },
    )


def listed(monkeypatch: pytest.MonkeyPatch, cls: type[Toy], root: Path) -> JobSpec:
    """Return a job of `cls` on 4 ranks over the target list `a`, `b` under `root`,
    which runs `cls` as a scenario of `PER_RANK_SCENARIOS`, so each target's group
    of ranks sees itself as the job: node 0's ranks 0 and 1 run on `a`, and node
    1's ranks 2 and 3 on `b`."""
    targets = [root / "a", root / "b"]
    for target in targets:
        target.mkdir()
    monkeypatch.setattr(prism_bench.runner, "PER_RANK_SCENARIOS", {cls.name})
    return JobSpec(
        job_id="0123456789ab",
        scenario=cls.name,
        params={},
        target=[str(t) for t in targets],
        ranks=4,
        repeat_index=0,
    )


def test_every_target_group_sees_every_job_ranks_mounts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under a target list the record keeps one check per property for the whole
    job, so every group's ranks see the promises of every job rank's mount and each
    distinct mount of the job's ranks, in the order of the lowest job rank that holds
    it: ranks 0 and 1 on target `a` over NFS, rank 1 without close-to-open, and ranks 2
    and 3 on target `b` over Lustre, rank 3 without coherent locks."""
    mounts: tuple[Mount, ...] = (
        ("nfs4", {}),
        ("nfs4", {"nocto": ""}),
        ("lustre", {"flock": ""}),
        ("lustre", {"localflock": ""}),
    )
    rank_mounts(monkeypatch, *mounts)
    job = listed(monkeypatch, Sees, tmp_path)
    codes, record = run(tmp_path, monkeypatch, Sees, 4, job, per_node=2)
    seen = (["atomic_replace"], mounts)
    assert (codes, record["status"], Sees.seen) == (
        {0: 0, 1: 0, 2: 0, 3: 0},
        "ok",
        {0: seen, 1: seen, 2: seen, 3: seen},
    )


class BreaksOnB(Sees):
    """Job rank 2, the first rank of target `b`'s group under `listed`, judges one
    read in verify under `atomic_replace` with a check, which names no promise of
    its own, and finds it wrong."""

    name: ClassVar[str] = "test.promises_breaks_on_b"

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if thread_rank() == 2:
            check = ctx.check("verify", "atomic_replace")
            check.read(b"x", lambda got: "read bad bytes")


@pytest.mark.parametrize(
    ("on_a", "on_b"),
    [
        pytest.param(("ext4", {}), ("fuse.sshfs", {}), id="a-promises"),
        pytest.param(("fuse.sshfs", {}), ("ext4", {}), id="b-promises"),
    ],
)
def test_a_target_lists_check_is_promised_as_every_job_ranks_mount_promises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_a: Mount, on_b: Mount
) -> None:
    """One target is ext4, which promises `atomic_replace`, and the other sshfs,
    which promises nothing, so no rank of either group sees the property
    promised, and job rank 2's violation on target `b` is a measurement that
    fails nothing, whichever target the ext4 is."""
    rank_mounts(monkeypatch, on_a, on_a, on_b, on_b)
    job = listed(monkeypatch, BreaksOnB, tmp_path)
    codes, record = run(tmp_path, monkeypatch, BreaksOnB, 4, job, per_node=2)
    promised = {rank: promises for rank, (promises, _) in Sees.seen.items()}
    assert (codes, record["error"], _checks(record), promised) == (
        {0: 0, 1: 0, 2: 0, 3: 0},
        None,
        [("atomic_replace", False, 1, 1)],
        {0: [], 1: [], 2: [], 3: []},
    )


class Breaks(Toy):
    """Rank 1's verify judges one read under `atomic_replace` with a check, which
    names no promise of its own: wrong, or right when `healthy`."""

    name: ClassVar[str] = "test.promises_breaks"
    healthy: ClassVar[bool] = False

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 1:
            check = ctx.check("verify", "atomic_replace")
            check.read(b"x", lambda got: None if self.healthy else "read bad bytes")


def _checks(record: dict[str, Any]) -> list[tuple[str, bool, int, int]]:
    return [
        (c["property"], c["promised"], c["checked"], c["violations"])
        for c in record["semantics"]
    ]


def test_a_check_is_promised_as_every_ranks_mount_promises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both ranks mount ext4, which promises `atomic_replace`, so rank 1's violation
    fails the run under rank 1, and a healthy retry leaves the plan failed."""
    rank_mounts(monkeypatch, ("ext4", {}), ("ext4", {}))
    codes, record = run(tmp_path / "broke", monkeypatch, Breaks, 2)
    monkeypatch.setattr(Breaks, "healthy", True)
    _, retry = run(tmp_path / "retry", monkeypatch, Breaks, 2)
    verdict = plan_verdict(tmp_path, [record, retry], Breaks.name, 2)
    assert (codes, record["error"], _checks(record), _checks(retry), verdict) == (
        {0: 4, 1: 4},
        {
            "kind": "verify_mismatch",
            "message": "atomic_replace violated 1 of 1, first read bad bytes",
            "rank": 1,
            "capability": None,
        },
        [("atomic_replace", True, 1, 1)],
        [("atomic_replace", True, 1, 0)],
        "fail",
    )


def test_a_check_no_mount_promises_fails_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0 mounts sshfs, which promises nothing, so rank 1's violation is a
    measurement, the run passes, and so does the plan."""
    rank_mounts(monkeypatch, ("fuse.sshfs", {}), ("ext4", {}))
    codes, record = run(tmp_path, monkeypatch, Breaks, 2)
    verdict = plan_verdict(tmp_path, [record], Breaks.name, 2)
    assert (codes, record["status"], record["error"], _checks(record), verdict) == (
        {0: 0, 1: 0},
        "ok",
        None,
        [("atomic_replace", False, 1, 1)],
        "pass",
    )


class TakesReplace(Breaks):
    """`Breaks` whose workload takes `atomic_replace` from what the mounts promise,
    as its `unpromised` says, keeping what the runner called it with."""

    name: ClassVar[str] = "test.promises_takes_replace"
    called: ClassVar[dict[int, tuple[int, list[str], list[str]]]] = {}

    @staticmethod
    def unpromised(
        params: ParamsBase,
        rank: RankContext,
        mounts: tuple[Mount, ...],
        promises: frozenset[Property],
    ) -> frozenset[Property]:
        fs_types = [fs for fs, _ in mounts]
        TakesReplace.called[thread_rank()] = (rank.rank, fs_types, sorted(promises))
        return frozenset({"atomic_replace"})


def test_a_workload_takes_a_promise_before_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both ranks mount ext4, which promises `atomic_replace`, but the scenario's
    `unpromised` takes it for its workload, once on each rank before setup, so
    rank 1's violation fails nothing and its check records it unpromised."""
    rank_mounts(monkeypatch, ("ext4", {}), ("ext4", {}))
    monkeypatch.setattr(TakesReplace, "called", {})
    codes, record = run(tmp_path, monkeypatch, TakesReplace, 2)
    seen = (["ext4"], sorted(LOCAL))
    assert (codes, record["error"], _checks(record), TakesReplace.called) == (
        {0: 0, 1: 0},
        None,
        [("atomic_replace", False, 1, 1)],
        {0: (0, *seen), 1: (1, *seen)},
    )


class HeldOpen(Toy):
    """Rank 1's verify judges one read wrong under `atomic_replace` with a check
    made with `held_open`, as a reader of a file that its client holds open
    through a rename does, or without it when `plain`."""

    name: ClassVar[str] = "test.promises_held_open"
    plain: ClassVar[bool] = False

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 1:
            check = ctx.check("verify", "atomic_replace", held_open=not self.plain)
            check.read(b"x", lambda got: "read bad bytes")


@pytest.mark.parametrize(
    ("mount", "plain", "checks", "error"),
    [
        pytest.param(
            ("nfs4", {}),
            False,
            [("atomic_replace", False, 1, 1)],
            None,
            id="nfs-held-open",
        ),
        pytest.param(
            ("nfs4", {}),
            True,
            [("atomic_replace", True, 1, 1)],
            "verify_mismatch",
            id="nfs-plain",
        ),
        pytest.param(
            ("ext4", {}),
            False,
            [("atomic_replace", True, 1, 1)],
            "verify_mismatch",
            id="local-held-open",
        ),
    ],
)
def test_a_check_of_a_held_open_file_promises_what_the_table_keeps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mount: Mount,
    plain: bool,
    checks: list[tuple[str, bool, int, int]],
    error: str | None,
) -> None:
    """Rank 0 mounts ext4 and rank 1 `mount`. A check made with `held_open` on a
    run with an NFS mount records its violation unpromised, so the run passes,
    while the same check without it, or with it over local mounts alone, keeps
    `atomic_replace` promised and fails the run."""
    rank_mounts(monkeypatch, ("ext4", {}), mount)
    monkeypatch.setattr(HeldOpen, "plain", plain)
    codes, record = run(tmp_path, monkeypatch, HeldOpen, 2)
    kind = None if record["error"] is None else record["error"]["kind"]
    assert (codes, kind, _checks(record)) == (
        {0: 4 if error else 0, 1: 4 if error else 0},
        error,
        checks,
    )


class JudgedUnpromised(Toy):
    """Rank 0's verify keeps two violations of `atomic_replace` that the scenario
    judged unpromised itself, by `witness` or by `record_semantics` as `how`
    says."""

    name: ClassVar[str] = "test.promises_unpromised"
    how: ClassVar[str] = "witness"

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank != 0:
            return
        if self.how == "witness":
            ctx.witness("read bad bytes", "atomic_replace", promised=False, count=2)
            return
        check = SemanticsCheck(
            property="atomic_replace",
            promised=False,
            checked=4,
            violations=2,
            example="read bad bytes",
        )
        record_semantics(ctx, check)


@pytest.mark.parametrize(("how", "checked"), [("witness", 2), ("record_semantics", 4)])
def test_a_scenarios_own_unpromised_judgment_stands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str, checked: int
) -> None:
    """Both ranks mount ext4, which promises `atomic_replace`, but the scenario
    judged it unpromised itself, so its violations fail nothing."""
    rank_mounts(monkeypatch, ("ext4", {}), ("ext4", {}))
    monkeypatch.setattr(JudgedUnpromised, "how", how)
    codes, record = run(tmp_path, monkeypatch, JudgedUnpromised, 2)
    assert (codes, record["error"], _checks(record)) == (
        {0: 0, 1: 0},
        None,
        [("atomic_replace", False, checked, 2)],
    )


def test_a_declared_promise_fails_the_run_that_breaks_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both ranks mount virtiofs, which promises nothing by its class. The job
    carries the site's declared `atomic_replace`, so rank 1's violation fails the
    run, the record names the declaration, and the same run without it passes."""
    rank_mounts(monkeypatch, ("virtiofs", {}), ("virtiofs", {}))

    def job(root: Path, promises: list[Property] | None) -> JobSpec:
        root.mkdir()
        return JobSpec(
            job_id="0123456789ab",
            scenario=Breaks.name,
            params={},
            target=str(root),
            ranks=2,
            repeat_index=0,
            promises=promises,
        )

    declared = job(tmp_path / "declared", ["atomic_replace"])
    codes, record = run(tmp_path / "declared", monkeypatch, Breaks, 2, declared)
    plain = job(tmp_path / "plain", None)
    plain_codes, plain_record = run(tmp_path / "plain", monkeypatch, Breaks, 2, plain)
    assert (codes, record["error"]["kind"], _checks(record)) == (
        {0: 4, 1: 4},
        "verify_mismatch",
        [("atomic_replace", True, 1, 1)],
    )
    assert record["declared_promises"] == ["atomic_replace"]
    assert (plain_codes, plain_record["status"], _checks(plain_record)) == (
        {0: 0, 1: 0},
        "ok",
        [("atomic_replace", False, 1, 1)],
    )
    assert plain_record["declared_promises"] is None
