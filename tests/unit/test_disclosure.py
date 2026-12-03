# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The disclosure of `prism report`: the shared mount options, the overlap check,
the text block before the verdict, and the document that `--out` writes."""

import json
from datetime import timedelta
from pathlib import Path

import pytest
from support.records import T0, make_phase, make_record, ran_job

from prism_bench.cli import main
from prism_bench.disclosure import (
    Disclosure,
    Overlap,
    build_disclosure,
    overlaps,
    text_rows,
)
from prism_bench.plan.evaluate import PlanVerdict
from prism_bench.plan.expand import expand
from prism_bench.plan.model import QualificationPlan
from prism_bench.record import NodeFacts, NodeMount, RunRecord, TargetInfo
from prism_bench.report import render_text

TESTS = Path(__file__).resolve().parents[1]
GATE = TESTS / "fixtures" / "gate-records"
RATE = str(TESTS / "fixtures" / "records" / "rate-10gbps.json")
PLAN = {
    "schema": "prism.plan/v1",
    "name": "tiny-ref",
    "intent": "Stat and create files at one rank.",
    "targets": {"scratch": "/mnt/scratch"},
    "jobs": [
        {
            "name": "stat",
            "scenario": "metadata.stat",
            "target": "scratch",
            "ranks": 1,
            "params": {"files_per_rank": 1000},
        },
        {
            "name": "create",
            "scenario": "metadata.create",
            "target": "scratch",
            "ranks": 1,
            "params": {"files_per_rank": 1000, "duration_s": 10},
        },
    ],
}
TINY_REF = QualificationPlan.model_validate(PLAN)


def run(k: int, job_id: str | None, *, minutes: float = 10) -> RunRecord:
    """Return the `ok` record `r<k>` of `job_id` on build `aaaaaaaaaaaa`, 1 s
    long, started `minutes` times `k` minutes after `T0`."""
    r = make_record(
        make_phase([(0, 10**9, 0, 100)], name="create"),
        job_id=job_id,
        run_id=f"r{k}",
        started_at=T0 + timedelta(minutes=minutes * k),
    )
    tool = r.tool.model_copy(update={"source_digest": "aaaaaaaaaaaa"})
    return r.model_copy(update={"tool": tool})


def runs_of(plan: QualificationPlan) -> list[RunRecord]:
    """Return one `run` of each job of `plan`, with the job's work, so each counts
    for its job."""
    return [
        ran_job(run(k, None), j.spec)
        for k, j in enumerate(expand(plan, require_paths=False))
    ]


def mounted(
    r: RunRecord,
    options: list[dict[str, str] | None],
    mount_options: dict[str, str] | None = None,
) -> RunRecord:
    """Return `r` on NFS with one node per entry of `options`, its effective
    options, and on the target and every node `mount_options`, by default the
    mount options of a record numbered like `r`."""
    if mount_options is None:
        mount_options = {"vers": "4.1", "mountaddr": f"192.0.2.{r.run_id[1:]}"}
    target = TargetInfo.model_validate(
        r.target.model_dump()
        | {"fs_type": "nfs4", "mount_source": "server-0:/export"}
        | {"mount_options": mount_options}
    )
    facts = [
        NodeFacts(
            node=n,
            kernel="6.8.0-1",
            cpu_model="Xeon",
            cpus=112,
            mem_total_bytes=2**40,
            nic_speeds_mbps={},
            mounts=[
                NodeMount(
                    source="server-0:/export",
                    options=mount_options,
                    effective_options=o,
                )
            ],
        )
        for n, o in enumerate(options)
    ]
    return r.model_copy(update={"target": target, "node_facts": facts})


def test_effective_options_need_every_node() -> None:
    """A node that recorded no effective options, or a record with no node facts,
    leaves them unknown, and the names that the recorded ones differ in still
    count."""
    a = mounted(run(1, None), [{"acregmin": "3", "clientaddr": "192.0.2.1"}, None])
    b = mounted(run(2, None), [{"acregmin": "3", "clientaddr": "192.0.2.2"}])
    (system,) = build_disclosure([a, b]).systems
    assert system.model_dump() == {
        "source": "server-0:/export",
        "fs_type": "nfs4",
        "mount_class": "nfs",
        "mount_options": {"vers": "4.1"},
        "effective_options": None,
        "options_differ": ["clientaddr", "mountaddr"],
        "nodes": 1,
        "kernels": ["6.8.0-1"],
        "cpu_models": ["Xeon"],
        "cpus": [112],
        "mem_total_bytes": [2**40],
        "declared_promises": [],
    }
    blind = mounted(run(3, None), [None]).model_copy(update={"node_facts": None})
    alone = build_disclosure([b]).systems[0].effective_options
    beside = build_disclosure([b, blind]).systems[0].effective_options
    assert (alone, beside) == ({"acregmin": "3", "clientaddr": "192.0.2.2"}, None)


def test_node_mount_options_that_differ_are_named() -> None:
    """Each node's mount options join the target's, so an option that one node
    mounts with another value is named and left out of the shared options."""
    r = mounted(run(1, None), [None, None], {"vers": "4.1", "nconnect": "8"})
    first, second = r.node_facts or []
    other = NodeMount(
        source="server-0:/export", options={"vers": "4.1", "nconnect": "1"}
    )
    second = second.model_copy(update={"mounts": [other]})
    r = r.model_copy(update={"node_facts": [first, second]})
    (system,) = build_disclosure([r]).systems
    assert (system.mount_options, system.options_differ) == (
        {"vers": "4.1"},
        ["nconnect"],
    )


def test_option_only_a_later_node_holds_differs() -> None:
    r = mounted(run(1, None), [{"acregmin": "3"}, {"acregmin": "3", "nconnect": "8"}])
    (system,) = build_disclosure([r]).systems
    assert (system.effective_options, system.options_differ) == (
        {"acregmin": "3"},
        ["nconnect"],
    )


def test_text_rows_of_an_nfs_system() -> None:
    bare = mounted(
        run(1, None), [{"acregmin": "3"}, {"acregmin": "3", "nconnect": "8"}], {}
    )
    assert text_rows(build_disclosure([bare]))[4:] == [
        ("system", "server-0:/export nfs4 (nfs)"),
        ("", "mount options none"),
        ("", "effective options acregmin=3"),
        ("", "options that differ nconnect"),
        ("", "nodes 1; kernels 6.8.0-1; cpu models Xeon; cpus 112; memory 1,024 GiB"),
        ("schedule", "overlaps 0; records compared 1; systems 1"),
        ("idle", "client_idle true 0, false 0, unknown 1"),
    ]


def test_node_that_resolved_nothing() -> None:
    """A node that could read neither its mount nor its facts leaves the client
    facts to the node that could, and the effective options unknown."""
    r = mounted(run(1, None), [{"acregmin": "3"}, None])
    blind = (r.node_facts or [])[1].model_copy(
        update={"kernel": None, "cpu_model": None, "cpus": None, "mounts": [None]}
    )
    r = r.model_copy(update={"node_facts": [(r.node_facts or [])[0], blind]})
    (system,) = build_disclosure([r]).systems
    assert (system.effective_options, system.options_differ) == (None, [])
    assert (system.kernels, system.cpu_models, system.cpus) == (
        ["6.8.0-1"],
        ["Xeon"],
        [112],
    )


def test_two_targets_on_one_source_are_one_run() -> None:
    """A neighbor job on one mount lists the victim's target, then the
    neighbor's, and never overlaps with itself."""
    r = run(1, None)
    second = r.target.model_copy(update={"path": "/mnt/fixture/neighbor"})
    listed = r.model_copy(update={"targets": [r.target, second]})
    disclosure = build_disclosure([listed])
    assert (disclosure.schedule, len(disclosure.systems)) == ([], 1)


def test_each_target_joins_its_own_system() -> None:
    r = run(1, None)
    far = r.target.model_copy(
        update={"path": "/mnt/far", "fs_type": "nfs", "mount_source": "server-1:/far"}
    )
    mounts = [
        NodeMount(source="/dev/loop0", options={}),
        NodeMount(source="server-1:/far", options={}, effective_options={"ac": "60"}),
    ]
    facts = [f.model_copy(update={"mounts": mounts}) for f in r.node_facts or []]
    listed = r.model_copy(update={"targets": [r.target, far], "node_facts": facts})
    systems = build_disclosure([listed]).systems
    assert [(s.source, s.mount_class, s.effective_options) for s in systems] == [
        ("/dev/loop0", "local", None),
        ("server-1:/far", "nfs", {"ac": "60"}),
    ]


def test_overlap_found() -> None:
    a = run(0, None, minutes=0)
    b = run(1, None, minutes=4 / 60)
    a = a.model_copy(update={"finished_at": T0 + timedelta(seconds=5)})
    b = b.model_copy(update={"finished_at": T0 + timedelta(seconds=6)})
    assert overlaps("server-0:/export", [b, a]) == [
        Overlap(system="server-0:/export", first="r0", second="r1", overlap_s=1.0)
    ]
    elsewhere = b.model_copy(
        update={"target": b.target.model_copy(update={"mount_source": "other:/x"})}
    )
    assert build_disclosure([a, elsewhere]).schedule == []


def test_overlap_of_a_nested_run_is_its_length() -> None:
    a = run(0, None).model_copy(update={"finished_at": T0 + timedelta(seconds=10)})
    b = run(1, None, minutes=1 / 60)
    assert [o.overlap_s for o in overlaps("s", [a, b])] == [1.0]


def test_overlap_touching_windows() -> None:
    a = run(0, None)
    b = run(1, None, minutes=1 / 60)
    assert a.finished_at == b.started_at
    assert overlaps("s", [a, b]) == []


def test_render_text_lines_before_the_verdict() -> None:
    a, b = runs_of(TINY_REF)
    late = b.model_copy(
        update={
            "started_at": a.started_at + timedelta(seconds=0.5),
            "finished_at": a.started_at + timedelta(seconds=1.5),
        }
    )
    stray = mounted(run(2, None), [None])
    records = [a, late, stray]
    disclosure = build_disclosure(records)
    verdict = PlanVerdict(verdict="pass", results=[])
    text = render_text([a], verdict, disclosure=disclosure)
    assert text.splitlines()[-21:] == [
        "",
        "disclosure",
        "  versions  0.1.0",
        "  builds    aaaaaaaaaaaa",
        "  bundles   not recorded",
        "  site      launchers local; ranks per node 1; nodes 1",
        "  system    /dev/loop0 ext4 (local)",
        "            mount options rw",
        "            effective options not recorded",
        "            options that differ none",
        (
            "            nodes 1; kernels 6.8.0-1; cpu models Xeon; cpus 112; "
            "memory not recorded"
        ),
        "  system    server-0:/export nfs4 (nfs)",
        "            mount options mountaddr=192.0.2.2,vers=4.1",
        "            effective options not recorded",
        "            options that differ none",
        (
            "            nodes 1; kernels 6.8.0-1; cpu models Xeon; cpus 112; "
            "memory 1,024 GiB"
        ),
        "  schedule  overlaps 1; records compared 3; systems 2",
        "            r0 and r1 ran together 0.5 s on /dev/loop0",
        "  idle      client_idle true 0, false 0, unknown 3",
        "",
        "verdict: pass, no criteria of its own, built-in checks passed",
    ]


def test_out_writes_disclosure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report the local gate records and three built records, two with an idle
    client and one with a busy client, so the true and false counts differ."""
    records = tmp_path / "records"
    records.mkdir()
    paths = []
    for record in (
        run(1, None).model_copy(update={"client_idle": True}),
        run(2, None).model_copy(update={"client_idle": True}),
        run(3, None).model_copy(update={"client_idle": False}),
    ):
        path = records / f"{record.run_id}.json"
        path.write_text(record.model_dump_json())
        paths.append(str(path))
    assert (
        main(["report", str(GATE / "local"), *paths, "--out", str(tmp_path), "--json"])
        == 0
    )
    doc = json.loads(capsys.readouterr().out)
    text = (tmp_path / "disclosure.json").read_text()
    assert json.loads(text) == doc["disclosure"]
    assert Disclosure.model_validate_json(text).idle == {
        "true": 2,
        "false": 1,
        "unknown": 11,
    }
    page = (tmp_path / "evidence.html").read_text()
    assert '<a href="#disclosure">Disclosure</a>' in page
    assert "<td>idle</td><td>client_idle true 2, false 1, unknown 11</td>" in page


def test_a_system_names_the_promises_its_records_took_as_declared() -> None:
    """The system lists each property that any of its records took as declared, in
    the order of `Property`, and the text names them under the system."""
    a = mounted(run(1, None), [None]).model_copy(
        update={"declared_promises": ["flock_exclusion", "close_to_open"]}
    )
    b = mounted(run(2, None), [None])
    disclosure = build_disclosure([a, b])
    (system,) = disclosure.systems
    assert system.declared_promises == ["close_to_open", "flock_exclusion"]
    assert ("", "declared promises close_to_open, flock_exclusion") in text_rows(
        disclosure
    )
    (plain,) = build_disclosure([b]).systems
    assert plain.declared_promises == []
