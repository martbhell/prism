# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`prism report`: the golden text, the target lines, the timing caveats, the
direction rows, the rate labels, the digits of a slow op rate, the semantics table,
the share tables of target lists, nodes, and node sweeps, the neighbor lines, the
criteria table, the loop answer, the hazard lines and table, the client lines and
causes table, the JSON document and its slow ops, the missing jobs of a plan, and
the error exits."""

import csv
import gc
import hashlib
import json
import re
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import jsonschema  # type: ignore[import-untyped]  # ships no type stubs
import pytest
from gen_docs import page_sections
from support import hazards
from support.records import (
    T0,
    fio_top_bin_doc,
    make_phase,
    make_record,
    make_run_id,
    ran_job,
    with_capabilities,
)
from test_agent_cost import Runs
from test_agent_cost import summary as agent_summary
from test_plan_evaluate import HOST_B, LOOP, append_hazards
from test_plan_evaluate import record as plan_record

import prism_bench.cli
import prism_bench.export
import prism_bench.report
import prism_bench.summary
from prism_bench.cli import benchmark_page, main
from prism_bench.dashboard.common import op_unit, this_build
from prism_bench.dashboard.explorer import ExplorerRun, build_explorer
from prism_bench.errors import ErrorKind
from prism_bench.measure import SpanKind
from prism_bench.plan.evaluate import (
    CriterionResult,
    PlanVerdict,
    evaluate,
    planned_records,
)
from prism_bench.plan.expand import expand, load_plan
from prism_bench.record import (
    Capability,
    CapabilityFact,
    CgroupMemory,
    ClientCounters,
    ErrorInfo,
    FailedPhase,
    Leftovers,
    ModuleIdentity,
    MountState,
    NeighborEffect,
    NfsCalls,
    NodeCounters,
    NodeMount,
    Pass,
    PerRankRecord,
    PhaseHazards,
    RunRecord,
    SemanticsCheck,
    SlowOpRecord,
    Statfs,
    TransportDelta,
    write_record,
    write_side_file,
)
from prism_bench.report import (
    ReportDocument,
    render_answers,
    render_json,
    render_text,
)
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.summary import (
    Summary,
    build_summary,
    criterion_value,
    loop_sheet,
    missing_jobs,
    rate_label,
)

TESTS = Path(__file__).resolve().parents[1]
SMOKE = TESTS.parent / "examples" / "plans" / "local-smoke.yaml"
RECORDS = TESTS / "fixtures" / "records"
GATE_RECORDS = TESTS / "fixtures" / "gate-records"


def load(name: str) -> RunRecord:
    return RunRecord.model_validate_json((RECORDS / f"{name}.json").read_text())


# A synthetic swarm.board race check that counts its readers' calls: their stats
# by path found the board missing 4,750 times in 47,500,000, exactly 100 per 1M,
# and their opens and reads never did.
_COUNTED_RACE = {
    "property": "atomic_replace",
    "promised": True,
    "checked": 7_004_750,
    "violations": 4_750,
    "calls": {"stat": 47_500_000, "open": 7_000_000, "read": 7_000_000},
    "misses": {"stat ENOENT": 4_750, "open ENOENT": 0, "read ENOENT": 0},
}


def test_text_golden() -> None:
    golden = (TESTS / "golden" / "report" / "pass.txt").read_text()
    assert render_text([load("rate-10gbps")]) == golden
    fio = load("fio-mixed").model_copy(update={"params": {"job": "full"}})
    assert render_text([fio]) == (
        "target /mnt/fixture ext4 /dev/loop0 relatime,rw\n"
        "\n"
        "job_id        scenario  phase              ranks  GB/s       GiB/s       "
        "ops/s          p99      timing  status\n"
        "b2c3d4e5f6a1  fio.job   read-and-write-80  1      8.19 GB/s  7.63 GiB/s  "
        "125000.0 IOPS  3.07 ms  good    ok\n"
        "                          read                    6.55 GB/s  6.10 GiB/s  "
        "100000.0 IOPS  1.54 ms\n"
        "                          write                   1.64 GB/s  1.53 GiB/s  "
        "25000.0 IOPS   4.10 ms\n"
    )


def test_report_fio_top_bin_phase_and_direction(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "fio.json"
    doc = fio_top_bin_doc()
    doc["params"]["job"] = "full"
    path.write_text(json.dumps(doc))
    assert main(["report", str(path)]) == 0
    rows = capsys.readouterr().out.splitlines()
    assert [
        " ".join(line.split("IOPS")[1].split()) for line in rows if " IOPS " in line
    ] == ["at least 17.0 s good ok", "at least 17.0 s", "4.10 ms"]
    assert main(["report", str(path), "--json"]) == 0
    [phase] = json.loads(capsys.readouterr().out)["records"][0]["phases"]
    assert (phase["p99_ns"], phase["open_from_ns"]) == (17_045_651_456, 17_045_651_456)
    assert {
        name: (direction["p99_ns"], direction["open_from_ns"])
        for name, direction in phase["directions"].items()
    } == {"read": (17_045_651_456, 17_045_651_456), "write": (4_096_000, None)}


def test_target_lines() -> None:
    records = [load("rate-10gbps"), load("semantics-nfs"), load("fio-mixed")]
    assert render_text(records).splitlines()[:3] == [
        "target /mnt/fixture ext4 /dev/loop0 relatime,rw",
        "target /mnt/nfs/prism nfs4 filer:/export hard,rw,vers=4.2",
        "",
    ]


def collapsed(*records: RunRecord) -> list[str]:
    """Return the text report of `records` with each run of spaces as one space."""
    return [" ".join(line.split()) for line in render_text(records).splitlines()]


ROW = "data.write write-10000000 4 10.00 GB/s 9.31 GiB/s 1000.0 IOPS"


@pytest.mark.parametrize(
    ("job_id", "p99_ns", "row"),
    [
        pytest.param(None, None, f"- {ROW} - good ok", id="no-job-no-p99"),
        pytest.param(
            "a1b2c3d4e5f6", 800, f"a1b2c3d4e5f6 {ROW} 800 ns good ok", id="ns"
        ),
        pytest.param(
            "a1b2c3d4e5f6", 1_500_000_000, f"a1b2c3d4e5f6 {ROW} 1.50 s good ok", id="s"
        ),
        pytest.param(
            "a1b2c3d4e5f6", 3_695, f"a1b2c3d4e5f6 {ROW} 3.70 µs good ok", id="us"
        ),
    ],
)
def test_phase_row(job_id: str | None, p99_ns: int | None, row: str) -> None:
    record = load("rate-10gbps")
    phase = record.phases[0]
    latency = phase.latency.model_copy(update={"p99_ns": p99_ns})
    phase = phase.model_copy(update={"latency": latency, "world_size": 4})
    record = record.model_copy(update={"job_id": job_id, "phases": [phase]})
    assert collapsed(record)[-1] == row
    assert render_json([record])["records"][0]["phases"][0]["ranks"] == 4


@pytest.mark.parametrize(
    ("ops_per_s", "cell"),
    [
        (0.0271, "0.027 ops/s"),
        (0.996, "1.0 ops/s"),
        (993.6, "993.6 ops/s"),
        (0.0, "0.0 ops/s"),
    ],
)
def test_slow_op_rate_keeps_two_digits(ops_per_s: float, cell: str) -> None:
    """A phase of one op every 37 s must not read `0.0 ops/s` like a phase that did
    nothing, in its row or its node sweep row."""
    record = load("rate-10gbps")
    node = PerRankRecord(
        rank=0, duration_ns=10**13, bytes=0, ops=round(ops_per_s * 10**4), node=0
    )
    phase = record.phases[0].model_copy(
        update={
            "name": "install",
            "bytes": 0,
            "throughput_bps": 0.0,
            "ops_per_s": ops_per_s,
            "sweep_nodes": [0],
            "per_rank": [node],
        }
    )
    record = record.model_copy(update={"scenario": "workflow.conda", "phases": [phase]})
    lines = collapsed(record)
    assert lines[3] == (
        f"a1b2c3d4e5f6 workflow.conda install nodes 0 1 - - {cell} 12.5 ms good ok"
    )
    assert lines[-1] == f"a1b2c3d4e5f6 install 0 {cell} ok"


def test_phase_without_bytes_prints_a_dash() -> None:
    """A phase that counted no bytes, as the semantics-nfs fixture's `append` phase
    does with `bytes` 0, prints `-` in both rate cells, as the run page leaves out
    a zero throughput, instead of the `0.00 GB/s` of a phase that moved too few
    bytes to show."""
    assert collapsed(load("semantics-nfs"))[3] == (
        "0123456789ab coord.append append 1 - - 8000.0 ops/s 400 µs good ok"
    )


def test_small_rate_keeps_two_digits() -> None:
    """A phase that moved 4,563,613 B/s must not read `0.00 GB/s` like a phase that
    moved nothing."""
    record = load("rate-10gbps")
    phase = record.phases[0].model_copy(update={"throughput_bps": 4_563_613.0})
    assert collapsed(record.model_copy(update={"phases": [phase]}))[3] == (
        "a1b2c3d4e5f6 data.write write-10000000 1 0.0046 GB/s 0.0043 GiB/s "
        "1000.0 IOPS 12.5 ms good ok"
    )


def _local_record(stem: str) -> RunRecord:
    return RunRecord.model_validate_json(
        (GATE_RECORDS / "local" / f"{stem}.json").read_text()
    )


@pytest.mark.parametrize(
    ("record", "row", "phase", "caveats"),
    [
        pytest.param(
            _local_record("data.write-20261023T041321Z-f0cdc539"),
            "- data.write write-67108864 4 1.45 GB/s 1.35 GiB/s 21.5 IOPS - "
            "good; imbalanced ok",
            "write-67108864",
            ["imbalanced"],
            id="imbalanced",
        ),
        pytest.param(
            make_record(
                make_phase(
                    [(rank // 2, 10**9, 0, 1000) for rank in range(4)],
                    name="startup",
                    skew_bound_ns=100_000_000,
                ),
                scenario="agent.session",
                status="failed",
                error=ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=0),
            ),
            "- agent.session startup 4 - - 4000.0 starts/s 1.00 ms "
            "degraded; degraded timing failed, diagnostic",
            "startup",
            ["degraded timing"],
            id="degraded",
        ),
        pytest.param(
            make_record(
                make_phase(
                    [(0, 10**9, 0, 1000), (1, 4 * 10**9, 0, 1000)],
                    name="steady",
                    stonewall_ns=5 * 10**9,
                ),
                scenario="agent.session",
                params={"duration_s": 5},
            ),
            "- agent.session steady 2 - - 500.0 steps/s 4.00 ms good; imbalanced ok",
            "steady",
            ["imbalanced"],
            id="every-rank-out-of-work",
        ),
        pytest.param(
            _local_record("metadata.create-20261023T041259Z-316eb050"),
            "- metadata.create create 4 - - 68200.8 MD ops/s 146 µs good ok",
            "create",
            [],
            id="no-caveat",
        ),
    ],
)
def test_timing_caveats(
    record: RunRecord, row: str, phase: str, caveats: list[str]
) -> None:
    assert row in collapsed(record)
    phases = render_json([record])["records"][0]["phases"]
    assert {p["name"]: p["caveats"] for p in phases}[phase] == caveats


def test_semantics_table() -> None:
    """The fixture's check, written before PRISM recorded storage errors, reads
    `not recorded` in that column, and a check that recorded none reads `none`."""
    lines = collapsed(load("semantics-nfs"))
    header = (
        "job_id scenario fs_type property promised checked violations storage errors result "
        "misses by call"
    )
    row = (
        "0123456789ab coord.append nfs4 append_atomic no 8000 3 not recorded violated -"
    )
    note = (
        "0123456789ab coord.append append_atomic: 3 of 8,000 violated, not promised "
        "on nfs4, so they do not fail the run, first record 17 of rank 3 "
        "interleaved with record 4 of rank 5"
    )
    assert lines[lines.index(header) + 1 :] == [row, note]
    assert header not in collapsed(load("rate-10gbps"))
    record = load("semantics-nfs")
    held = record.semantics[0].model_copy(
        update={"promised": True, "checked": 1000, "violations": 0, "faults": {}}
    )
    one = held.model_copy(
        update={"property": "rename_exclusive", "checked": 50, "violations": 1}
    )
    late = held.model_copy(update={"property": "close_to_open", "timed_out": 2})
    both = one.model_copy(update={"timed_out": 2})
    none = held.model_copy(update={"property": "no_estale", "checked": 0})
    met = held.model_copy(update={"faults": {"stat ESTALE": 1, "read ENOENT": 2}})
    # A coord.lock check's pread RESIDUE count is unjudged lock observations,
    # which follow checked and stay out of the storage errors.
    lock = held.model_copy(
        update={
            "property": "fcntl_exclusion",
            "checked": 4,
            "faults": {"pread RESIDUE": 1, "pwrite EIO": 2},
        }
    )
    second = record.model_copy(
        update={"semantics": [held, one, late, both, none, met, lock]}
    )
    lines = collapsed(load("rate-10gbps"), second)
    assert lines[lines.index(header) + 1 :] == [
        (
            "0123456789ab coord.append nfs4 append_atomic yes 1000 0 none held on "
            "one host -"
        ),
        "0123456789ab coord.append nfs4 rename_exclusive yes 50 1 none violated -",
        "0123456789ab coord.append nfs4 close_to_open yes 1000 0 none timed out -",
        "0123456789ab coord.append nfs4 rename_exclusive yes 50 1 none violated -",
        "0123456789ab coord.append nfs4 no_estale yes 0 0 none not checked -",
        (
            "0123456789ab coord.append nfs4 append_atomic yes 1000 0 "
            "read ENOENT 2, stat ESTALE 1 held on one host -"
        ),
        (
            "0123456789ab coord.append nfs4 fcntl_exclusion yes 4, 1 unjudged lock "
            "observation 0 pwrite EIO 2 held on one host -"
        ),
    ]
    across = make_record(
        make_phase([(0, 10**9, 0, 1000), (1, 10**9, 0, 1000)], name="append"),
        scenario="coord.append",
        fs_type="nfs4",
        semantics=[held],
    )
    assert "- coord.append nfs4 append_atomic yes 1000 0 none held -" in collapsed(
        across
    )


@pytest.mark.parametrize(
    ("num_nodes", "nodes", "node_hosts", "result"),
    [
        pytest.param(
            2, ["h0"], ["h0", "h0"], "held on one host", id="two-nodes-one-host"
        ),
        pytest.param(
            2, ["h0", "h0"], ["h0", "h0"], "held on one host", id="repeated-host-name"
        ),
        pytest.param(2, ["h0", "h1"], ["h0", "h1"], "held", id="two-hosts"),
        pytest.param(1, ["h0"], ["h0"], "held on one host", id="one-node"),
        pytest.param(2, [], [], "held", id="no-hosts-two-nodes"),
        pytest.param(1, [], [], "held on one host", id="no-hosts-one-node"),
    ],
)
def test_held_label_counts_distinct_hosts(
    num_nodes: int, nodes: list[str], node_hosts: list[str], result: str
) -> None:
    """A held check reads `held on one host` when its ranks name one host.
    A host name listed twice counts once.
    If the record names no hosts, the label uses the node count."""
    held = SemanticsCheck(
        property="append_atomic",
        promised=True,
        checked=1000,
        violations=0,
        example=None,
        faults={},
    )
    record = make_record(
        make_phase(
            [(node, 10**9, 0, 1000) for node in range(num_nodes)], name="append"
        ),
        scenario="coord.append",
        fs_type="nfs4",
        semantics=[held],
    )
    record = record.model_copy(
        update={
            "ranks": record.ranks.model_copy(
                update={"nodes": nodes, "node_hosts": node_hosts}
            )
        }
    )
    lines = collapsed(record)
    assert f"- coord.append nfs4 append_atomic yes 1000 0 none {result} -" in lines, (
        "\n".join(lines)
    )


def test_target_line_names_lustre_client_versions() -> None:
    """The target line ends in each distinct Lustre client version that the
    record's node mounts name, sorted, and leaves it out when none does."""
    record = make_record(
        make_phase([(0, 10**9, 10**9, 10), (1, 10**9, 10**9, 10), (2, 10**9, 0, 10)])
    )
    assert record.node_facts is not None
    line = "target /mnt/fixture ext4 /dev/loop0 rw"
    assert render_text([record]).splitlines()[0] == line
    mount = NodeMount(source="fs@tcp:/fs", options={"rw": ""})
    facts = [
        f.model_copy(
            update={"mounts": [mount.model_copy(update={"lustre_version": v})]}
        )
        for f, v in zip(record.node_facts, ["2.15.5", "2.14.0", None], strict=True)
    ]
    versions = record.model_copy(update={"node_facts": facts})
    assert render_text([versions]).splitlines()[0] == (
        f"{line} lustre_version 2.14.0,2.15.5"
    )


def test_semantics_table_gives_misses_by_call() -> None:
    """A check that counts its calls gives each syscall's misses over that
    syscall's calls, so 4,750 missing stats read against 47,500,000 stats."""
    record = load("semantics-nfs")
    check = record.semantics[0].model_copy(update=_COUNTED_RACE)
    lines = collapsed(record.model_copy(update={"semantics": [check]}))
    assert lines[-1] == (
        "0123456789ab coord.append nfs4 atomic_replace yes 7004750 4750 not "
        "recorded violated stat ENOENT 4,750 in 47,500,000 calls (100 per 1M); "
        "open ENOENT 0 in 7,000,000 calls; read ENOENT 0 in 7,000,000 calls"
    )
    entry = render_json([record.model_copy(update={"semantics": [check]})])
    assert entry["records"][0]["semantics"][0]["misses"] == _COUNTED_RACE["misses"]


@pytest.mark.parametrize(
    ("scenario", "phase", "label"),
    [
        ("data.read", "read", "IOPS"),
        ("data.read", "list", "MD ops/s"),
        ("data.write", "list", "IOPS"),
        ("fio.job", "op-stat", "IOPS"),
        ("metadata.stat", "stat", "MD ops/s"),
        ("metadata.stat", "open", "MD ops/s"),
        ("agent.session", "startup", "starts/s"),
        ("agent.session", "startup-1", "starts/s"),
        ("agent.session", "steady", "steps/s"),
        ("agent.session", "steady-1", "steps/s"),
        ("agent.session", "cleanup-1", "removals/s"),
        ("agent.session", "op-stat", "MD ops/s"),
        ("agent.session", "op-read", "ops/s"),
        ("swarm.board", "board", "ops/s"),
    ],
)
def test_rate_label(scenario: str, phase: str, label: str) -> None:
    assert rate_label(scenario, phase) == label


@pytest.mark.parametrize(
    ("scenario", "phase", "unit"),
    [
        ("metadata.stat", "stat", "lookups/s"),
        ("metadata.stat", "open", "opens/s"),
        ("data.read", "list", "entries/s"),
        ("agent.session", "startup", "starts/s"),
        ("agent.session", "cleanup", "removals/s"),
        ("agent.session", "steady", "steps/s"),
    ],
)
def test_op_unit(scenario: str, phase: str, unit: str) -> None:
    assert op_unit(scenario, phase, this_build(scenario, phase)) == unit


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_page_names_rate_label(name: str) -> None:
    reading = page_sections(name, benchmark_page(name))["Reading the results"]
    label = rate_label(name, "steady")
    unit = op_unit(name, "steady", this_build(name, "steady"))
    sentence = f"The phase table of `prism report` shows `ops_per_s` as `{label}`"
    bullets = [b for b in f"\n{reading}".split("\n- ") if b.startswith(sentence)]
    assert len(bullets) == 1, (
        f"A bullet of Reading the results must start {sentence}, as How to add a "
        "scenario in AGENTS.md says"
    )
    assert f"show it as `{unit}`" in bullets[0]


def test_json_document(capsys: pytest.CaptureFixture[str]) -> None:
    """`--json` prints this document, keys in this order."""
    assert main(["report", str(RECORDS / "rate-10gbps.json"), "--json"]) == 0
    expected: dict[str, Any] = {
        "schema": "prism.report/v1",
        "records": [
            {
                "run_id": "data.write-20260928T120000Z-0000000a",
                "job_id": "a1b2c3d4e5f6",
                "scenario": "data.write",
                "status": "ok",
                "teardown": None,
                "target": {
                    "path": "/mnt/fixture",
                    "fs_type": "ext4",
                    "mount_source": "/dev/loop0",
                    "mount_options": {"rw": "", "relatime": ""},
                },
                "phases": [
                    {
                        "name": "write-10000000",
                        "role": None,
                        "pass": None,
                        "sweep_nodes": None,
                        "window": None,
                        "ranks": 1,
                        "throughput_bps": 1e10,
                        "ops_per_s": 1000.0,
                        "p99_ns": 12500000,
                        "open_from_ns": None,
                        "timing_quality": "good",
                        "caveats": [],
                        "directions": None,
                        "slow_ops": None,
                        "errno_counts": None,
                        "hazards": None,
                        "wire_per_op": None,
                    }
                ],
                "semantics": [],
            }
        ],
        "criteria": [],
        "verdict": None,
        "missing_jobs": [],
        "slow_nodes": [],
        "written": [],
        "agent_scaling": [],
        "agent_cost": [],
        "capacity_surface": [],
        "lead_map": [],
        "campaigns": [],
        "survivorship": [],
        "replication": [],
        "xchecks": [],
        "disclosure": {
            "schema": "prism.disclosure/v1",
            "versions": ["0.1.0.dev0"],
            "builds": ["not recorded"],
            "bundles": ["not recorded"],
            "site": {"launchers": ["local"], "ranks_per_node": [1], "nodes": [1]},
            "systems": [
                {
                    "source": "/dev/loop0",
                    "fs_type": "ext4",
                    "mount_class": "local",
                    "mount_options": {"rw": "", "relatime": ""},
                    "effective_options": None,
                    "options_differ": [],
                    "nodes": 1,
                    "kernels": [],
                    "cpu_models": [],
                    "cpus": [],
                    "mem_total_bytes": [],
                    "declared_promises": [],
                }
            ],
            "schedule": [],
            "schedule_checked": 1,
            "idle": {"true": 0, "false": 0, "unknown": 1},
        },
        "noise": None,
    }
    assert capsys.readouterr().out == json.dumps(expected) + "\n"


def test_older_v1_report_validates() -> None:
    """A `prism.report/v1` document that `prism report --json` printed for
    `rate-10gbps.json` before phase rows held `role`, `pass`, `sweep_nodes`, and
    `window` validates against `schemas/report.v1.json` and the model, which
    reads each of the four as null and prints it."""
    doc = json.loads((TESTS / "golden" / "report" / "v1_older.json").read_text())
    schema = json.loads((TESTS.parent / "schemas" / "report.v1.json").read_text())
    jsonschema.Draft202012Validator(schema).validate(doc)
    printed = ReportDocument.model_validate(doc).model_dump(mode="json")
    (phase,) = doc["records"][0]["phases"]
    phase |= {
        "role": None,
        "pass": None,
        "sweep_nodes": None,
        "window": None,
        "open_from_ns": None,
    }
    # A document printed before systems held `declared_promises` reads it as empty.
    for system in doc["disclosure"]["systems"]:
        system["declared_promises"] = []
    assert printed == doc


def test_printed_report_validates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The document that `prism report --json --out` prints for phases with a
    role, a pass, sweep nodes, and a window validates against
    `schemas/report.v1.json`. The model reads the values of `IDENTITIES` from
    the phase rows, `pass` by that name, and prints them back under the same
    names."""
    doc = printed_report(tmp_path, capsys, "--out", str(tmp_path / "out"))
    passes = {p["pass"] for r in doc["records"] for p in r["phases"]}
    assert passes == {None, "quiet_pre", "contended", "quiet_post"}
    schema = json.loads((TESTS.parent / "schemas" / "report.v1.json").read_text())
    jsonschema.Draft202012Validator(schema).validate(doc)
    read = ReportDocument.model_validate(doc)
    fields = [
        (
            r.job_id,
            [
                (
                    p.name,
                    p.role,
                    p.pass_,
                    p.sweep_nodes,
                    p.window,
                    p.ranks,
                    p.throughput_bps,
                )
                for p in r.phases
            ],
        )
        for r in read.records
    ]
    assert fields == IDENTITIES
    assert identities(read.model_dump(mode="json")) == IDENTITIES


def test_json_report_keeps_each_records_checks() -> None:
    """An unpromised violation leaves `status` at `ok` and still reaches the
    record's entry with its counts and example."""
    entry = render_json([load("semantics-nfs")])["records"][0]
    assert (entry["status"], entry["semantics"]) == (
        "ok",
        [
            {
                "property": "append_atomic",
                "promised": False,
                "checked": 8000,
                "violations": 3,
                "example": "record 17 of rank 3 interleaved with record 4 of rank 5",
                "timed_out": 0,
                "faults": {},
                "calls": {},
                "misses": {},
            }
        ],
    )


def test_json_slow_ops() -> None:
    """A phase's slow ops and errno counts reach the JSON report as the record
    holds them, with `started_at` in the record's UTC text."""
    record = load("rate-10gbps")
    stall = SlowOpRecord(
        rank=1,
        op_index=7,
        latency_ns=5_120_000_000,
        started_at=datetime(2026, 9, 28, 12, 0, 1, tzinfo=timezone.utc),
        path="shared/hot",
        errno="EIO",
    )
    phase = record.phases[0].model_copy(
        update={"slow_ops": [stall], "errno_counts": {"EIO": 2}}
    )
    doc = render_json([record.model_copy(update={"phases": [phase]})])
    [got] = doc["records"][0]["phases"]
    assert (got["slow_ops"], got["errno_counts"]) == (
        [
            {
                "rank": 1,
                "op_index": 7,
                "latency_ns": 5_120_000_000,
                "started_at": "2026-09-28T12:00:01.000000Z",
                "path": "shared/hot",
                "errno": "EIO",
            }
        ],
        {"EIO": 2},
    )


def ranks(*shares: tuple[int, int, int | None, float]) -> list[PerRankRecord]:
    """Per-rank shares of `(node, duration_ns, target, GB moved)`, one per rank."""
    return [
        PerRankRecord(
            rank=i, duration_ns=d, bytes=int(gb * 10**9), ops=1, node=n, target=t
        )
        for i, (n, d, t, gb) in enumerate(shares)
    ]


def test_share_tables() -> None:
    record = load("rate-10gbps")
    paths = [record.target.model_copy(update={"path": p}) for p in ("/mnt/a", "/mnt/b")]
    client = [
        ClientCounters(
            node=0,
            op_class="metadata",
            rpc_retrans=3,
            queue_mean_ns=1_200_000,
            rtt_mean_ns=800_000.0,
        ),
        ClientCounters(node=1),
    ]
    phase = record.phases[0].model_copy(
        update={
            "per_rank": ranks((0, 10**9, 0, 1), (0, 10**9, 0, 1), (1, 2 * 10**9, 1, 2)),
            "client": client,
            "server_observed_bytes": 5 * 10**9,
        }
    )
    record = record.model_copy(update={"targets": paths, "phases": [phase]})
    assert collapsed(record)[2:] == [
        "job_id scenario phase ranks GB/s GiB/s ops/s p99 timing status bytes/server",
        (
            "a1b2c3d4e5f6 data.write write-10000000 1 10.00 GB/s 9.31 GiB/s 1000.0 IOPS "
            "12.5 ms good ok 2.00"
        ),
        "",
        "job_id phase target bytes GB/s",
        "a1b2c3d4e5f6 write-10000000 /mnt/a 2000000000 2.00 GB/s",
        "a1b2c3d4e5f6 write-10000000 /mnt/b 2000000000 1.00 GB/s",
        "",
        "per node: share under contention, not node health",
        "job_id phase node bytes GB/s class target rpc_retrans queue_mean rtt_mean",
        "a1b2c3d4e5f6 write-10000000 0 2000000000 2.00 GB/s",
        "metadata - 3 1.20 ms 800 µs",
        "a1b2c3d4e5f6 write-10000000 1 2000000000 1.00 GB/s",
    ]
    local = phase.model_copy(
        update={"client": [ClientCounters(node=0)], "per_rank": ranks((0, 1, None, 1))}
    )
    one_node = record.model_copy(update={"targets": None, "phases": [local]})
    fio = load("fio-mixed").model_copy(update={"params": {"job": "full"}})
    assert collapsed(one_node, fio)[2:] == [
        "job_id scenario phase ranks GB/s GiB/s ops/s p99 timing status bytes/server",
        (
            "a1b2c3d4e5f6 data.write write-10000000 1 10.00 GB/s 9.31 GiB/s 1000.0 IOPS "
            "12.5 ms good ok 2.00"
        ),
        (
            "b2c3d4e5f6a1 fio.job read-and-write-80 1 8.19 GB/s 7.63 GiB/s 125000.0 IOPS "
            "3.07 ms good ok -"
        ),
        "read 6.55 GB/s 6.10 GiB/s 100000.0 IOPS 1.54 ms",
        "write 1.64 GB/s 1.53 GiB/s 25000.0 IOPS 4.10 ms",
    ]


def test_failed_and_skipped_records(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failed record's phases print as diagnostic rows, and every record that did
    not finish ok prints its error. Its mount state gives no client causes row.
    `prism report` without a plan still exits 0."""
    record = load("rate-10gbps")
    error = ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, message="digest mismatch", rank=0)
    phase = record.phases[0].model_copy(update={"mount_state": [MountState(node=0)]})
    failed = record.model_copy(
        update={"status": "failed", "error": error, "phases": [phase]}
    )
    missing = ErrorInfo(
        kind=ErrorKind.MISSING_DEPENDENCY, message="fio not found", rank=None
    )
    skipped = record.model_copy(
        update={
            "run_id": "skipped-run",
            "job_id": None,
            "status": "skipped",
            "error": missing,
            "phases": [],
        }
    )
    assert collapsed(failed, skipped)[2:] == [
        "job_id scenario phase ranks GB/s GiB/s ops/s p99 timing status",
        (
            "a1b2c3d4e5f6 data.write write-10000000 1 10.00 GB/s 9.31 GiB/s "
            "1000.0 IOPS 12.5 ms good failed, diagnostic"
        ),
        "",
        "records that did not finish ok",
        "job_id run_id status error rank message",
        (
            "a1b2c3d4e5f6 data.write-20260928T120000Z-0000000a failed "
            "verify_mismatch 0 digest mismatch"
        ),
        "- skipped-run skipped missing_dependency - fio not found",
    ]
    path = tmp_path / "failed.json"
    path.write_text(failed.model_dump_json())
    assert main(["report", str(path)]) == 0
    assert "failed, diagnostic" in capsys.readouterr().out


def test_superseded_record_is_marked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A record that did not finish ok and that a later record of its job replaced
    reads `<status>, superseded` in the table of records that did not finish ok."""
    record = load("rate-10gbps")
    missing = ErrorInfo(
        kind=ErrorKind.MISSING_DEPENDENCY, message="fio not found", rank=None
    )
    skipped = {"status": "skipped", "error": missing, "phases": []}
    later = record.finished_at + timedelta(seconds=60)
    runs = {
        "j-skipped": record.model_copy(update={"job_id": "j", **skipped}),
        "j-ok": record.model_copy(update={"job_id": "j", "finished_at": later}),
        "k-skipped": record.model_copy(update={"job_id": "k", **skipped}),
    }
    for run_id, r in runs.items():
        doc = r.model_copy(update={"run_id": run_id}).model_dump_json()
        (tmp_path / f"{run_id}.json").write_text(doc)
    assert main(["report", str(tmp_path)]) == 0
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    start = lines.index("records that did not finish ok")
    assert lines[start + 1 : start + 4] == [
        "job_id run_id status error rank message",
        "j j-skipped skipped, superseded missing_dependency - fio not found",
        "k k-skipped skipped missing_dependency - fio not found",
    ]


_CLEANUP_PLAN = {
    "schema": "prism.plan/v1",
    "name": "cleanup",
    "intent": "synthetic check",
    "targets": {"a": "/mnt/fixture"},
    "jobs": [
        {
            "name": "w",
            "scenario": "data.write",
            "target": "a",
            "ranks": 1,
            "repeat": 1,
            "params": {"file_size": 4096, "files_per_rank": 10, "duration_s": None},
        }
    ],
    "criteria": [
        {
            "job": "w",
            "phase": "write-4096",
            "metric": "ops_per_s",
            "op": ">=",
            "value": 1,
            "unit": "ops/s",
            "aggregate": "median",
        }
    ],
}
_CLEANUP_HEAD = "job_id scenario phase ranks GB/s GiB/s ops/s p99 timing status"
_CLEANUP_ROW = (
    "1aea5a50fa63 data.write write-4096 1 0.000041 GB/s 0.000038 GiB/s 10.0 IOPS - good"
)
_CLEANUP_PASS = [
    "benchmark job phase metric cell aggregate observed op value verdict",
    "data.write w write-4096 ops_per_s - median 10.0 ops/s >= 1.0 ops/s pass",
    "",
    "verdict: pass, 0 failed, 0 inconclusive, 1 passed of 1 criterion cell",
]


@pytest.mark.parametrize(
    ("teardown", "code", "tables"),
    [
        pytest.param(
            "done",
            0,
            [_CLEANUP_HEAD, f"{_CLEANUP_ROW} ok", "", *_CLEANUP_PASS],
            id="done",
        ),
        pytest.param(
            "pending",
            0,
            [_CLEANUP_HEAD, f"{_CLEANUP_ROW} ok, teardown pending", "", *_CLEANUP_PASS],
            id="pending",
        ),
        pytest.param(
            "failed",
            5,
            [
                _CLEANUP_HEAD,
                f"{_CLEANUP_ROW} failed, diagnostic, teardown failed",
                "",
                "records that did not finish ok",
                "job_id run_id status error rank message",
                "1aea5a50fa63 r1 failed, teardown failed io_error 0 cannot remove w",
                "",
                "benchmark job phase metric cell aggregate observed op value verdict",
                (
                    "data.write w write-4096 ops_per_s - median - >= 1.0 ops/s "
                    "inconclusive (run failed)"
                ),
                "data.write w records - - - - - inconclusive (run failed)",
                "",
                (
                    "verdict: inconclusive, 0 failed, 1 inconclusive, 0 passed of 1 "
                    "criterion cell, 1 cell has a repeat without an ok record; first: "
                    "data.write write-4096 ops_per_s: median of 1 repeat, unknown "
                    "against >= 1.0 ops/s, run failed"
                ),
            ],
            id="failed",
        ),
    ],
)
def test_teardown_state_is_marked(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    teardown: str,
    code: int,
    tables: list[str],
) -> None:
    """A record whose `teardown` is `pending`, because the job ended after rank 0
    wrote it, keeps the numbers and the plan verdict of the same record with
    `teardown` `done`, and its status says the teardown is pending. A failed
    teardown fails the run and its status says so. The JSON report's record holds
    the `teardown` state."""
    plan = tmp_path / "plan.yaml"
    plan.write_text(json.dumps(_CLEANUP_PLAN))
    [(_, _, spec)] = expand(load_plan(plan))
    phase = make_phase([(0, 1_000_000_000, 40960, 10)], name="write-4096")
    update: dict[str, object] = {"teardown": teardown}
    if teardown == "failed":
        error = ErrorInfo(kind=ErrorKind.IO_ERROR, message="cannot remove w", rank=0)
        update |= {"status": "failed", "error": error}
    record = ran_job(make_record(phase), spec, run_id="r1", **update)
    (tmp_path / "records").mkdir()
    (tmp_path / "records" / "r1.json").write_text(record.model_dump_json())
    assert main(["report", str(tmp_path / "records"), "--plan", str(plan)]) == code
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    # The disclosure block before the verdict does not depend on the teardown.
    start = lines.index("disclosure")
    del lines[start : lines.index("", start) + 1]
    assert lines[lines.index(_CLEANUP_HEAD) :] == tables
    args = ["report", str(tmp_path / "records"), "--plan", str(plan), "--json"]
    assert main(args) == code
    assert json.loads(capsys.readouterr().out)["records"][0]["teardown"] == teardown


def test_node_table_takes_every_counter_node() -> None:
    """In a neighbor job the victim's phase holds the counters of both roles' nodes,
    so node 1, where only the neighbor ran, gets its rows, and a target-list
    counter names its target."""
    record = load("rate-10gbps")
    paths = [record.target.model_copy(update={"path": p}) for p in ("/mnt/a", "/mnt/b")]
    client = [
        ClientCounters(
            node=0, target=0, op_class="data", rpc_retrans=0, rtt_mean_ns=1000.0
        ),
        ClientCounters(
            node=1,
            target=1,
            op_class="data",
            rpc_retrans=23,
            queue_mean_ns=123_456_789.0,
            rtt_mean_ns=10_000_000.0,
        ),
    ]
    victim = record.phases[0].model_copy(
        update={"per_rank": ranks((0, 10**9, 0, 1)), "client": client}
    )
    record = record.model_copy(update={"targets": paths, "phases": [victim]})
    lines = collapsed(record)
    start = lines.index("per node: share under contention, not node health")
    assert lines[start + 1 :] == [
        "job_id phase node bytes GB/s class target rpc_retrans queue_mean rtt_mean",
        "a1b2c3d4e5f6 write-10000000 0 1000000000 1.00 GB/s",
        "data /mnt/a 0 - 1.00 µs",
        "a1b2c3d4e5f6 write-10000000 1 - -",
        "data /mnt/b 23 123 ms 10.0 ms",
    ]


def test_zero_backend_bytes_are_flagged() -> None:
    """Backend bytes of 0 are a value: the phase gets a `bytes/server` cell that
    flags the bytes the backend never saw."""
    record = load("rate-10gbps")
    phase = record.phases[0].model_copy(update={"server_observed_bytes": 0})
    assert collapsed(record.model_copy(update={"phases": [phase]}))[2:] == [
        "job_id scenario phase ranks GB/s GiB/s ops/s p99 timing status bytes/server",
        (
            "a1b2c3d4e5f6 data.write write-10000000 1 10.00 GB/s 9.31 GiB/s "
            "1000.0 IOPS 12.5 ms good ok inf, backend saw 0 bytes"
        ),
    ]


def sweep_passes_window() -> list[RunRecord]:
    """Three records of the phase of `rate-10gbps`, valid as `prism report`
    reads them: a node sweep of 3 ranks on nodes 0 to 2 and then of 2 ranks on
    nodes 3 and 4, where node 4 moves 0.75 GB/s and each other node 0.8 or 1
    GB/s; a neighbor job whose victim runs its `quiet_pre`, `contended`, and
    `quiet_post` passes at 10, 8, and 9 GB/s and whose neighbor runs its
    `contended` pass at 2.5 GB/s; and a job whose phase `read` shares the
    window of `write-10000000`."""
    record = load("rate-10gbps")
    base = record.phases[0]
    second = 10**9
    sweep = [
        base.model_copy(
            update={
                "sweep_nodes": [0, 1, 2],
                "world_size": 3,
                "per_rank": ranks(
                    (0, second, None, 1), (1, second, None, 0.8), (2, second, None, 1)
                ),
            }
        ),
        base.model_copy(
            update={
                "sweep_nodes": [3, 4],
                "world_size": 2,
                "per_rank": ranks((3, second, None, 1), (4, 2 * second, None, 1.5)),
            }
        ),
    ]
    effect = NeighborEffect(
        covered=False,
        slowdown_p99=None,
        throughput_retained=0.8,
        neighbor_bps=2.5e9,
        baseline_drift=0.04,
        qos_cap_ratio=0.95,
    )
    passes = [
        base.model_copy(update={"role": "victim", "pass_": "quiet_pre"}),
        base.model_copy(
            update={
                "role": "victim",
                "pass_": "contended",
                "neighbor_effect": effect,
                "throughput_bps": 8e9,
            }
        ),
        base.model_copy(
            update={"role": "neighbor", "pass_": "contended", "throughput_bps": 2.5e9}
        ),
        base.model_copy(
            update={"role": "victim", "pass_": "quiet_post", "throughput_bps": 9e9}
        ),
    ]
    window = base.model_copy(update={"name": "read", "window": "write-10000000"})
    jobs = [
        ("a", "a1b2c3d4e5f6", sweep),
        ("b", "0123456789ab", passes),
        ("c", "fedcba987654", [base, window]),
    ]
    return [
        RunRecord.model_validate_json(
            record.model_copy(
                update={
                    "run_id": f"data.write-20260928T120000Z-0000000{x}",
                    "job_id": job_id,
                    "phases": phases,
                }
            ).model_dump_json()
        )
        for x, job_id, phases in jobs
    ]


def test_phase_rows_name_sweep_nodes_passes_and_windows() -> None:
    """A node sweep's phase row names its nodes, a neighbor pass's row its role
    and pass, and a phase that shares another's window the lead, after the
    phase's own name."""
    lines = collapsed(*sweep_passes_window())
    rates = "10.00 GB/s 9.31 GiB/s 1000.0 IOPS 12.5 ms good ok"
    assert lines[3:11] == [
        f"a1b2c3d4e5f6 data.write write-10000000 nodes 0,1,2 3 {rates}",
        f"a1b2c3d4e5f6 data.write write-10000000 nodes 3,4 2 {rates}",
        f"0123456789ab data.write write-10000000 victim quiet_pre 1 {rates}",
        (
            "0123456789ab data.write write-10000000 victim contended 1 8.00 GB/s "
            "7.45 GiB/s 1000.0 IOPS 12.5 ms good ok"
        ),
        (
            "0123456789ab data.write write-10000000 neighbor contended 1 2.50 GB/s "
            "2.33 GiB/s 1000.0 IOPS 12.5 ms good ok"
        ),
        (
            "0123456789ab data.write write-10000000 victim quiet_post 1 9.00 GB/s "
            "8.38 GiB/s 1000.0 IOPS 12.5 ms good ok"
        ),
        f"fedcba987654 data.write write-10000000 1 {rates}",
        f"fedcba987654 data.write read (window of write-10000000) 1 {rates}",
    ]


def test_slow_node_and_neighbor_diagnostics() -> None:
    """The per-node table gives each swept node's rate and marks node 4, at 0.75
    GB/s, slow, which the JSON report lists in `slow_nodes`, and the neighbor
    line gives the victim's `neighbor_effect`."""
    records = sweep_passes_window()
    assert collapsed(*records)[11:] == [
        "",
        "job_id phase node GB/s health",
        "a1b2c3d4e5f6 write-10000000 0 1.00 GB/s ok",
        "a1b2c3d4e5f6 write-10000000 1 0.80 GB/s ok",
        "a1b2c3d4e5f6 write-10000000 2 1.00 GB/s ok",
        "a1b2c3d4e5f6 write-10000000 3 1.00 GB/s ok",
        "a1b2c3d4e5f6 write-10000000 4 0.75 GB/s slow",
        "",
        (
            "neighbor 0123456789ab write-10000000: covered=no slowdown_p99=- "
            "throughput_retained=0.80 baseline_drift=0.04 qos_cap_ratio=0.95 "
            "neighbor_bps=2.50 GB/s"
        ),
    ]
    assert render_json(records)["slow_nodes"] == [
        {"job_id": "a1b2c3d4e5f6", "phase": "write-10000000", "node": 4}
    ]


def printed_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], *argv: str
) -> Any:
    """Return the document that `prism report --json` with `argv` prints for
    the records of `sweep_passes_window`, each written to its own file under
    `tmp_path`."""
    paths = []
    for record in sweep_passes_window():
        path = tmp_path / f"{record.job_id}.json"
        path.write_text(record.model_dump_json())
        paths.append(str(path))
    assert main(["report", *paths, "--json", *argv]) == 0
    return json.loads(capsys.readouterr().out)


IDENTITY = ("name", "role", "pass", "sweep_nodes", "window", "ranks", "throughput_bps")
"""The keys of a JSON phase row that tell it apart from the job's other rows,
and its rate."""
IDENTITIES = [
    (
        "a1b2c3d4e5f6",
        [
            ("write-10000000", None, None, [0, 1, 2], None, 3, 1e10),
            ("write-10000000", None, None, [3, 4], None, 2, 1e10),
        ],
    ),
    (
        "0123456789ab",
        [
            ("write-10000000", "victim", "quiet_pre", None, None, 1, 1e10),
            ("write-10000000", "victim", "contended", None, None, 1, 8e9),
            ("write-10000000", "neighbor", "contended", None, None, 1, 2.5e9),
            ("write-10000000", "victim", "quiet_post", None, None, 1, 9e9),
        ],
    ),
    (
        "fedcba987654",
        [
            ("write-10000000", None, None, None, None, 1, 1e10),
            ("read", None, None, None, "write-10000000", 1, 1e10),
        ],
    ),
]
"""The `IDENTITY` values of each JSON phase row of the records of
`sweep_passes_window`, by job."""


def identities(doc: Any) -> list[tuple[str, list[tuple[Any, ...]]]]:
    """Return the `IDENTITY` values of each phase row of the JSON report `doc`,
    by job."""
    return [
        (r["job_id"], [tuple(p[k] for k in IDENTITY) for p in r["phases"]])
        for r in doc["records"]
    ]


@pytest.mark.parametrize("out", [False, True], ids=["stdout", "out"])
def test_json_phase_rows_keep_their_identity(
    out: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`prism report --json`, with `--out` and without, prints each phase row
    with the phase's own `name` and the `role`, `pass`, `sweep_nodes`, and
    `window` of its record, null where the record has none, beside its rank
    count and rate, so a reader tells apart the victim's three passes and the
    neighbor's contended pass, all of one name and rank count, and the two
    parts of a node sweep, and finds the lead of a phase that shares its
    window."""
    argv = ["--out", str(tmp_path / "out")] if out else []
    doc = printed_report(tmp_path, capsys, *argv)
    assert identities(doc) == IDENTITIES


def criterion(**fields: Any) -> CriterionResult:
    """A result of job `w` of 3 repeats on target `a`, with `fields`."""
    base: dict[str, Any] = {
        "job": "w",
        "cell": {},
        "target": "a",
        "baseline_target": None,
        "repeats": 3,
        "aggregate": "median",
        "verdict": "pass",
        "reason": None,
    }
    return CriterionResult.model_validate(base | fields)


RESULTS = [
    criterion(
        cell={"ranks": 4, "file_size": 4096},
        phase="write-10000000",
        metric="throughput_bps",
        observed=9.5e9,
        op=">=",
        value=9,
        unit="GB/s",
    ),
    criterion(
        phase="write-10000000",
        metric="latency.p50_ns",
        observed=12_500_000,
        op="<=",
        value=1,
        unit="s",
    ),
    criterion(
        job="s",
        cell={"hot": False},
        phase="stat",
        metric="ops_per_s",
        observed=750_000,
        op=">=",
        value=1_000_000,
        unit="ops/s",
        verdict="fail",
    ),
    criterion(
        job="s",
        cell={"hot": False},
        baseline_target="b",
        phase="stat",
        metric="ops_per_s",
        observed=None,
        op=">=",
        value=1,
        unit="ratio",
        verdict="inconclusive",
        reason="null metric",
    ),
    criterion(
        phase=None,
        metric="semantics",
        aggregate=None,
        observed=None,
        op=None,
        value=None,
        unit=None,
        verdict="fail",
        reason="promised property violated",
    ),
]
"""Five results of a plan on targets a and b: the ledger's cell words, a
duration in ms judged in s, an op rate bound with digit groups, a ratio of
two targets, and a built-in check."""


def test_criteria_table() -> None:
    """Each row names its benchmark, its target, as `<target> / <baseline>` for a
    `baseline_target` criterion, its phase and metric, and its cell as the
    evidence ledger words it, and prints its numbers as the pages do, in the
    criterion's unit."""
    verdict = PlanVerdict(verdict="fail", results=RESULTS)
    scenarios = {"w": "data.write", "s": "metadata.stat"}
    text = render_text([load("semantics-nfs")], verdict, scenarios=scenarios)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    at = lines.index(
        "benchmark job target phase metric cell aggregate observed op value verdict"
    )
    assert lines[at + 1 : at + 6] == [
        (
            "data.write w a write-10000000 throughput_bps file_size=4096 ranks=4 "
            "median 9.50 GB/s >= 9.00 GB/s pass"
        ),
        "data.write w a write-10000000 latency.p50_ns - median 12.5 ms <= 1.00 s pass",
        (
            "metadata.stat s a stat ops_per_s hot=false median 750,000 ops/s >= "
            "1,000,000 ops/s fail"
        ),
        (
            "metadata.stat s a / b stat ops_per_s hot=false median - >= 1.00x "
            "inconclusive (null metric)"
        ),
        "data.write w a semantics - - - - - fail (promised property violated)",
    ]
    assert lines[-1] == (
        "verdict: fail, 1 failed, 1 inconclusive, 2 passed of 4 criterion cells, "
        "built-in checks failed in 1 cell; first: metadata.stat stat ops_per_s on a "
        "at hot=false: median of 3 repeats, 750,000 ops/s against >= 1,000,000 ops/s"
    )


def test_criterion_value_prints_the_examples_of_the_docs() -> None:
    """docs/qualification.md and the docstring of `criterion_value` give as
    examples what `criterion_value` prints for an op rate, a byte rate, a
    duration, and a ratio."""
    examples = [
        criterion_value(40_500, "ops/s"),
        criterion_value(250_000_000, "MB/s"),
        criterion_value(12_500_000, "s"),
        criterion_value(0.8, "ratio"),
    ]
    assert examples == ["40,500 ops/s", "250.00 MB/s", "12.5 ms", "0.80x"]
    doc = (TESTS.parent / "docs" / "qualification.md").read_text()
    assert [e for e in examples if f"such as `{e}`" not in doc] == []
    docstring = " ".join((criterion_value.__doc__ or "").split())
    assert [e for e in examples[1:] if f"such as `{e}`" not in docstring] == []


@pytest.mark.parametrize(
    ("observed", "shown"),
    [(0.004, "0.0040"), (0.0058, "0.0058"), (0.5, "0.50"), (29560.94, "29,561")],
)
def test_criteria_table_op_rate(observed: float, shown: str) -> None:
    """An op rate reads as the pages print it: two significant digits under 1,
    so it never reads 0.00, and whole with digit groups from 100. A plan on one
    target gets no target column."""
    result = criterion(
        job="conda",
        phase="install",
        metric="ops_per_s",
        observed=observed,
        op=">=",
        value=0.01,
        unit="ops/s",
        verdict="fail",
    )
    text = render_text(
        [load("semantics-nfs")], PlanVerdict(verdict="fail", results=[result])
    )
    rows = [" ".join(line.split()) for line in text.splitlines()]
    assert "benchmark job phase metric cell aggregate observed op value verdict" in rows
    assert (
        f"- conda install ops_per_s - median {shown} ops/s >= 0.010 ops/s fail" in rows
    )


@pytest.mark.parametrize(
    ("metric", "observed", "value", "unit", "compare", "row"),
    [
        pytest.param(
            "latency.p50_ns",
            18_280_000.0,
            25,
            "ms",
            "difference",
            "+18.28 ms <= 25.0 ms pass",
            id="difference",
        ),
        pytest.param(
            "latency.p50_ns",
            -1_000_000.0,
            25,
            "ms",
            "difference",
            "-1.00 ms <= 25.0 ms pass",
            id="negative",
        ),
        pytest.param(
            "latency.p99_ns",
            7_500_000.0,
            0.05,
            "s",
            "ratio",
            "7.50 ms <= 50.0 ms pass",
            id="time-below-unit",
        ),
        pytest.param(
            "latency.p99_ns",
            250_400_000.0,
            250,
            "ms",
            "ratio",
            "250.40 ms <= 250 ms fail",
            id="time-just-over-bound",
        ),
        pytest.param(
            "hazards.append.lost",
            0.0,
            0,
            "count",
            "difference",
            "+0 count <= 0 count pass",
            id="count",
        ),
        pytest.param(
            "latency.p50_ns",
            1.21,
            1.5,
            "ratio",
            "ratio",
            "1.21x <= 1.50x pass",
            id="ratio",
        ),
    ],
)
def test_criteria_table_baseline(
    metric: str,
    observed: float,
    value: float,
    unit: str,
    compare: Literal["ratio", "difference"],
    row: str,
) -> None:
    """A difference row signs its value, its target column names the baseline
    target, and a ratio row prints as a plain criterion does. An observed time
    below 1 in the bound's unit switches unit, and one just over its bound keeps
    two decimals in the bound's unit, so it never prints equal to the bound."""
    result = CriterionResult(
        job="node",
        target="nfs",
        repeats=3,
        phase="steady",
        aggregate="median",
        cell={"agents_per_rank": 1, "ranks": 1},
        metric=metric,
        observed=observed,
        op="<=",
        value=value,
        unit=unit,
        verdict="fail" if row.endswith(" fail") else "pass",
        reason=None,
        compare=compare,
        baseline_target="local",
    )
    text = render_text(
        [load("semantics-nfs")], PlanVerdict(verdict="pass", results=[result])
    )
    rows = [" ".join(line.split()) for line in text.splitlines()]
    cell = f"steady {metric} agents_per_rank=1 ranks=1 median {row}"
    assert f"- node nfs / local {cell}" in rows


def test_missing_jobs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plan = load_plan(SMOKE)
    specs = expand(plan)
    records = [ran_job(load("rate-10gbps"), s, run_id=s.job_id) for _, _, s in specs]
    dropped = [r for r in records if r.job_id != "b13440e341f2"]
    assert len(dropped) == 17
    for r in dropped:
        (tmp_path / f"{r.job_id}.json").write_text(r.model_dump_json())
    assert main(["report", str(tmp_path), "--plan", str(SMOKE), "--json"]) == 5
    assert json.loads(capsys.readouterr().out)["missing_jobs"] == [
        {
            "job_id": "b13440e341f2",
            "job": "write",
            "repeat_index": 2,
            "scenario": "data.write",
            "target": "scratch",
            "ranks": 4,
            "params": {
                "file_size": [33554432],
                "files_per_rank": 2,
                "io_mode": "direct",
                "durability": "fsync",
                "duration_s": None,
            },
        }
    ]
    failed = [
        r.model_copy(update={"status": "failed"}) if r.job_id == "b26c79c8f439" else r
        for r in dropped
    ]
    found = planned_records(None, specs, failed)
    assert [m["job_id"] for m in missing_jobs(specs, found)] == [
        "b13440e341f2",
        "b26c79c8f439",
    ]


def test_json_report_names_targets_by_label(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under `--label scratch=lustre`, the JSON report names the plan target
    `lustre` in every criterion and in the missing job, as summary.json does."""
    records = tmp_path / "records"
    records.mkdir()
    for _, _, s in expand(load_plan(SMOKE)):
        if s.job_id != "b13440e341f2":
            r = ran_job(load("rate-10gbps"), s, run_id=s.job_id)
            (records / f"{r.job_id}.json").write_text(r.model_dump_json())
    argv = [str(records), "--plan", str(SMOKE), "--label", "scratch=lustre"]
    assert main(["report", *argv, "--out", str(tmp_path / "out"), "--json"]) == 5
    doc = json.loads(capsys.readouterr().out)
    assert [(m["job_id"], m["target"]) for m in doc["missing_jobs"]] == [
        ("b13440e341f2", "lustre")
    ]
    assert {c["target"] for c in doc["criteria"]} == {"lustre"}


def test_json_without_out_prints_no_summary(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--json` without `--out` prints the records and the summary's
    `agent_scaling`, empty without an `agent.session` sweep, not the summary."""
    assert main(["report", str(RECORDS / "rate-10gbps.json"), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert [r["run_id"] for r in doc["records"]] == [
        "data.write-20260928T120000Z-0000000a"
    ]
    assert (doc["agent_scaling"], "cells" in doc) == ([], False)


def test_directory_lists_records_by_name(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["report", str(RECORDS), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert [r["job_id"] for r in doc["records"]] == [
        "b2c3d4e5f6a1",
        "a1b2c3d4e5f6",
        "0123456789ab",
        "0123456789ab",
    ]
    assert doc["records"][0]["phases"][0]["directions"] == {
        "read": {
            "throughput_bps": 6.5536e9,
            "ops_per_s": 100000.0,
            "p99_ns": 1536000,
            "open_from_ns": None,
        },
        "write": {
            "throughput_bps": 1.6384e9,
            "ops_per_s": 25000.0,
            "p99_ns": 4096000,
            "open_from_ns": None,
        },
    }


@pytest.mark.parametrize(
    ("text", "kind", "message"),
    [
        pytest.param(
            None,
            "usage",
            r"cannot read .*/r\.json: No such file or directory \(ENOENT\)\Z",
            id="missing",
        ),
        pytest.param(
            "{",
            "validation",
            r".*/r\.json is not valid JSON: Expecting property name enclosed in "
            r"double quotes: line 1 column 2 \(char 1\)\Z",
            id="not-json",
        ),
        pytest.param(
            "{}",
            "validation",
            r"invalid record .*/r\.json: schema_version: Field required",
            id="not-a-record",
        ),
        pytest.param(
            json.dumps(
                json.loads((RECORDS / "rate-10gbps.json").read_text())
                | {"target_list": ["/mnt/elsewhere"]}
            ),
            "validation",
            r"invalid record .*/r\.json: .*target_list entries \['/mnt/elsewhere'\]",
            id="undescribed-target",
        ),
    ],
)
def test_error_doc(
    text: str | None,
    kind: str,
    message: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "r.json"
    if text is not None:
        path.write_text(text)
    assert main(["report", str(RECORDS / "rate-10gbps.json"), str(path), "--json"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == kind
    assert re.match(message, error["message"])


@pytest.mark.parametrize("outcome", ("ok", "error"))
@pytest.mark.parametrize("start", ("enabled", "disabled", "frozen"))
def test_report_leaves_the_collector_as_it_found_it(
    tmp_path: Path,
    start: Literal["enabled", "disabled", "frozen"],
    outcome: Literal["ok", "error"],
) -> None:
    """The report command restores the collector's enabled state and freeze
    count after a normal return or an error."""
    path = tmp_path / "record.json"
    if outcome == "ok":
        record = make_record(make_phase([(0, SECOND, SECOND, 1)]))
        path.write_text(record.model_dump_json())
    else:
        path.write_text("not json")

    frozen_objects: list[object] = []
    try:
        if start == "disabled":
            gc.disable()
        else:
            gc.enable()
            if start == "frozen":
                frozen_objects = gc.get_objects()
                gc.freeze()
                assert gc.get_freeze_count() > 0
        before = (gc.isenabled(), gc.get_freeze_count())
        assert main(["report", str(path)]) == (0 if outcome == "ok" else 2)
        assert (gc.isenabled(), gc.get_freeze_count()) == before
    finally:
        gc.unfreeze()
        gc.enable()
        frozen_objects.clear()


def test_report_builds_with_the_collector_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The report command keeps the collector off from loading the records
    through writing the outputs. Collections never walk the loaded records
    during the command. The command turns the collector back on when it returns."""
    record = make_record(make_phase([(0, SECOND, SECOND, 1)]))
    path = tmp_path / "record.json"
    path.write_text(record.model_dump_json())
    states: dict[str, bool] = {}

    def observe(name: str, call: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            states[name] = gc.isenabled()
            return call(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(
        prism_bench.cli, "_load_records", observe("load", prism_bench.cli._load_records)
    )
    monkeypatch.setattr(
        prism_bench.summary,
        "build_summary",
        observe("build", prism_bench.summary.build_summary),
    )
    monkeypatch.setattr(
        prism_bench.export, "export", observe("export", prism_bench.export.export)
    )

    gc.enable()
    try:
        assert main(["report", "--out", str(tmp_path / "out"), str(path)]) == 0
        assert states == {"load": False, "build": False, "export": False}
        assert gc.isenabled()
    finally:
        gc.enable()


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        pytest.param("not-utf8", "is not UTF-8", id="not-utf8"),
        pytest.param(
            "not-json",
            "is not valid JSON: Expecting property name enclosed in double quotes: "
            "line 1 column 2 (char 1)",
            id="not-json",
        ),
        pytest.param(
            "key-twice", "is not valid JSON: found key 'run_id' twice", id="key-twice"
        ),
        pytest.param(
            "nested-too-deep",
            "is not valid JSON: nested too deep",
            id="nested-too-deep",
        ),
    ],
)
def test_report_refuses_a_record_that_does_not_parse(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    fault: str,
    message: str,
) -> None:
    """A record with a non-UTF-8 byte or invalid JSON, including a key named
    twice or nesting deeper than the JSON parser can go, fails validation and
    names the file."""
    path = tmp_path / "r.json"
    good = (
        (RECORDS / "rate-10gbps.json")
        .read_bytes()
        .replace(b'"path": "/mnt/fixture"', b'"path": "/mnt/caf\xc3\xa9"', 1)
    )
    path.write_bytes(good)
    argv = ["report", str(path), "--json"]
    assert main(argv) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["records"][0]["target"]["path"] == "/mnt/café"
    if fault == "not-utf8":
        bad = good.replace(b"\xc3\xa9", b"\xe9", 1)
    elif fault == "key-twice":
        bad = good.replace(b'"run_id":', b'"run_id": "duplicate", "run_id":', 1)
    elif fault == "nested-too-deep":
        bad = b"[" * 100_000 + b"]" * 100_000
    else:
        bad = b"{"
    path.write_bytes(bad)
    assert (main(argv), json.loads(capsys.readouterr().out)) == (
        2,
        {
            "error": {
                "kind": "validation",
                "message": f"{path} {message}",
                "rank": None,
                "details": [],
            }
        },
    )


def test_report_text_names_a_record_nested_too_deep(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without `--json` too, a record nested deeper than the JSON parser can go
    fails validation and names the file, where the record as written reports."""
    path = tmp_path / "r.json"
    path.write_bytes((RECORDS / "rate-10gbps.json").read_bytes())
    assert main(["report", str(path)]) == 0
    assert capsys.readouterr().err == ""
    path.write_bytes(b"[" * 100_000 + b"]" * 100_000)
    assert (main(["report", str(path)]), capsys.readouterr()) == (
        2,
        ("", f"prism: error: {path} is not valid JSON: nested too deep\n"),
    )


def test_report_refuses_a_record_nested_past_the_model_depth(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A record nested 500 deep, within Python's recursion limit but past the 200
    levels of pydantic's JSON mode, fails validation with pydantic's message and
    names the file, where the record as written reports."""
    path = tmp_path / "r.json"
    path.write_bytes((RECORDS / "rate-10gbps.json").read_bytes())
    assert main(["report", str(path), "--json"]) == 0
    capsys.readouterr()
    path.write_bytes(b"[" * 500 + b"]" * 500)
    msg = "Invalid JSON: recursion limit exceeded at line 1 column 202"
    assert (
        main(["report", str(path), "--json"]),
        json.loads(capsys.readouterr().out),
    ) == (
        2,
        {
            "error": {
                "kind": "validation",
                "message": f"invalid record {path}: {msg}",
                "rank": None,
                "details": [{"loc": "", "msg": msg}],
            }
        },
    )


@pytest.mark.parametrize(
    ("old", "new", "where"),
    [
        pytest.param(
            b'"run_id": "', b'"run_id": "\\ud800', "line 3 column 20", id="run-id"
        ),
        pytest.param(
            b'"path": "/mnt/fixture"',
            b'"path": "/mnt/\\ud800"',
            "line 34 column 25",
            id="target-path",
        ),
    ],
)
def test_report_refuses_a_record_with_a_lone_surrogate_escape(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    old: bytes,
    new: bytes,
    where: str,
) -> None:
    """A record whose JSON escapes a lone surrogate, which no UTF-8 text holds,
    fails validation and names the file before `--out` writes anything, where
    the record without the escape reports."""
    path = tmp_path / "r.json"
    good = (RECORDS / "rate-10gbps.json").read_bytes()
    path.write_bytes(good)
    assert main(["report", str(path), "--json"]) == 0
    capsys.readouterr()
    path.write_bytes(good.replace(old, new, 1))
    out = tmp_path / "out"
    msg = f"Invalid JSON: unexpected end of hex escape at {where}"
    argv = ["report", str(path), "--out", str(out), "--json"]
    assert (main(argv), json.loads(capsys.readouterr().out)) == (
        2,
        {
            "error": {
                "kind": "validation",
                "message": f"invalid record {path}: {msg}",
                "rank": None,
                "details": [{"loc": "", "msg": msg}],
            }
        },
    )
    assert not out.exists()


@pytest.mark.parametrize("fault", ["not-json", "key-twice", "nested-too-deep"])
def test_report_skips_a_raw_side_file_that_does_not_parse(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], fault: str
) -> None:
    """A raw side file that is not JSON, names a key twice, or nests deeper than
    the JSON parser can go gives its rank no raw doc, as a missing file does, so
    the phase's caveats name the rank, where the file as written gives none."""
    board = make_run_id("swarm.board", "bad-raw")
    shares = [(0, 10**9, 0, 0), (1, 10**9, 0, 100), (1, 10**9, 0, 100)]
    run = make_record(
        make_phase(shares, name="visibility"),
        make_phase(shares, name="race"),
        scenario="swarm.board",
        params={"boards": 1},
        run_id=board,
    )
    sides = [
        write_side_file(
            tmp_path, f"{board}-swarm/r{rank}-{phase}.json", "raw", b'{"polls": 0}'
        )
        for phase in ("visibility", "race")
        for rank in (1, 2)
    ]
    record = write_record(run.model_copy(update={"side_files": sides}), tmp_path)
    argv = ["report", str(record), "--json"]
    assert main(argv) == 0
    phases = json.loads(capsys.readouterr().out)["records"][0]["phases"]
    assert [p["caveats"] for p in phases] == [[], []]
    raw = tmp_path / f"{board}-swarm" / "r1-visibility.json"
    bad = {
        "not-json": b"{",
        "key-twice": raw.read_bytes().replace(
            b'{"polls": 0', b'{"polls": 9, "polls": 0', 1
        ),
        "nested-too-deep": b"[" * 100_000 + b"]" * 100_000,
    }[fault]
    raw.write_bytes(bad)
    doc = json.loads(record.read_text())
    for entry in doc["side_files"]:
        if entry["path"] == f"{board}-swarm/r1-visibility.json":
            entry["sha256"] = hashlib.sha256(bad).hexdigest()
    record.write_text(json.dumps(doc))
    assert main(argv) == 0
    phases = json.loads(capsys.readouterr().out)["records"][0]["phases"]
    assert [p["caveats"] for p in phases] == [["missing raw rank 1"], []]


def test_hazard_lines_in_answers() -> None:
    """Each benchmark's hazard lines follow its answer line and its POSIX check
    lines, which coord.append's unpromised append_atomic violations give in place
    of an answer line, and each target's hazard line follows the run's last
    benchmark."""
    records = hazards.nfs_a() + hazards.local_a()
    summary = build_summary(records, labels=hazards.LABELS)
    text = render_answers(summary, {f"r{i}.json": r for i, r in enumerate(records)})
    assert [line for line in text.splitlines() if "hazards" in line] == [
        (
            "  coord.append ranks=2 append hazards on nfs_a: lost 50 of 100 appends "
            "(node 0 lost 50 of 50, node 1 lost 0 of 50)"
        ),
        (
            "  coord.lock ranks=3 lock hazards on nfs_a: lock wait p50 at most "
            "2.03 ms, max 11.0 s; 2 waits over 1 s, 1 over 10 s; "
            "1 of 3 contenders starved (one wait at least half their time in the "
            "phase); fairness 0.72; holds p50 at most 1.02 ms"
        ),
        "  swarm.board ranks=2 race hazards on nfs_a: 4 readers, poller spread 234.4x",
        (
            "  swarm.board ranks=2 visibility hazards on nfs_a: 6 of 8 first stat polls "
            "stale (delay p50 at most 3.02 s, max at most 3.02 s); poller spread 4.0x"
        ),
        "  hazards on local_a: 0 promised violations; unpromised: none counted",
        (
            "  hazards on nfs_a: 0 promised violations; unpromised: lost 50 of 100 "
            "appends in coord.append at 2r·2n, lock wait max 11.0 s in coord.lock at "
            "3r·1n, 6 of 8 first stat polls stale (delay p50 at most 3.02 s) in "
            "swarm.board at 2r·1n"
        ),
    ]
    lines = text.splitlines()
    first = next(i for i, line in enumerate(lines) if "hazards" in line)
    assert lines[first - 2 : first] == [
        "answers for run local_a, nfs_a",
        "  coord.append: violated, not promised: append_atomic at 2r·2n, 50 of 100",
    ]
    end = lines.index("")
    assert (
        lines[end - 2]
        == "  hazards on local_a: 0 promised violations; unpromised: none counted"
    )


def test_hazard_section_rows() -> None:
    """The `hazards` table gives each block of each record phase, its clause, and
    its witness, the first one for appends, and the JSON report copies the
    blocks."""
    records = hazards.nfs_a()
    text = render_text(records)
    section = text.split("\nhazards\n")[1].splitlines()
    rows = [re.split(r"\s{2,}", line) for line in section]
    assert rows == [
        ["job_id", "run_id", "scenario", "phase", "hazard", "outcome", "witness"],
        [
            "-",
            "coord.append-20261001T120000Z-00000000",
            "coord.append",
            "append",
            "append",
            "lost 50 of 100 appends (node 0 lost 50 of 50, node 1 lost 0 of 50)",
            hazards.LOST_WITNESS,
        ],
        [
            "-",
            "coord.lock-20261001T120100Z-00000000",
            "coord.lock",
            "lock",
            "lock wait",
            (
                "lock wait p50 at most 2.03 ms, max 11.0 s; 2 waits over 1 s, "
                "1 over 10 s; 1 of 3 contenders starved (one wait at least half "
                "their time in the phase); fairness 0.72; holds p50 at most 1.02 ms"
            ),
            hazards.LOCK_WITNESS,
        ],
        [
            "-",
            "swarm.board-20261001T120200Z-00000000",
            "swarm.board",
            "visibility",
            "stale read",
            (
                "6 of 8 first stat polls stale (delay p50 at most 3.02 s, "
                "max at most 3.02 s); poller spread 4.0x"
            ),
            "reader r1 board b0 round 0: first try missed the new state",
        ],
        [
            "-",
            "swarm.board-20261001T120200Z-00000000",
            "swarm.board",
            "race",
            "stale read",
            "4 readers, poller spread 234.4x",
            "-",
        ],
    ]
    phases = [p for r in render_json(records)["records"] for p in r["phases"]]
    assert phases[0]["hazards"]["append"]["lost"] == 50
    assert "\nhazards\n" not in render_text([load("rate-10gbps")])


def test_hazard_section_leftovers_row() -> None:
    """A `leftovers` block gets its row after the phase's `lock_wait` row."""
    left = Leftovers(
        fallbacks=1,
        retries=0,
        silly_renamed=0,
        enotempty=0,
        witness="r0 exp/r0-0/f left after git worktree remove",
    )
    remove = make_phase([(0, 10**9, 0, 4)], name="remove").model_copy(
        update={"hazards": PhaseHazards(lock_wait=hazards.LOCK, leftovers=left)}
    )
    text = render_text([make_record(remove, scenario="swarm.checkout")])
    section = text.split("\nhazards\n")[1].splitlines()
    rows = [re.split(r"\s{2,}", line) for line in section]
    assert [row[2:4] for row in rows[1:]] == [
        ["remove", "lock wait"],
        ["remove", "leftovers"],
    ]
    assert rows[2][4:] == [
        "leftovers: fallbacks 1",
        "r0 exp/r0-0/f left after git worktree remove",
    ]


SECOND = 10**9
GIB = 2**30


def transport(sends: int, slots: float | None, backlog: float | None) -> TransportDelta:
    """One tcp transport that sent `sends` requests with these means per send."""
    return TransportDelta(
        proto="tcp",
        connects=0,
        sends=sends,
        recvs=sends,
        bad_xids=0,
        slots_mean=slots,
        backlog_mean=backlog,
        sending_mean=0.0,
        pending_mean=0.0,
        max_slots=16,
    )


def statfs(inodes_free: int, avail_bytes: int) -> Statfs:
    return Statfs(
        inodes_total=10**6,
        inodes_free=inodes_free,
        avail_bytes=avail_bytes,
        total_bytes=2**41,
    )


def nfs_mount(node: int, transports: list[TransportDelta] | None) -> MountState:
    """Node `node`'s NFS mount over a phase that created 1,000 files and used 16 MiB,
    with 12 state ops, 500 revalidations, and 1 silly rename."""
    return MountState(
        node=node,
        statfs_before=statfs(500_000, 2**40),
        statfs_after=statfs(499_000, 2**40 - 2**24),
        state_calls={
            "SEQUENCE": NfsCalls(
                ops=12,
                bytes_sent=0,
                bytes_recv=0,
                rtt_sum_ns=0,
                execute_sum_ns=0,
                errors=0,
            )
        },
        events={"inode_revalidate": 300, "dentry_revalidate": 200, "silly_rename": 1},
        transports=transports,
    )


def nfs_client(
    node: int,
    metadata_rpcs: int,
    depth: float,
    retrans: int = 1,
    data_depth: float = 0.1,
    data_retrans: int = 0,
    target: int | None = None,
) -> list[ClientCounters]:
    """Node `node`'s data and metadata counters on `target`, 100 data RPCs at
    `data_depth` with `data_retrans` retransmits, and `retrans` metadata
    retransmits."""
    return [
        ClientCounters(
            node=node,
            target=target,
            op_class="data",
            rpc_ops=100,
            rpc_retrans=data_retrans,
            rpc_depth_mean=data_depth,
        ),
        ClientCounters(
            node=node,
            target=target,
            op_class="metadata",
            rpc_ops=metadata_rpcs,
            rpc_retrans=retrans,
            rpc_depth_mean=depth,
        ),
    ]


CREATE = load_scenario("metadata.create").workload


def nfs_create(
    minute: int,
    files: int,
    client: list[ClientCounters],
    mounts: list[MountState],
    hosts: list[str],
    versions: list[str],
) -> RunRecord:
    """A `metadata.create` repeat on nfs4 /mnt/nfs, one rank per node of `hosts`,
    each creating `files` files, each node showing its `versions` of `nfs`."""
    phase = make_phase(
        [(n, SECOND, 0, files) for n in range(len(hosts))], name="create"
    )
    rpcs = sum(c.rpc_ops or 0 for c in client)
    update = {"client": client, "mount_state": mounts, "wire_per_op": rpcs / phase.ops}
    r = make_record(
        phase.model_copy(update=update),
        scenario="metadata.create",
        params={"files_per_rank": files},
        path="/mnt/nfs",
        fs_type="nfs4",
        started_at=T0 + timedelta(minutes=minute),
    )
    facts = [
        f.model_copy(
            update={"modules": {"nfs": ModuleIdentity(version=v, srcversion=None)}}
        )
        for f, v in zip(r.node_facts or [], versions)
    ]
    ranks = r.ranks.model_copy(update={"nodes": hosts, "node_hosts": hosts})
    return r.model_copy(
        update={"node_facts": facts, "ranks": ranks, "workload": CREATE}
    )


def local_create(mounts: list[MountState], nodes: list[NodeCounters]) -> RunRecord:
    """A `metadata.create` run on ext4 /mnt/local, one rank per mount, with two
    phases that read `mounts` and `nodes`."""
    phase = make_phase([(m.node, SECOND, 0, 10) for m in mounts], name="create")
    update = {"mount_state": mounts, "node_counters": nodes}
    r = make_record(
        phase.model_copy(update=update),
        phase.model_copy(update={**update, "name": "create-again"}),
        scenario="metadata.create",
        path="/mnt/local",
        started_at=T0 + timedelta(minutes=10),
    )
    return r.model_copy(update={"workload": CREATE})


def test_client_lines_in_answers() -> None:
    """Each target gets one client line, after its benchmark's answers, from the
    cell and phase whose repeats did the most ops by median, not from the 700-file
    cell, whose three repeats did more in sum: the summary's median `wire_per_op`
    of its two repeats, 56.1 and 56.3. The nfs4 hosts read two versions of `nfs`,
    and ext4 counts no RPC."""
    records = [
        nfs_create(
            0,
            1000,
            [*nfs_client(0, 56_000, 3.07), *nfs_client(1, 56_000, 2.0)],
            [
                nfs_mount(0, [transport(100, 2.9, 0.02), transport(100, 3.5, 0.0)]),
                nfs_mount(1, [transport(100, 1.5, 0.0)]),
            ],
            ["a", "b"],
            ["1.2.0", "1.2.0"],
        ),
        nfs_create(
            1,
            1000,
            [*nfs_client(0, 56_200, 2.0), *nfs_client(1, 56_200, 3.2, 2)],
            [
                nfs_mount(0, [transport(100, 1.5, 0.0)]),
                nfs_mount(1, [transport(100, 3.1, 0.03)]),
            ],
            ["c", "d"],
            ["1.2.0", "1.2.1"],
        ),
        *(
            nfs_create(
                minute,
                700,
                [*nfs_client(0, 900, 9.0), *nfs_client(1, 900, 9.0)],
                [nfs_mount(0, [transport(100, 9.0, 0.5)]), nfs_mount(1, None)],
                ["a", "b"],
                ["1.2.0", "1.2.0"],
            )
            for minute in (2, 3, 4)
        ),
        local_create(
            [MountState(node=0, statfs_before=statfs(9, 0), statfs_after=statfs(8, 0))],
            [],
        ),
    ]
    summary = build_summary(records)
    text = render_answers(summary, {f"r{i}.json": r for i, r in enumerate(records)})
    lines = text.splitlines()
    assert lines[2].startswith("  metadata.create: target nfs4:/mnt/nfs: ")
    assert lines[3:5] == [
        (
            "  metadata.create: client on ext4:/mnt/local at ranks 1 · phase create: "
            "wire ops per create not recorded on ext4; client drift none"
        ),
        (
            "  metadata.create: client on nfs4:/mnt/nfs at files_per_rank 1000 · ranks "
            "2 · phase create: 56.1 wire ops per create; client drift: nfs version "
            "1.2.0 on 3 hosts, 1.2.1 on 1 host"
        ),
    ]


def test_unread_client_counts_read_unread() -> None:
    """The client line gives the summary's median `wire_per_op` and derives no
    depth or retransmit count, so a metadata depth that went unread never reads
    0.00 there. The causes table prints the record's counts per node: `?` for that
    depth, for both depths and the retransmits of a repeat whose counters were not
    read, and the retransmits of both classes, 3, where both were read."""
    mounts = [nfs_mount(0, [transport(100, 2.9, 0.02)])]
    data, md = nfs_client(0, 56_000, 3.07, data_depth=9.0, data_retrans=2)
    client = [data, md.model_copy(update={"rpc_depth_mean": None})]
    read = nfs_create(0, 1000, client, mounts, ["a"], ["1.2.0"])
    unread = nfs_create(1, 1000, [ClientCounters(node=0)], mounts, ["b"], ["1.2.0"])
    phase = unread.phases[0].model_copy(update={"wire_per_op": None})
    records = [read, unread.model_copy(update={"phases": [phase]})]
    text = render_answers(
        build_summary(records), {f"r{i}.json": r for i, r in enumerate(records)}
    )
    assert [line for line in text.splitlines() if " client on " in line] == [
        (
            "  metadata.create: client on nfs4:/mnt/nfs at ranks 1 · phase create: 56.1 "
            "wire ops per create; client drift none"
        )
    ]
    rows = [line for line in collapsed(*records) if line.endswith(" MiB -")]
    assert rows == [
        (
            "- metadata.create-20261001T120000Z-00000000 create 0 /mnt/nfs "
            "56.1 ? 9.00 2.9 0.02 3 12 500 1 -1,000 -16 MiB -"
        ),
        (
            "- metadata.create-20261001T120100Z-00000000 create 0 /mnt/nfs "
            "- ? ? 2.9 0.02 ? 12 500 1 -1,000 -16 MiB -"
        ),
    ]


def test_client_causes_fallen_counters_read_unknown() -> None:
    """A node whose per-op counters fell between the readings, as after a remount,
    is still a node of the NFS mount: its depths, retransmits, and state ops read
    `?`, with the reason under the table, while the transports and events it
    read keep their values, and the phase has no `wire_per_op`."""
    fell = nfs_mount(1, [transport(100, 1.5, 0.0)]).model_copy(
        update={
            "state_calls": None,
            "unread": {"state_calls": "counter fell between readings"},
        }
    )
    record = nfs_create(
        0,
        1000,
        [*nfs_client(0, 56_000, 3.07), ClientCounters(node=1)],
        [nfs_mount(0, [transport(100, 2.9, 0.02)]), fell],
        ["a", "b"],
        ["1.2.0", "1.2.0"],
    )
    phase = record.phases[0].model_copy(update={"wire_per_op": None})
    record = record.model_copy(update={"phases": [phase]})
    lines = collapsed(record)
    assert [line for line in lines if line.endswith(" MiB -") or "unread:" in line] == [
        "- create 0 /mnt/nfs - 3.07 0.10 2.9 0.02 1 12 500 1 -1,000 -16 MiB -",
        "- create 1 /mnt/nfs - ? ? 1.5 0.00 ? ? 500 1 -1,000 -16 MiB -",
        "unread: - create node 1 state_calls: counter fell between readings",
    ]


def test_client_line_skips_a_contended_pass() -> None:
    """A victim's `contended` pass, whose counters also hold the neighbor's RPCs,
    gives no client line however many ops it did, so the line reads the quiet
    pass, where no transport could be compared and the client sent 0.002 RPCs
    per op, which keeps two significant digits. The record names no `workload`,
    so the line counts per op. Its causes row shows no wire ops per op."""
    unread = {"transports": "transport count changed from 2 to 1"}
    mount = nfs_mount(0, None).model_copy(update={"unread": unread})
    passes: list[tuple[Pass, int, float | None]] = [
        ("quiet_pre", 100_000, 200 / 100_000),
        ("contended", 1_000_000, None),
    ]
    phases = [
        make_phase(
            [(0, SECOND, 0, files)], name="create", role="victim", pass_=pass_
        ).model_copy(
            update={
                "client": nfs_client(0, 100, 1.0),
                "mount_state": [mount],
                "wire_per_op": wire,
            }
        )
        for pass_, files, wire in passes
    ]
    record = make_record(
        *phases, scenario="metadata.create", path="/mnt/nfs", fs_type="nfs4"
    )
    text = render_answers(build_summary([record]), {"r.json": record})
    assert [line for line in text.splitlines() if " client on " in line] == [
        (
            "  metadata.create: client on nfs4:/mnt/nfs at ranks 1 · phase create: 0.002 "
            "wire ops per op; client drift none"
        )
    ]
    rows = [line for line in collapsed(record) if line.endswith(" MiB -")]
    assert rows == [
        (
            "- create victim quiet_pre 0 /mnt/nfs 0.002 1.00 0.10 ? ? 1 12 500 1 "
            "-1,000 -16 MiB -"
        ),
        (
            "- create victim contended 0 /mnt/nfs - 1.00 0.10 ? ? 1 12 500 1 -1,000 "
            "-16 MiB -"
        ),
    ]


def test_client_lines_per_benchmark() -> None:
    """Each benchmark's client line reads only its own cells, and a benchmark whose
    records hold no mount state gets none. The `metadata.stat` record names no
    `workload`, so its line counts per op."""
    create = local_create(
        [MountState(node=0, statfs_before=statfs(9, 0), statfs_after=statfs(8, 0))],
        [],
    )
    stat = make_record(
        make_phase([(0, SECOND, 0, 10)], name="stat").model_copy(
            update={"mount_state": [MountState(node=0)]}
        ),
        scenario="metadata.stat",
        path="/mnt/xfs",
        fs_type="xfs",
        started_at=T0 + timedelta(minutes=20),
    )
    write = make_record(
        make_phase([(0, SECOND, 10**6, 10)]), started_at=T0 + timedelta(minutes=30)
    )
    records = [create, stat, write]
    text = render_answers(
        build_summary(records), {f"r{i}.json": r for i, r in enumerate(records)}
    )
    assert [line for line in text.splitlines() if " client on " in line] == [
        (
            "  metadata.create: client on ext4:/mnt/local at ranks 1 · phase create: "
            "wire ops per create not recorded on ext4; client drift none"
        ),
        (
            "  metadata.stat: client on xfs:/mnt/xfs at ranks 1 · phase stat: wire ops "
            "per op not recorded on xfs; client drift none"
        ),
    ]


@pytest.mark.parametrize("order", [1, -1], ids=["sorted", "reversed"])
def test_client_line_reads_the_all_cell_of_directions(
    order: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A phase with directions gives one line, from its `all` cell, whose
    `wire_per_op` its direction cells lack, in whichever order the run lists its
    cells. One `fio.job` op is one IO request."""

    def listed(summary: Summary, records: Mapping[str, RunRecord]) -> list[ExplorerRun]:
        runs = build_explorer(summary, records)
        return [r.model_copy(update={"cells": r.cells[::order]}) for r in runs]

    monkeypatch.setattr(prism_bench.report, "build_explorer", listed)
    record = load("fio-mixed")
    update = {
        "client": nfs_client(0, 150_000, 2.0),
        "mount_state": [nfs_mount(0, [transport(100, 2.9, 0.02)])],
        "wire_per_op": 1.2,
    }
    record = record.model_copy(
        update={
            "phases": [record.phases[0].model_copy(update=update)],
            "workload": load_scenario("fio.job").workload,
        }
    )
    text = render_answers(build_summary([record]), {"r.json": record})
    assert [line for line in text.splitlines() if " client on " in line] == [
        (
            "  fio.job: client on ext4:/mnt/fixture at ranks 1 · phase "
            "read-and-write-80: 1.2 wire ops per IO request; client drift none"
        )
    ]


@pytest.mark.parametrize(
    ("scenario", "phase", "op"),
    [
        ("agent.session", "steady", "step"),
        ("data.read", "list", "entry"),
        ("swarm.eventlog", "sync", "flush"),
    ],
)
def test_client_line_names_the_op(scenario: str, phase: str, op: str) -> None:
    """The client line counts wire ops per op of the phase, in the words of its
    op rate unit."""
    record = make_record(
        make_phase([(0, SECOND, 0, 10)], name=phase).model_copy(
            update={"mount_state": [MountState(node=0)]}
        ),
        scenario=scenario,
        path="/mnt/xfs",
        fs_type="xfs",
    )
    record = record.model_copy(update={"workload": load_scenario(scenario).workload})
    text = render_answers(build_summary([record]), {"r.json": record})
    assert [line for line in text.splitlines() if " client on " in line] == [
        (
            f"  {scenario}: client on xfs:/mnt/xfs at ranks 1 · phase {phase}: wire "
            f"ops per {op} not recorded on xfs; client drift none"
        )
    ]


def test_client_line_needs_mount_state_in_every_repeat() -> None:
    """A cell with a repeat written without mount state gets no client line."""
    mounts = [nfs_mount(0, [transport(100, 2.9, 0.02)])]
    client = nfs_client(0, 56_000, 3.07)
    new = nfs_create(0, 1000, client, mounts, ["a"], ["1.2.0"])
    old = nfs_create(1, 1000, client, mounts, ["b"], ["1.2.0"])
    phase = old.phases[0].model_copy(update={"mount_state": None})
    records = [new, old.model_copy(update={"phases": [phase]})]
    text = render_answers(
        build_summary(records), {f"r{i}.json": r for i, r in enumerate(records)}
    )
    assert [line for line in text.splitlines() if " client on " in line] == []


def memory(limit: int | None, ns_root: bool) -> CgroupMemory:
    """The node reader's cgroup with `memory.max` `limit`, None for `max`."""
    return CgroupMemory(
        cgroup="0::/job",
        cgroup_ns_root=ns_root,
        memory_max_bytes=limit,
        memory_current_before_bytes=GIB,
        memory_current_after_bytes=GIB,
        memory_peak_bytes=None,
        memory_events={},
    )


def node_counters(
    node: int, cgroup: CgroupMemory | None, **unread: str
) -> NodeCounters:
    return NodeCounters(
        node=node,
        cpu_busy_pct=None,
        net=None,
        mem_used_bytes=None,
        memory_cgroup=cgroup,
        unread=unread,
    )


def test_client_causes_table_names_each_target() -> None:
    """A job with a target list gets a row per target on a node, each with its own
    path and the counters of its own mount, where of two transports without a
    backlog the one with more slots per send counts. The phase gives a reason
    that both mounts share once."""
    client = [
        *nfs_client(0, 1000, 3.0, target=0),
        *nfs_client(0, 1000, 1.0, retrans=4, target=1),
    ]
    unread = {"events": "counter fell between readings"}
    transports = [
        [transport(100, 2.9, 0.02)],
        [transport(100, 1.5, 0.0), transport(100, 3.5, 0.0)],
    ]
    mounts = [
        nfs_mount(0, ts).model_copy(
            update={"target": i, "events": None, "unread": unread}
        )
        for i, ts in enumerate(transports)
    ]
    record = nfs_create(0, 1000, client, mounts, ["a"], ["1.2.0"])
    second = record.target.model_copy(update={"path": "/mnt/nfs2"})
    record = record.model_copy(update={"targets": [record.target, second]})
    lines = collapsed(record)
    assert [line for line in lines if line.startswith(("- create 0 /", "unread"))] == [
        "- create 0 /mnt/nfs 2.2 3.00 0.10 2.9 0.02 1 12 ? ? -1,000 -16 MiB -",
        "- create 0 /mnt/nfs2 2.2 1.00 0.10 3.5 0.00 4 12 ? ? -1,000 -16 MiB -",
        "unread: - create node 0 events: counter fell between readings",
    ]


def test_client_causes_table() -> None:
    """A row per node and mount of each phase with mount state: on NFS its wire ops
    per op, depths, busiest transport, retransmits, state ops, revalidations, and
    silly renames, `-` off NFS, then its inode and space rises, each signed, and
    its cgroup's `memory.max`. The retransmits count both op classes. A missing
    source reads `?` when a reason says why, which a line under the table gives
    with the row's job and phase, and `-` when it does not apply. The JSON report
    copies each phase's `wire_per_op`."""
    nfs = nfs_create(
        0,
        1000,
        [
            *nfs_client(0, 1000, 3.0, data_retrans=2),
            *nfs_client(1, 1000, 2.0),
            *nfs_client(2, 1000, 1.0),
        ],
        [
            nfs_mount(0, [transport(100, 2.9, 0.02), transport(100, 3.5, 0.0)]),
            nfs_mount(1, None).model_copy(
                update={
                    "events": None,
                    "unread": {
                        "events": "counter fell between readings",
                        "transports": "transport count changed from 2 to 1",
                    },
                }
            ),
            nfs_mount(2, [transport(0, None, None)]),
        ],
        ["a", "b", "c"],
        ["1.2.0"] * 3,
    )
    nodes = [
        node_counters(0, memory(16 * GIB, False)),
        node_counters(1, memory(None, True)),
        node_counters(2, memory(None, False)),
    ]
    phase = nfs.phases[0].model_copy(update={"node_counters": nodes})
    nfs = nfs.model_copy(update={"phases": [phase]})
    local = local_create(
        [
            MountState(
                node=0, statfs_before=statfs(9, 2**20), statfs_after=statfs(8, 0)
            ),
            MountState(
                node=1, unread={"statfs": "statvfs of /mnt/local raised ESTALE"}
            ),
            MountState(
                node=2, statfs_before=statfs(8, 0), statfs_after=statfs(9, 2**20)
            ),
        ],
        [
            node_counters(
                0, None, memory_cgroup="no cgroup v2 line in /proc/self/cgroup"
            )
        ],
    ).model_copy(update={"job_id": "j1"})
    lines = collapsed(nfs, local)
    start = lines.index(
        "client causes per phase: read before and after each phase, not inside it"
    )
    assert lines[start + 1 :] == [
        (
            "job_id phase node target wire/op md depth data depth slots/send "
            "backlog/send retrans state ops revalidations silly renames inodes free "
            "avail memory.max"
        ),
        "- create 0 /mnt/nfs 1.1 3.00 0.10 2.9 0.02 3 12 500 1 -1,000 -16 MiB 16 GiB",
        (
            "- create 1 /mnt/nfs 1.1 2.00 0.10 ? ? 1 12 ? ? -1,000 -16 MiB max "
            "(namespace root: a limit above it is not visible)"
        ),
        "- create 2 /mnt/nfs 1.1 1.00 0.10 - - 1 12 500 1 -1,000 -16 MiB max",
        "j1 create 0 /mnt/local - - - - - - - - - -1 -1 MiB ?",
        "j1 create 1 /mnt/local - - - - - - - - - ? ? -",
        "j1 create 2 /mnt/local - - - - - - - - - +1 +1 MiB -",
        "j1 create-again 0 /mnt/local - - - - - - - - - -1 -1 MiB ?",
        "j1 create-again 1 /mnt/local - - - - - - - - - ? ? -",
        "j1 create-again 2 /mnt/local - - - - - - - - - +1 +1 MiB -",
        "unread: - create node 1 events: counter fell between readings",
        "unread: - create node 1 transports: transport count changed from 2 to 1",
        "unread: j1 create node 1 statfs: statvfs of /mnt/local raised ESTALE",
        "unread: j1 create node 0 memory_cgroup: no cgroup v2 line in /proc/self/cgroup",
        "unread: j1 create-again node 1 statfs: statvfs of /mnt/local raised ESTALE",
        (
            "unread: j1 create-again node 0 memory_cgroup: no cgroup v2 line in "
            "/proc/self/cgroup"
        ),
    ]
    assert render_json([nfs])["records"][0]["phases"][0]["wire_per_op"] == 1.1


def test_client_causes_failed_phase() -> None:
    """A failed record's `failed_phase` gives a row per mount, whose phase reads
    `<name> (failed)` and whose wire ops per op read `-`, since the phase has no op
    count, and its unread reasons name it the same way."""
    record = nfs_create(0, 1000, [], [], ["a"], ["1.2.0"])
    mount = nfs_mount(0, None).model_copy(
        update={"unread": {"transports": "transport count changed from 2 to 1"}}
    )
    failed = record.model_copy(
        update={
            "status": "failed",
            "error": ErrorInfo(kind=ErrorKind.IO_ERROR, message="ENOSPC", rank=0),
            "phases": [],
            "failed_phase": FailedPhase(
                name="create",
                client=nfs_client(0, 1000, 3.0),
                node_counters=[node_counters(0, memory(16 * GIB, False))],
                mount_state=[mount],
            ),
        }
    )
    lines = collapsed(failed)
    start = lines.index(
        "client causes per phase: read before and after each phase, not inside it"
    )
    assert lines[start + 2 :] == [
        "- create (failed) 0 /mnt/nfs - 3.00 0.10 ? ? 1 12 500 1 -1,000 -16 MiB 16 GiB",
        (
            "unread: - create (failed) node 0 transports: transport count changed "
            "from 2 to 1"
        ),
    ]


def _node_report_record(nodes: int, *, kind: SpanKind = SpanKind.MEASURED) -> RunRecord:
    """Return a create record with distinct node rates, client and node counters,
    and mount state."""
    phase = make_phase(
        [(n, SECOND, 0, (n + 8) % nodes + 1) for n in range(nodes)],
        name="create",
        kind=kind,
    )
    mounts = [
        nfs_mount(n, None).model_copy(
            update={"unread": {"transports": "transport count changed from 2 to 1"}}
        )
        if n in (24, 39)
        else nfs_mount(n, None)
        for n in reversed(range(nodes))
    ]
    phase = phase.model_copy(
        update={
            "client": [c for n in range(nodes) for c in nfs_client(n, 100, 1.0)],
            "mount_state": mounts,
            "node_counters": [
                node_counters(n, memory(16 * GIB, False)) for n in range(nodes)
            ],
        }
    )
    return make_record(
        phase, scenario="metadata.create", job_id="j1", path="/mnt/nfs", fs_type="nfs4"
    )


def _report_table_rows(output: str, title: str) -> list[str]:
    """Return the named table's rows with runs of whitespace collapsed."""
    table = next(part for part in output.split("\n\n") if part.startswith(title))
    return [" ".join(line.split()) for line in table.splitlines()[2:]]


@pytest.mark.parametrize(
    (
        "nodes",
        "args",
        "written",
        "node_order",
        "cause_order",
        "node_notes",
        "cause_notes",
    ),
    [
        pytest.param(
            32,
            [],
            [],
            list(range(32)),
            list(range(31, -1, -1)),
            [],
            [
                (
                    "unread: j1 create node 24 transports: "
                    "transport count changed from 2 to 1"
                )
            ],
            id="at-cap",
        ),
        pytest.param(
            40,
            [],
            [],
            [*range(32, 40), *range(24)],
            [*range(32, 40), *range(24)],
            [
                (
                    "left out: j1 create: 8 of 40 nodes; the 32 slowest are shown, "
                    "and prism report --out DIR writes every node's bytes and rate "
                    "to DIR/csv/nodes.csv"
                )
            ],
            [
                (
                    "unread: j1 create node 39 transports: "
                    "transport count changed from 2 to 1"
                ),
                (
                    "left out: j1 create: 8 of 40 nodes; the 32 slowest are shown, and "
                    "each record's phases[].mount_state and phases[].node_counters "
                    "hold every node"
                ),
            ],
            id="without-out",
        ),
        pytest.param(
            40,
            ["--out", "report"],
            ["report/csv/nodes.csv"],
            [*range(32, 40), *range(24)],
            [*range(32, 40), *range(24)],
            [
                (
                    "left out: j1 create: 8 of 40 nodes; the 32 slowest are shown, "
                    "and report/csv/nodes.csv has every node's bytes and rate"
                )
            ],
            [
                (
                    "unread: j1 create node 39 transports: "
                    "transport count changed from 2 to 1"
                ),
                (
                    "left out: j1 create: 8 of 40 nodes; the 32 slowest are shown, and "
                    "each record's phases[].mount_state and phases[].node_counters "
                    "hold every node"
                ),
            ],
            id="with-out",
        ),
    ],
)
def test_report_caps_node_and_cause_rows(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    nodes: int,
    args: list[str],
    written: list[str],
    node_order: list[int],
    cause_order: list[int],
    node_notes: list[str],
    cause_notes: list[str],
) -> None:
    """A 40-node phase shows the 32 slowest nodes with their counters and
    causes. Both tables keep their original order for 32 nodes."""
    record = _node_report_record(nodes)
    path = tmp_path / "record.json"
    path.write_text(record.model_dump_json())
    monkeypatch.chdir(tmp_path)
    assert main(["report", str(path), *args]) == 0
    output = capsys.readouterr().out
    node_rows = _report_table_rows(output, "per node:")
    causes = _report_table_rows(output, "client causes per phase:")
    for filename in written:
        assert (tmp_path / filename).is_file()
    slots = {24: "? ?", 39: "? ?"}
    expected_nodes = [
        row
        for n in node_order
        for row in (f"j1 create {n} 0 0.00 GB/s", "data - 0 - -", "metadata - 1 - -")
    ]
    expected_causes = [
        f"j1 create {n} /mnt/nfs - 1.00 0.10 "
        f"{slots.get(n, '- -')} 1 12 500 1 -1,000 -16 MiB 16 GiB"
        for n in cause_order
    ]
    assert node_rows == expected_nodes + node_notes
    assert causes == expected_causes + cause_notes


def _create_with_counters(ops: list[int]) -> RunRecord:
    """Return a create record whose node n runs ops[n] ops, with counters and
    mount state for nodes 0 to 39. The mount state of nodes 24 and 39 and the
    node counters of nodes 30 and 35 are unread."""
    phase = make_phase(
        [(n, SECOND, 0, work) for n, work in enumerate(ops)], name="create"
    )
    mounts = [nfs_mount(n, None) for n in range(40)]
    for n in (24, 39):
        mounts[n] = mounts[n].model_copy(
            update={"unread": {"transports": "transport count changed from 2 to 1"}}
        )
    counters = [node_counters(n, memory(16 * GIB, False)) for n in range(40)]
    for n in (30, 35):
        counters[n] = node_counters(n, None, memory_max="cgroup gone")
    phase = phase.model_copy(
        update={
            "client": [c for n in range(40) for c in nfs_client(n, 100, 1.0)],
            "mount_state": mounts[::-1],
            "node_counters": counters,
        }
    )
    return make_record(
        phase, scenario="metadata.create", job_id="j1", path="/mnt/nfs", fs_type="nfs4"
    )


def test_report_names_counters_for_capped_causes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Both tables show the 32 slowest of 40 nodes. Only nodes 39 and 35 give
    unread lines, and the causes table points to mount_state and node_counters."""
    record = _create_with_counters([(n + 8) % 40 + 1 for n in range(40)])
    path = tmp_path / "record.json"
    path.write_text(record.model_dump_json())
    assert main(["report", str(path)]) == 0
    output = capsys.readouterr().out
    nodes = _report_table_rows(output, "per node:")
    causes = _report_table_rows(output, "client causes per phase:")
    shown_nodes = [int(row.split()[2]) for row in nodes if row.startswith("j1 create ")]
    assert shown_nodes == [*range(32, 40), *range(24)]
    assert [int(row.split()[2]) for row in causes[:32]] == [*range(32, 40), *range(24)]
    assert nodes[-1] == (
        "left out: j1 create: 8 of 40 nodes; the 32 slowest are shown, "
        "and prism report --out DIR writes every node's bytes and rate "
        "to DIR/csv/nodes.csv"
    )
    assert causes[32:] == [
        "unread: j1 create node 39 transports: transport count changed from 2 to 1",
        "unread: j1 create node 35 memory_max: cgroup gone",
        (
            "left out: j1 create: 8 of 40 nodes; the 32 slowest are shown, and "
            "each record's phases[].mount_state and phases[].node_counters "
            "hold every node"
        ),
    ]


@pytest.mark.parametrize(
    ("ops", "node_order", "shown"),
    [
        pytest.param([1] * 40, list(range(32)), "the 32 slowest", id="equal-rates"),
        pytest.param(
            [100 - n for n in range(20)],
            [*range(19, -1, -1), *range(20, 32)],
            "the 20 slowest and 12 nodes without a rate",
            id="nodes-without-ranks",
        ),
    ],
)
def test_report_orders_capped_nodes_and_causes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    ops: list[int],
    node_order: list[int],
    shown: str,
) -> None:
    """Both tables show 32 of 40 nodes. Ties go by node number, and 20 nodes with
    ranks come before nodes without ranks. Each left-out line names the nodes it
    shows, the 20 slowest and 12 nodes without a rate when only 20 nodes ran ranks."""
    record = _create_with_counters(ops)
    path = tmp_path / "record.json"
    path.write_text(record.model_dump_json())
    assert main(["report", str(path)]) == 0
    output = capsys.readouterr().out
    nodes = _report_table_rows(output, "per node:")
    causes = _report_table_rows(output, "client causes per phase:")
    shown_nodes = [int(row.split()[2]) for row in nodes if row.startswith("j1 create ")]
    assert shown_nodes == node_order
    assert [int(row.split()[2]) for row in causes[:32]] == node_order
    assert nodes[-1] == (
        f"left out: j1 create: 8 of 40 nodes; {shown} are shown, "
        "and prism report --out DIR writes every node's bytes and rate "
        "to DIR/csv/nodes.csv"
    )
    assert causes[32:] == [
        "unread: j1 create node 24 transports: transport count changed from 2 to 1",
        "unread: j1 create node 30 memory_max: cgroup gone",
        (
            f"left out: j1 create: 8 of 40 nodes; {shown} are shown, and "
            "each record's phases[].mount_state and phases[].node_counters "
            "hold every node"
        ),
    ]


def test_report_counts_capped_nodes_without_a_rate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The per node table counts node 40 as the 1 slowest beside 31 nodes
    without a rate. The client causes table counts 32 nodes without a rate
    because none of its nodes has a rate."""
    record = _create_with_counters([1] * 40)
    phase = record.phases[0]
    per_rank = [rank.model_copy(update={"node": 40}) for rank in phase.per_rank]
    phase = phase.model_copy(update={"per_rank": per_rank})
    record = record.model_copy(update={"phases": [phase]})
    path = tmp_path / "record.json"
    path.write_text(record.model_dump_json())
    assert main(["report", str(path)]) == 0
    output = capsys.readouterr().out
    nodes = _report_table_rows(output, "per node:")
    causes = _report_table_rows(output, "client causes per phase:")
    assert nodes[-1] == (
        "left out: j1 create: 9 of 41 nodes; the 1 slowest and 31 nodes without "
        "a rate are shown, and prism report --out DIR writes every node's bytes "
        "and rate to DIR/csv/nodes.csv"
    )
    assert causes[-1] == (
        "left out: j1 create: 8 of 40 nodes; 32 nodes without a rate are shown, "
        "and each record's phases[].mount_state and phases[].node_counters "
        "hold every node"
    )


def test_report_points_to_per_rank_for_capped_anchor(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The plan job's capped phase points to csv/nodes.csv, which holds its 40
    rows and none of the anchor run's, and the anchor run's capped phase points
    to per_rank."""
    plan = tmp_path / "plan.yaml"
    plan.write_text(
        "schema: prism.plan/v1\n"
        "name: t\n"
        "intent: t\n"
        "targets: {fs: /mnt/fs}\n"
        "jobs:\n"
        "  - {name: s, scenario: selftest.sleep, target: fs, params: {ops: 10}, "
        "ranks: 40}\n"
        "anchor: {scenario: selftest.sleep, target: fs, params: {ops: 10}, ranks: 40}\n"
    )
    anchor, job = "8e2b2db3dfbc", "331d85b4402d"
    paths = []
    for minute, job_id in enumerate((anchor, job)):
        started = T0 + timedelta(minutes=minute)
        phase = make_phase(
            [(n, SECOND, 0, n + 1) for n in range(40)], name="sleep", started_at=started
        )
        record = make_record(
            phase,
            scenario="selftest.sleep",
            params={"ops": 10},
            started_at=started,
            job_id=job_id,
            path="/mnt/fs",
        )
        path = tmp_path / f"{job_id}.json"
        path.write_text(record.model_dump_json())
        paths.append(str(path))
    out = tmp_path / "report"
    assert main(["report", "--plan", str(plan), "--out", str(out), *paths]) == 5
    csv_path = out / "csv/nodes.csv"
    with csv_path.open(newline="") as f:
        assert [row["run_id"] for row in csv.DictReader(f)] == [
            "selftest.sleep-20261001T120100Z-00000000"
        ] * 40
    rows = _report_table_rows(capsys.readouterr().out, "per node:")
    assert rows[-2:] == [
        (
            f"left out: {anchor} sleep: 8 of 40 nodes; the 32 slowest are shown, "
            "and each record's phases[].per_rank holds every node"
        ),
        (
            f"left out: {job} sleep: 8 of 40 nodes; the 32 slowest are shown, "
            f"and {out}/csv/nodes.csv has every node's bytes and rate"
        ),
    ]


def test_report_points_to_per_rank_for_capped_warmup(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The warm phase shows 32 of 40 nodes, first 32 to 39 and then 0 to 23. With
    --out, the last two lines point warm to per_rank and create to csv/nodes.csv."""
    record = _node_report_record(40)
    (create,) = record.phases
    (warm,) = _node_report_record(40, kind=SpanKind.WARMUP).phases
    warm = warm.model_copy(update={"name": "warm"})
    record = record.model_copy(update={"phases": [warm, create]})
    path = tmp_path / "record.json"
    path.write_text(record.model_dump_json())
    out = tmp_path / "report"
    assert main(["report", str(path), "--out", str(out)]) == 0
    rows = _report_table_rows(capsys.readouterr().out, "per node:")
    warm_nodes = [int(row.split()[2]) for row in rows if row.startswith("j1 warm ")]
    assert warm_nodes == [*range(32, 40), *range(24)]
    assert rows[-2:] == [
        (
            "left out: j1 warm: 8 of 40 nodes; the 32 slowest are shown, "
            "and each record's phases[].per_rank holds every node"
        ),
        (
            "left out: j1 create: 8 of 40 nodes; the 32 slowest are shown, "
            f"and {out}/csv/nodes.csv has every node's bytes and rate"
        ),
    ]


@pytest.mark.parametrize(
    ("nodes", "order", "notes"),
    [
        (
            32,
            range(31, -1, -1),
            [
                (
                    "unread: j1 create (failed) node 24 transports: "
                    "transport count changed from 2 to 1"
                )
            ],
        ),
        (
            40,
            range(32),
            [
                (
                    "unread: j1 create (failed) node 24 transports: "
                    "transport count changed from 2 to 1"
                ),
                (
                    "left out: j1 create (failed): 8 of 40 nodes; "
                    "the 32 lowest-numbered are shown, and each record's "
                    "failed_phase.mount_state and failed_phase.node_counters "
                    "hold every node"
                ),
            ],
        ),
    ],
)
def test_report_caps_failed_phase_causes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    nodes: int,
    order: range,
    notes: list[str],
) -> None:
    """A failed phase with 40 nodes shows the 32 lowest-numbered nodes and
    their unread lines. A failed phase with 32 nodes keeps its mount order."""
    record = _node_report_record(nodes)
    (phase,) = record.phases
    failed = record.model_copy(
        update={
            "status": "failed",
            "error": ErrorInfo(kind=ErrorKind.IO_ERROR, message="ENOSPC", rank=0),
            "phases": [],
            "failed_phase": FailedPhase(
                name="create",
                client=phase.client or [],
                node_counters=phase.node_counters or [],
                mount_state=phase.mount_state or [],
            ),
        }
    )
    path = tmp_path / "failed.json"
    path.write_text(failed.model_dump_json())
    assert main(["report", str(path)]) == 0
    causes = _report_table_rows(capsys.readouterr().out, "client causes per phase:")
    slots = {24: "? ?"}
    expected = [
        f"j1 create (failed) {n} /mnt/nfs - 1.00 0.10 "
        f"{slots.get(n, '- -')} 1 12 500 1 -1,000 -16 MiB 16 GiB"
        for n in order
    ]
    assert causes == expected + notes


@pytest.mark.parametrize(("wire", "cell"), [(1.0, "1.0"), (0.95, "0.95")])
def test_wire_per_op_cell_keeps_one_decimal_from_1(wire: float, cell: str) -> None:
    """Wire ops per op read with one decimal from 1 and with two significant
    digits below it."""
    record = nfs_create(
        0, 1000, nfs_client(0, 1000, 1.0), [nfs_mount(0, None)], ["a"], ["1.2.0"]
    )
    phase = record.phases[0].model_copy(update={"wire_per_op": wire})
    record = record.model_copy(update={"phases": [phase]})
    rows = [
        line for line in collapsed(record) if line.startswith("- create 0 /mnt/nfs ")
    ]
    assert [row.split()[4] for row in rows] == [cell]


def test_json_holds_agent_cost() -> None:
    """`prism report --json` holds the summary's `agent_cost` rows."""
    runs = Runs()
    found = runs.shared(1) + runs.local(1)
    doc = render_json([r for r, _ in found], summary=agent_summary(found))
    assert [
        (c["shared_label"], c["local_label"], c["state"], c["cost_p50_ns"])
        for c in doc["agent_cost"]
    ] == [("nfs4:/mnt/shared", "xfs:/tmp", "paired", 18_280_000)]


def loop_report(
    planes: bool = True, labels: Mapping[str, str] | None = None
) -> tuple[Summary, list[RunRecord]]:
    """The summary of research-loop.yaml, its criteria without their planes
    unless `planes`, over BASE records of each job's scenario, one append lost
    in each `record` repeat, and no `workspace` record on `fs`, and the records.
    `labels` renames targets as `--label` does."""
    plan = load_plan(LOOP)
    if not planes:
        criteria = [c.model_copy(update={"plane": None}) for c in plan.criteria]
        plan = plan.model_copy(update={"criteria": criteria})
    phases = {c.job: c.phase for c in plan.criteria}
    records = []
    for p in expand(plan, require_paths=False):
        if (p.job, p.target) == ("workspace", "fs"):
            continue
        latency = {"p99_ns": 10**6, "max_ns": 10**9}
        hazards = append_hazards(1) if p.job == "record" else None
        r = plan_record(
            p.spec.job_id, name=phases[p.job], latency=latency, hazards=hazards
        )
        r = ran_job(r, p.spec)
        if p.target == "local":
            r = r.model_copy(update={"ranks": r.ranks.model_copy(update=HOST_B)})
        records.append(r)
    verdict = evaluate(plan, records)
    return build_summary(records, plan, verdict, labels=labels), records


def test_loop_answer() -> None:
    """A plan whose criteria name planes ends the answers with the loop answer:
    the plan verdict, then every result by plane in plane order, a result on a
    job's records under the plane of the job's criteria, the results that name
    none last. A requirement names its job's scenario, also when the job has no
    record on its own target, and a ratio names its baseline. Without planes the answers
    are the same but the loop answer."""
    summary, records = loop_report()
    text = render_answers(summary, {f"{r.run_id}.json": r for r in records})
    note = (
        "every requirement must hold; no time is summed across planes; each "
        "requirement was measured by its own job, so contention between planes "
        "was not measured"
    )
    block = [
        f"loop answer: fail ({note})",
        (
            "plane         requirement                                             "
            "cell  observed  verdict"
        ),
        (
            "workspace     agent.session steady latency.p99_ns <= 1.50x to local   "
            "-     -         inconclusive (missing record)"
        ),
        (
            "workspace     agent.session records                                   "
            "-     -         inconclusive (missing record)"
        ),
        (
            "environment   workflow.python_import import latency.p99_ns <= 2.00 s  "
            "-     1.00 ms   pass"
        ),
        (
            "record        coord.append append latency.p99_ns <= 10.0 ms           "
            "-     1.00 ms   pass"
        ),
        (
            "record        coord.append append hazards.append.lost <= 0 count      "
            "-     1 count   fail"
        ),
        (
            "record        swarm.eventlog append latency.p99_ns <= 10.0 ms         "
            "-     1.00 ms   pass"
        ),
        (
            "coordination  swarm.board visibility latency.p99_ns <= 1.00 s         "
            "-     1.00 ms   pass"
        ),
        (
            "artifact      swarm.publish evaluate latency.max_ns <= 10.0 s         "
            "-     1.00 s    pass"
        ),
        (
            "lifecycle     workflow.copy_tree copy latency.max_ns <= 60.0 s        "
            "-     1.00 s    pass"
        ),
    ]
    assert text.endswith("\n\n" + "\n".join(block) + "\n\n")
    summary, records = loop_report(planes=False)
    plain = render_answers(summary, {f"{r.run_id}.json": r for r in records})
    assert plain == text.removesuffix("\n".join(block) + "\n\n")


def test_loop_answer_of_renamed_targets() -> None:
    """Under `--label` a ratio names its baseline by its label, as the criteria
    table does."""
    summary, _ = loop_report(labels={"fs": "shared", "local": "nvme"})
    assert [r.requirement for r in loop_sheet(summary)][:4] == [
        "agent.session steady latency.p99_ns <= 1.50x to nvme",
        "agent.session records",
        "workflow.python_import import latency.p99_ns <= 2.00 s",
        "coord.append append latency.p99_ns <= 10.0 ms",
    ]


def test_loop_plane_of_a_records_result() -> None:
    """A result on a job's records takes the plane of the job's criteria only
    when they all name one."""
    summary, _ = loop_report()
    criterion, records = [c for c in summary.criteria if c.job == "workspace"]
    other = criterion.model_copy(update={"plane": "environment"})
    update = {"criteria": [criterion, other, records]}
    found = loop_sheet(summary.model_copy(update=update))
    assert [(r.plane, r.result.metric) for r in found] == [
        ("workspace", "latency.p99_ns"),
        ("environment", "latency.p99_ns"),
        ("-", "records"),
    ]


def test_loop_difference_names_its_baseline_once() -> None:
    """A difference criterion names its baseline once, after its value."""
    summary, _ = loop_report()
    update = {"compare": "difference", "value": 25.0, "unit": "ms"}
    row = summary.criteria[0].model_copy(update=update)
    found = loop_sheet(summary.model_copy(update={"criteria": [row]}))
    assert [r.requirement for r in found] == [
        "agent.session steady latency.p99_ns <= 25.0 ms over local"
    ]


def test_capability_matrix_rows() -> None:
    """The answers part prints a column per target with a record skipped for a
    capability and a row per capability, `-` where a target's nodes probed none,
    then a row per record skipped for a capability with the fact on its target,
    `-` when its nodes probed none. A target without such a skip has no column."""
    no_einval = CapabilityFact(supported=False, errno="EINVAL")
    yes = CapabilityFact(supported=True)
    no_xattr = CapabilityFact(supported=False, errno="ENOTSUP")
    no_offload = CapabilityFact(supported=False, note="server-side copy not offloaded")

    def record(minute: int, nodes: int, path: str, scenario: str) -> RunRecord:
        return make_record(
            make_phase([(n, SECOND, SECOND, 1) for n in range(nodes)]),
            scenario=scenario,
            run_id=f"r{minute}",
            started_at=T0 + timedelta(minutes=minute),
            path=path,
            fs_type=path.removeprefix("/mnt/"),
        )

    def skipped(r: RunRecord, capability: Capability, message: str) -> RunRecord:
        error = ErrorInfo(
            kind=ErrorKind.MISSING_DEPENDENCY,
            message=message,
            rank=0,
            capability=capability,
        )
        return r.model_copy(update={"status": "skipped", "error": error})

    records = [
        with_capabilities(record(0, 1, "/mnt/ext4", "data.write"), {"reflink": yes}),
        with_capabilities(
            record(1, 2, "/mnt/nfs4", "data.write"),
            {"rename_noreplace": no_einval, "reflink": yes},
            {"rename_noreplace": no_einval, "reflink": yes},
        ),
        with_capabilities(
            skipped(
                record(2, 1, "/mnt/nfs4", "workflow.copy_tree"),
                "copy_offload",
                "server-side copy not offloaded",
            ),
            {"copy_offload": no_offload},
        ),
        with_capabilities(
            record(3, 4, "/mnt/xfs", "data.write"),
            {"user_xattr": no_xattr},
            {"user_xattr": yes},
            {"user_xattr": yes},
            {"user_xattr": yes},
        ),
        with_capabilities(
            skipped(
                record(4, 1, "/mnt/xfs", "workflow.copy_tree"),
                "reflink",
                "reflink not supported on xfs",
            ),
            None,
        ),
    ]

    text = render_answers(
        build_summary(records), {f"r{i}.json": r for i, r in enumerate(records)}
    )

    start = text.index("capabilities by target")
    assert text[start:].splitlines() == [
        "capabilities by target",
        "capability        nfs4:/mnt/nfs4                            xfs:/mnt/xfs",
        "rename_noreplace  no (EINVAL) on 2                          -",
        "copy_offload      no (server-side copy not offloaded) on 1  -",
        "reflink           yes on 2                                  -",
        (
            "user_xattr        -                                         "
            "mixed: yes on 3, no (ENOTSUP) on 1"
        ),
        "",
        "skipped for a capability",
        (
            "cell                        target          capability    "
            "fact on target                            run_id"
        ),
        (
            "workflow.copy_tree ranks=1  nfs4:/mnt/nfs4  copy_offload  "
            "no (server-side copy not offloaded) on 1  r2"
        ),
        (
            "workflow.copy_tree ranks=1  xfs:/mnt/xfs    reflink       "
            "-                                         r4"
        ),
        "",
    ]


def test_answers_have_no_capability_table_without_a_skip() -> None:
    """A report whose records were not skipped for a capability prints neither
    capability table, though their nodes probed capabilities."""
    r = with_capabilities(
        make_record(make_phase([(0, SECOND, SECOND, 1)]), run_id="r0"),
        {"reflink": CapabilityFact(supported=True)},
    )

    text = render_answers(build_summary([r]), {"r0.json": r})

    assert "capabilit" not in text
