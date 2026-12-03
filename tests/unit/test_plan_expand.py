# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`expand`: the rotated run order of matrix cells and repeats, plan defaults, the
baseline cells of an A/B criterion, and job ids that depend on neither key order nor
byte-size spelling, and that see a neighbor but not its QoS cap. Two cells with
one job id fail validation unless both are baseline cells, and an unknown scenario
or invalid neighbor params are a validation error, never a raise, as is a
repeated job name. The filesystem comparison plan is valid, fixes every param, and
needs no GPU, torch, or fio. The quick profile sets `events` where the scenario has
it, and `duration_s` where the scenario defaults to a time-based phase, when the plan
leaves them unset, which changes those job ids."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from prism_bench.errors import ErrorKind, UsageError
from prism_bench.plan import QualificationPlan, expand
from prism_bench.plan.expand import (
    apply_profile,
    load_plan,
    profile_params,
    validate_plan,
)
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.sites.profile import SiteProfile, load_site

PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def plan(*jobs: dict[str, Any], **defaults: Any) -> QualificationPlan:
    return QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "t",
            "intent": "t",
            "targets": {"scratch": "/mnt/scratch"},
            "defaults": defaults,
            "jobs": [
                {"scenario": "metadata.create", "target": "scratch", **j} for j in jobs
            ],
        }
    )


def test_matrix_job_count_and_order() -> None:
    specs = [
        s
        for _, _, s in expand(
            plan(
                {
                    "name": "m",
                    "matrix": {"ranks": [1, 8, 64], "file_size": [0, 4096]},
                    "repeat": 3,
                }
            )
        )
    ]
    assert len(specs) == 18
    cells = [(s.ranks, s.params["file_size"], s.repeat_index) for s in specs]
    assert [cells[i] for i in (0, 1, 6, 17)] == [
        (1, 0, 0),
        (1, 4096, 0),
        (1, 0, 1),
        (64, 4096, 2),
    ]

    rotated = expand(
        plan({"name": "a", "ranks": 1, "repeat": 3}, {"name": "b", "ranks": 2})
    )
    assert [(name, s.repeat_index) for name, _, s in rotated] == [
        ("a", 0),
        ("b", 0),
        ("a", 1),
        ("a", 2),
    ]


def test_defaults_fill_unset_job_keys() -> None:
    jobs = expand(
        plan(
            {"name": "a"},
            {"name": "b", "params": {"file_size": 0}, "ranks": 4, "repeat": 1},
            params={"files_per_rank": 10, "file_size": 4096},
            ranks=2,
            repeat=2,
        )
    )
    assert [(name, s.ranks, s.repeat_index, s.params) for name, _, s in jobs] == [
        ("a", 2, 0, {"files_per_rank": 10, "file_size": 4096}),
        ("b", 4, 0, {"files_per_rank": 10, "file_size": 0}),
        ("a", 2, 1, {"files_per_rank": 10, "file_size": 4096}),
    ]


JOB_YAML = {
    "canonical": """
  - name: create
    scenario: metadata.create
    target: scratch
    ranks: 1
    params: {files_per_rank: 1000, file_size: 0}
    repeat: 2
""",
    "reversed-keys": """
  - repeat: 2
    params: {file_size: 0, files_per_rank: 1000}
    ranks: 1
    target: scratch
    scenario: metadata.create
    name: create
""",
    "0B": """
  - name: create
    scenario: metadata.create
    target: scratch
    ranks: 1
    params: {files_per_rank: 1000, file_size: 0B}
    repeat: 2
""",
}


@pytest.mark.parametrize("case", list(JOB_YAML))
def test_job_id_literal(case: str, tmp_path: Path) -> None:
    path = tmp_path / "plan.yaml"
    path.write_text(
        "schema: prism.plan/v1\nname: ids\nintent: ids\n"
        "targets: {scratch: /mnt/scratch}\njobs:" + JOB_YAML[case]
    )
    specs = [s for _, _, s in expand(load_plan(path))]
    assert [s.job_id for s in specs] == ["ee3f1a05b974", "fdef2d454dde"]
    assert specs[0].params == {"file_size": 0, "files_per_rank": 1000}


def test_dryrun_fixture_job_ids() -> None:
    """The ids and order that docs/scheduling.md quotes for its dry-run plan."""
    doc = load_plan(PACKAGE_ROOT / "tests/fixtures/plans/dryrun.yaml")
    site = load_site(PACKAGE_ROOT / "sites/local.yaml")
    got = [(s.job_id, s.ranks, s.repeat_index) for _, _, s in expand(doc, site)]
    assert got == [
        ("3d39b2a827cd", 1, 0),
        ("ce2f0f45a533", 2, 0),
        ("8202efbb4843", 2, 0),
        ("221add90ad06", 1, 1),
        ("e7405b787dec", 2, 1),
        ("16abb1e7ecd4", 2, 1),
    ]


def test_baseline_expansion() -> None:
    doc = {
        "schema": "prism.plan/v1",
        "name": "ab",
        "intent": "ab",
        "targets": {"v42": "/mnt/v42", "v3": "/mnt/v3"},
        "jobs": [
            {
                "name": "a",
                "scenario": "metadata.create",
                "target": "v42",
                "ranks": 1,
                "repeat": 2,
            }
        ],
        "criteria": [
            {
                "job": "a",
                "phase": "create",
                "metric": "ops_per_s",
                "op": ">=",
                "value": 1.0,
                "unit": "ratio",
                "aggregate": "median",
                "baseline_target": "v3",
            }
        ],
    }
    planned = expand(QualificationPlan.model_validate(doc))
    assert [(p.target, p.spec.target, p.spec.repeat_index) for p in planned] == [
        ("v42", "/mnt/v42", 0),
        ("v3", "/mnt/v3", 0),
        ("v42", "/mnt/v42", 1),
        ("v3", "/mnt/v3", 1),
    ]
    assert len({p.spec.job_id for p in planned}) == 4


def test_neighbor_job_id() -> None:
    neighbor = {
        "ranks": 1,
        "scenario": "data.write",
        "params": {"file_size": "4KiB"},
        "target": "b",
    }
    victim = {"name": "v", "ranks": 2, "params": {"duration_s": 1}}
    ids = []
    for nb in [None, neighbor, {**neighbor, "qos_cap_bps": 1e9}]:
        doc = plan(victim if nb is None else {**victim, "neighbor": nb})
        doc = doc.model_copy(update={"targets": {"scratch": "/mnt/a", "b": "/mnt/b"}})
        [(_, _, spec)] = expand(doc)
        ids.append(spec.job_id)
    assert ids[0] != ids[1] == ids[2]
    assert spec.neighbor is not None
    assert (spec.neighbor.target, spec.neighbor.params) == (
        "/mnt/b",
        {"file_size": [4096]},
    )


NEIGHBOR_VICTIM = {"name": "v", "ranks": 2, "params": {"duration_s": 1}}
UNKNOWN_NEIGHBOR = (
    "jobs[0].neighbor.scenario",
    f"unknown scenario 'nope', known: {', '.join(sorted(REGISTRY))}",
)
BOGUS_NEIGHBOR = {"ranks": 1, "scenario": "data.write", "params": {"bogus": 1}}
BOGUS_PARAM = (
    "jobs[0].neighbor.params.bogus",
    "unknown parameter 'bogus' for data.write",
)


@pytest.mark.parametrize(
    ("job", "path", "require_paths", "errors"),
    [
        pytest.param(
            {**NEIGHBOR_VICTIM, "neighbor": {"ranks": 1, "scenario": "nope"}},
            None,
            False,
            [UNKNOWN_NEIGHBOR],
            id="neighbor-unknown-no-path",
        ),
        pytest.param(
            {**NEIGHBOR_VICTIM, "neighbor": {"ranks": 1, "scenario": "nope"}},
            None,
            True,
            [
                ("targets.scratch", "no path in plan and no --site given"),
                UNKNOWN_NEIGHBOR,
            ],
            id="neighbor-unknown-require-paths",
        ),
        pytest.param(
            {**NEIGHBOR_VICTIM, "neighbor": {"ranks": 1, "scenario": "nope"}},
            "/mnt/scratch",
            True,
            [UNKNOWN_NEIGHBOR],
            id="neighbor-unknown-skips-job-rules",
        ),
        pytest.param(
            {**NEIGHBOR_VICTIM, "neighbor": {"ranks": 1, "scenario": "data.write"}},
            None,
            False,
            [],
            id="neighbor-known",
        ),
        pytest.param(
            {**NEIGHBOR_VICTIM, "neighbor": BOGUS_NEIGHBOR},
            None,
            False,
            [BOGUS_PARAM],
            id="neighbor-params-no-path",
        ),
        pytest.param(
            {**NEIGHBOR_VICTIM, "neighbor": BOGUS_NEIGHBOR},
            None,
            True,
            [("targets.scratch", "no path in plan and no --site given"), BOGUS_PARAM],
            id="neighbor-params-require-paths",
        ),
        pytest.param(
            {**NEIGHBOR_VICTIM, "neighbor": BOGUS_NEIGHBOR},
            "/mnt/scratch",
            True,
            [BOGUS_PARAM],
            id="neighbor-params-skip-job-rules",
        ),
        pytest.param(
            {
                **NEIGHBOR_VICTIM,
                "neighbor": {**BOGUS_NEIGHBOR, "params": {"bogus": 1, "layout": "x"}},
            },
            None,
            False,
            [
                (
                    "jobs[0].neighbor.params.layout",
                    "Input should be 'per_rank' or 'shared'",
                ),
                BOGUS_PARAM,
            ],
            id="neighbor-params-type",
        ),
        pytest.param(
            {**NEIGHBOR_VICTIM, "neighbor": {**BOGUS_NEIGHBOR, "params": {"seed": 7}}},
            "/mnt/scratch",
            True,
            [],
            id="neighbor-params-valid",
        ),
        pytest.param(
            {"name": "j", "scenario": "nope", "target": "nfs", "ranks": 1},
            "/mnt/scratch",
            True,
            [
                ("jobs[0].scenario", "unknown scenario 'nope'"),
                ("jobs[0].target", "no target named 'nfs'"),
            ],
            id="scenario-before-target",
        ),
    ],
)
def test_job_and_neighbor_errors(
    job: dict[str, Any],
    path: str | None,
    require_paths: bool,
    errors: list[tuple[str, str]],
) -> None:
    doc = plan(job).model_copy(update={"targets": {"scratch": path}})
    found = validate_plan(doc, require_paths=require_paths)
    assert found == [{"loc": loc, "msg": msg} for loc, msg in errors]


REPEAT = "; repeat runs a cell more than once"


@pytest.mark.parametrize(
    ("doc", "loc", "msg"),
    [
        pytest.param(
            plan({"name": "a", "ranks": 1}, {"name": "b", "ranks": 1}, repeat=2),
            "jobs[0],jobs[1]",
            "jobs 'a' and 'b' expand to the same cell (target 'scratch', ranks 1, "
            "params {})",
            id="identical-jobs",
        ),
        pytest.param(
            plan(
                {"name": "small", "ranks": 2, "matrix": {"file_size": [0, 4096]}},
                {"name": "big", "ranks": 2, "matrix": {"file_size": ["4KiB", 8192]}},
                repeat=2,
            ),
            "jobs[0],jobs[1]",
            "jobs 'small' and 'big' expand to the same cell (target 'scratch', "
            'ranks 2, params {"file_size": 4096})',
            id="sweep-overlap",
        ),
        pytest.param(
            plan(
                {"name": "m", "ranks": 1, "matrix": {"file_size": [4096, "4KiB"]}},
                repeat=2,
            ),
            "jobs[0].matrix",
            "job 'm' expands twice to the same cell (target 'scratch', ranks 1, "
            'params {"file_size": 4096})',
            id="one-job",
        ),
        pytest.param(
            QualificationPlan.model_validate(
                {
                    "schema": "prism.plan/v1",
                    "name": "t",
                    "intent": "t",
                    "targets": {"scratch": "/mnt/scratch", "base": "/mnt/base"},
                    "defaults": {"repeat": 2, "ranks": 1},
                    "jobs": [
                        {"name": n, "scenario": "metadata.create", "target": t}
                        for n, t in (("a", "scratch"), ("b", "base"))
                    ],
                    "criteria": [
                        {
                            "job": "a",
                            "phase": "create",
                            "metric": "ops_per_s",
                            "op": ">=",
                            "value": 1.0,
                            "unit": "ratio",
                            "aggregate": "median",
                            "timing": "any",
                            "baseline_target": "base",
                        }
                    ],
                }
            ),
            "jobs[0],jobs[1]",
            "jobs 'a' and 'b' expand to the same cell (target 'base', ranks 1, "
            "params {})",
            id="own-cell-is-baseline-cell",
        ),
    ],
)
def test_shared_cell_is_one_error(doc: QualificationPlan, loc: str, msg: str) -> None:
    with pytest.raises(UsageError) as err:
        expand(doc)
    assert (err.value.kind, err.value.message, err.value.details) == (
        ErrorKind.VALIDATION,
        "plan has 1 error",
        [{"loc": loc, "msg": msg + REPEAT}],
    )


@pytest.mark.parametrize(
    "doc",
    [
        pytest.param(
            plan(
                {"name": "a", "ranks": 1, "params": {"file_size": 0}},
                {"name": "b", "ranks": 1, "params": {"file_size": 4096}},
            ),
            id="one-param-differs",
        ),
        pytest.param(
            load_plan(PACKAGE_ROOT / "tests/fixtures/plans/ab-publish.yaml"),
            id="shared-baseline",
        ),
    ],
)
def test_distinct_cells_pass(doc: QualificationPlan) -> None:
    assert validate_plan(doc) == []


def test_duplicate_job_name() -> None:
    """Criteria and `evaluate` find a job by name, so a second job named `create`
    is an error at its own index, though its cells differ from the first's."""
    doc = plan(
        {"name": "create", "ranks": 1},
        {"name": "other", "ranks": 2},
        {"name": "create", "ranks": 4},
    )
    assert validate_plan(doc) == [
        {"loc": "jobs[2].name", "msg": "jobs[0] already has name 'create'"}
    ]


LOCAL = load_site(PACKAGE_ROOT / "sites" / "local.yaml")


def _nodes_of(ranks_per_node: int) -> SiteProfile:
    """Return the local site with nodes of `ranks_per_node` ranks."""
    launch = LOCAL.launch.model_copy(update={"ranks_per_node": ranks_per_node})
    return LOCAL.model_copy(update={"launch": launch})


def _even(name: str, got: int) -> str:
    return (
        f"{name} needs an even world size, got {got}; launch an even number of "
        "ranks, at least 2"
    )


def _cross(knob: str) -> str:
    return (
        f"{knob}=cross_node needs at least 2 nodes, the job has 1; set {knob}=same_node"
    )


SAME = {"pairing": "same_node"}
PLACED = {"placement": "same_node"}


@pytest.mark.parametrize(
    ("job", "site", "msgs"),
    [
        pytest.param(
            {"scenario": "coord.pingpong", "params": SAME, "ranks": 1},
            None,
            [_even("coord.pingpong", 1)],
            id="pingpong_odd",
        ),
        pytest.param(
            {"scenario": "coord.pingpong", "params": SAME, "matrix": {"ranks": [1, 3]}},
            None,
            [_even("coord.pingpong", 1), _even("coord.pingpong", 3)],
            id="pingpong_matrix",
        ),
        pytest.param(
            {"scenario": "coord.visibility", "params": SAME, "ranks": 1},
            None,
            [_even("coord.visibility", 1)],
            id="visibility_odd",
        ),
        pytest.param(
            {"scenario": "coord.replace", "ranks": 1},
            None,
            [
                (
                    "coord.replace needs more ranks than writers, got 1 and 1; launch "
                    "at least 2 ranks or lower writers"
                )
            ],
            id="replace_one_rank",
        ),
        pytest.param(
            {"scenario": "coord.replace", "params": {"writers": 2}, "ranks": 2},
            None,
            [
                (
                    "coord.replace needs more ranks than writers, got 2 and 2; launch "
                    "at least 3 ranks or lower writers"
                )
            ],
            id="replace_writers",
        ),
        pytest.param(
            {"scenario": "swarm.board", "params": PLACED, "ranks": 1},
            None,
            [
                (
                    "swarm.board needs more ranks than boards, got 1 and 1; launch at "
                    "least 2 ranks or lower boards"
                )
            ],
            id="board_one_rank",
        ),
        pytest.param(
            {"scenario": "swarm.checkout", "params": PLACED, "ranks": 1},
            None,
            [
                (
                    "swarm.checkout needs at least one experimenter, got 1 ranks and 1 "
                    "readers; launch at least 2 ranks or lower readers"
                )
            ],
            id="checkout_one_rank",
        ),
        pytest.param(
            {
                "scenario": "swarm.publish",
                "params": {**PLACED, "cache": "as-is"},
                "ranks": 1,
            },
            None,
            [
                (
                    "swarm.publish needs at least one publisher and one evaluator, got 1 "
                    "ranks and 1 evaluators; launch at least 2 ranks or lower evaluators"
                )
            ],
            id="publish_one_rank",
        ),
        pytest.param(
            {"scenario": "coord.pingpong", "ranks": 2},
            LOCAL,
            [_cross("pairing")],
            id="pingpong_one_node",
        ),
        pytest.param(
            {"scenario": "swarm.state", "ranks": 2},
            LOCAL,
            [_cross("placement")],
            id="state_one_node",
        ),
        pytest.param(
            {
                "scenario": "swarm.sqlite",
                "params": {"share": "file", "journal": "delete"},
                "ranks": 2,
            },
            LOCAL,
            [_cross("placement")],
            id="sqlite_file_one_node",
        ),
        # 5 ranks do not fill nodes of 4, which `write_expansion` reports, so only
        # the world-size rule applies.
        pytest.param(
            {"scenario": "coord.pingpong", "ranks": 5},
            _nodes_of(4),
            [_even("coord.pingpong", 5)],
            id="pingpong_partial_nodes",
        ),
        pytest.param(
            {"scenario": "coord.pingpong", "params": SAME, "ranks": 6},
            _nodes_of(3),
            [
                (
                    "pairing=same_node needs an even local world size, got 3; launch an "
                    "even number of ranks per node"
                )
            ],
            id="pingpong_odd_local",
        ),
        pytest.param(
            {"scenario": "swarm.board", "params": {"boards": 5}, "ranks": 8},
            _nodes_of(4),
            ["writer 4 has no reader on another node"],
            id="board_no_cross_reader",
        ),
        pytest.param(
            {"scenario": "swarm.publish", "params": {"evaluators": 1}, "ranks": 8},
            _nodes_of(4),
            [
                (
                    "publisher 4 has no evaluator on another node; set evaluators to "
                    "2 or more, so evaluators sit on 2 nodes"
                )
            ],
            id="publish_one_evaluator_on_two_nodes",
        ),
        pytest.param(
            {"scenario": "swarm.publish", "ranks": 8},
            _nodes_of(4),
            [],
            id="publish_default_evaluators_on_two_nodes",
        ),
        pytest.param(
            {"scenario": "swarm.publish", "params": {"evaluators": 2}, "ranks": 8},
            _nodes_of(4),
            [],
            id="publish_evaluators_on_two_nodes",
        ),
        pytest.param(
            {"scenario": "agent.session", "params": {"setup_rank": 2}, "ranks": 2},
            None,
            ["setup_rank=2 needs at least 3 ranks, the job has 2"],
            id="agent_setup_rank",
        ),
        pytest.param(
            {"scenario": "agent.session", "params": {"setup_rank": 1}, "ranks": 2},
            None,
            [],
            id="agent_setup_rank_in_job",
        ),
        pytest.param(
            {"scenario": "coord.pingpong", "ranks": 2}, None, [], id="pingpong_no_site"
        ),
        pytest.param(
            {"scenario": "coord.pingpong", "params": SAME, "ranks": 2},
            None,
            [],
            id="pingpong_same_node_no_site",
        ),
        pytest.param(
            {"scenario": "swarm.sqlite", "ranks": 2}, LOCAL, [], id="sqlite_private"
        ),
        pytest.param(
            {"scenario": "coord.pingpong", "params": SAME, "ranks": 2},
            LOCAL,
            [],
            id="pingpong_same_node",
        ),
        pytest.param(
            {"scenario": "coord.lock", "ranks": 1}, None, [], id="lock_one_rank"
        ),
        pytest.param(
            {"scenario": "swarm.checkout", "params": {"readers": 0}, "ranks": 1},
            LOCAL,
            [],
            id="checkout_no_readers",
        ),
    ],
)
def test_cells_a_benchmark_refuses_at_setup(
    job: dict[str, Any], site: SiteProfile | None, msgs: list[str]
) -> None:
    """Each cell whose rank count its benchmark's setup refuses is an error at the
    job's ranks with setup's message, and the node rules apply only with a site."""
    got = validate_plan(plan({"name": "j", **job}), site)
    assert got == [{"loc": "jobs[0].ranks", "msg": msg} for msg in msgs]


def test_reference_plan() -> None:
    ref = load_plan(PACKAGE_ROOT / "examples" / "reference" / "posix-ml.yaml")
    assert validate_plan(ref) == []
    assert ref.criteria == []
    assert sorted(j.scenario for j in ref.jobs) == [
        "coord.claim",
        "coord.lock",
        "coord.pingpong",
        "coord.replace",
        "data.read",
        "data.write",
        "metadata.create",
        "metadata.delete",
        "metadata.list",
        "metadata.stat",
        "workflow.git_clone",
        "workflow.python_import",
        "workflow.untar",
    ]
    for job in ref.jobs:
        scenario = load_scenario(job.scenario)
        assert not {"gpu", "torch", "fio"} & set(scenario.requires)
        fixed = {*job.params, *job.matrix} - {"ranks"}
        assert fixed == set(scenario.Params.model_fields)
    # Rank 0 alone builds the repo that every rank of git_clone reads, so only a
    # cold cache reads it alike on every node. Each untar rank reads the archive
    # it wrote itself.
    caches = {j.name: j.params.get("cache") for j in ref.jobs if "cache" in j.params}
    assert caches == {
        "read": "cold",
        "untar": "as-is",
        "git_clone": "cold",
        "python_import": "as-is",
    }


@pytest.mark.parametrize(
    ("job", "defaults", "params", "durations", "same_ids"),
    [
        pytest.param({}, {}, {"duration_s": 30}, [30], [False], id="time_based"),
        pytest.param(
            {"scenario": "metadata.stat"}, {}, {}, [None], [True], id="fixed_work"
        ),
        pytest.param(
            {"params": {"duration_s": 5}}, {}, {"duration_s": 5}, [5], [True], id="job"
        ),
        pytest.param(
            {"matrix": {"duration_s": [5, 7]}},
            {},
            {},
            [5, 7],
            [True, True],
            id="matrix",
        ),
        pytest.param({}, {"params": {"duration_s": 5}}, {}, [5], [True], id="defaults"),
        pytest.param({"scenario": "fio.job"}, {}, {}, [None], [True], id="no_param"),
    ],
)
def test_quick_profile(
    job: dict[str, Any],
    defaults: dict[str, Any],
    params: dict[str, Any],
    durations: list[float | None],
    same_ids: list[bool],
) -> None:
    """The quick profile adds `duration_s` 30 to the params of a job whose scenario
    defaults to a time-based phase and whose plan names it nowhere, which gives the
    job another id than the default profile. A scenario whose `duration_s` defaults
    to None keeps its fixed work and its job id."""
    doc = plan({"name": "a", "ranks": 1, "scenario": "coord.lock", **job}, **defaults)
    applied = apply_profile(doc, "quick")
    assert applied.jobs[0].params == params
    quick = expand(applied)
    assert [s.params.get("duration_s") for _, _, s in quick] == durations
    pairs = zip(expand(doc), quick, strict=True)
    assert [d.spec.job_id == q.spec.job_id for d, q in pairs] == same_ids


class TimedParams(BaseModel):
    duration_s: float | None = 300.0
    events: int = 5


class FixedWorkParams(BaseModel):
    duration_s: float | None = None
    events: int = 5


@pytest.mark.parametrize(
    ("model", "explicit", "added"),
    [
        pytest.param(TimedParams, set(), {"duration_s": 30, "events": 1}, id="unset"),
        pytest.param(TimedParams, {"events"}, {"duration_s": 30}, id="explicit_events"),
        pytest.param(FixedWorkParams, set(), {"events": 1}, id="fixed_work"),
    ],
)
def test_quick_profile_params(
    model: type[BaseModel], explicit: set[str], added: dict[str, int]
) -> None:
    assert profile_params(model, explicit, "quick") == added


def test_a_sites_declared_promises_reach_each_job_and_change_no_job_id() -> None:
    """Each job carries the properties that the site declares for every one of its
    targets, in the order of `Property`, and none when one target declares none.
    The declaration is a fact of the site, so it changes no job id."""
    doc = {
        "schema": "prism.plan/v1",
        "name": "t",
        "intent": "t",
        "targets": {"a": "/mnt/a", "b": "/mnt/b"},
        "jobs": [
            {"name": "one", "scenario": "metadata.create", "target": "a", "ranks": 1},
            {
                "name": "both",
                "scenario": "metadata.create",
                "target": ["a", "b"],
                "ranks": 2,
            },
        ],
    }
    both = QualificationPlan.model_validate(doc)
    declare = ["flock_exclusion", "close_to_open"]

    def site(b: dict[str, Any]) -> SiteProfile:
        base = LOCAL.model_dump(mode="json", by_alias=True)
        base["mounts"] = {"a": {"path": "/x/a", "promises": declare}, "b": b}
        base["launch"]["ranks_per_node"] = 1
        return SiteProfile.model_validate(base)

    partly = expand(both, site({"path": "/x/b"}))
    fully = expand(both, site({"path": "/x/b", "promises": ["close_to_open"]}))
    assert [(j, s.promises) for j, _, s in partly] == [
        ("one", ["close_to_open", "flock_exclusion"]),
        ("both", None),
    ]
    assert [(j, s.promises) for j, _, s in fully] == [
        ("one", ["close_to_open", "flock_exclusion"]),
        ("both", ["close_to_open"]),
    ]
    assert [s.job_id for _, _, s in partly] == [s.job_id for _, _, s in expand(both)]
