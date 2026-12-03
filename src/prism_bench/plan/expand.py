# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Plan expansion: `load_plan` reads a `prism.plan/v1` YAML file, `apply_profile`
adds a run profile's params to it, `validate_plan` lists every error in it,
`plan_warnings` lists the sweeps and criteria of a valid plan that `prism report`
cannot judge, and `expand` turns a valid plan, on an optional site profile, into the
`PlannedJob`s whose JobSpecs `plan expand` writes, each keyed by `job_id_of`."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, get_args

from pydantic import BaseModel, ValidationError
from pydantic_core import ErrorDetails

from prism_bench.errors import (
    ErrorKind,
    UsageError,
    bracket_loc,
    load_yaml,
    not_utf8,
    validation_details,
)
from prism_bench.plan.model import (
    CRITERION_METRICS,
    SEMANTICS_FIELDS,
    UNITS,
    AnchorSpec,
    Criterion,
    Dimension,
    JobSpec,
    NeighborSpec,
    PlanJob,
    QualificationPlan,
)
from prism_bench.properties import Property
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.scenarios.think import think_cv, think_mean_ns, think_words

if TYPE_CHECKING:
    # scenarios/base.py imports record.py, which loads this package through
    # plan.model, so a runtime import here would be circular.
    from prism_bench.scenarios.base import Scenario
    from prism_bench.sites.profile import SiteProfile


RunProfile = Literal["quick"]

# `quick` shortens timed phases to 30 s and runs one event per phase, for smoke
# tests and CI.
RUN_PROFILES: Mapping[RunProfile, Mapping[str, int]] = {
    "quick": {"duration_s": 30, "events": 1},
}

ANCHOR_JOBS = ("anchor-start", "anchor-end")
"""The plan job names of the anchor's two runs, which no job of a plan with an
anchor may take."""


# The steps a repeat of level 1 of a think sweep needs, so that the 3 counted
# repeats that a reference needs pool the 100 steps of a p99, the floor of
# `PERCENTILE_FLOORS` in summary.py.
THINK_STEPS_NEEDED = 34
# The ops a repeat of a phase pools when a `latency.p99_ns` criterion judges it,
# the floor of `PERCENTILE_FLOORS` in summary.py, below which the record holds no
# p99.
P99_OPS_NEEDED = 100
# A guess at one step's time, high so that the duration rule asks for more time
# rather than less. The iterations rule divides by it too, so it can miss a cap
# that agents with steps much faster than the guess reach.
STEP_GUESS_NS = 50_000_000
# The one-sided normal bound at which level 1 reaches the steps it needs in about
# 995 of 1,000 repeats.
THINK_Z = 2.576


class PlannedJob(NamedTuple):
    """One JobSpec of a plan, with the name of the plan job it came from and the plan
    target it runs on: the job's own `target`, a name or a list of names, or the
    `baseline_target` of one of the job's criteria."""

    job: str
    target: str | list[str]
    spec: JobSpec


def load_plan(path: str | Path) -> QualificationPlan:
    """Return the plan the YAML file at `path` holds.

    Raises `UsageError` with kind `usage` (exit 2) when the file cannot be read, and
    with kind `validation` when it is not UTF-8 YAML, holds a string escape that is
    not valid UTF-8, such as `"\\udcff"`, or is not a valid plan. An invalid plan
    gives the `expand` message and one `details` entry per invalid field, located
    like `validate_plan` locates its errors, such as `jobs[0].matrix`.
    """
    try:
        doc = load_yaml(path, lambda p: p.read_text(encoding="utf-8"))
    except UnicodeDecodeError as err:
        raise UsageError(ErrorKind.VALIDATION, f"{path} is not YAML: {err}") from None
    if problems := not_utf8(doc, loc=bracket_loc):
        raise _plan_error(problems)
    try:
        return QualificationPlan.model_validate(doc)
    except ValidationError as err:
        raise _plan_error(validation_details(err, loc=bracket_loc)) from None


def profile_params(
    params_model: type[BaseModel], explicit: Collection[str], profile: RunProfile
) -> dict[str, int]:
    """Return the params that `profile` sets on a job whose scenario has the params
    model `params_model` and whose params name `explicit`: each param of
    `RUN_PROFILES[profile]` that the model has with a default other than None and
    that `explicit` leaves out. A scenario whose `duration_s` defaults to None runs
    fixed work, so it keeps that work and gets no stonewall. Added to the job's
    params, they reach its job id and its record. Raises nothing."""
    values = RUN_PROFILES[profile].items()
    fields = params_model.model_fields
    return {
        k: v
        for k, v in values
        if k in fields and fields[k].default is not None and k not in explicit
    }


def apply_profile(plan: QualificationPlan, profile: RunProfile) -> QualificationPlan:
    """Return `plan` with the params that `profile_params` gives each job added to
    the job's `params`, and to the anchor's. A param that the plan defaults, the
    job's params, or its matrix name is explicit and keeps its value, and so does
    a param of the anchor's params. A neighbor's params stay as they are, and so
    do those of a job or anchor of an unknown scenario, which `validate_plan`
    reports. Raises nothing."""
    jobs = []
    for job in plan.jobs:
        if job.scenario in REGISTRY:
            explicit = (
                plan.defaults.params.keys() | job.params.keys() | job.matrix.keys()
            )
            model = load_scenario(job.scenario).Params
            if added := profile_params(model, explicit, profile):
                job = job.model_copy(update={"params": {**job.params, **added}})
        jobs.append(job)
    # Only fields the profile changed join the update, which marks them set.
    update: dict[str, Any] = {"jobs": jobs}
    anchor = plan.anchor
    if anchor is not None and anchor.scenario in REGISTRY:
        model = load_scenario(anchor.scenario).Params
        added = profile_params(model, anchor.params.keys(), profile)
        params = {**anchor.params, **added}
        update["anchor"] = anchor.model_copy(update={"params": params})
    return plan.model_copy(update=update)


def _plan_error(errors: list[dict[str, str]]) -> UsageError:
    """Return the `validation` error for a plan with `errors`, whose message only
    counts them: `plan has 1 error` or `plan has N errors`."""
    n = len(errors)
    message = f"plan has {n} error{'s' if n > 1 else ''}"
    return UsageError(ErrorKind.VALIDATION, message, details=errors)


def job_id_of(
    scenario: str,
    params: Mapping[str, Any],
    target: str | list[str],
    ranks: int,
    repeat_index: int,
    neighbor: NeighborSpec | None = None,
    anchor: Literal["start", "end"] | None = None,
) -> str:
    """Return the job id of one repeat of one cell: the first 12 hex digits of the
    sha256 of the canonical JSON, `json.dumps(obj, sort_keys=True,
    separators=(",", ":"))`, of the five arguments, and of `neighbor` and
    `anchor` when set, so an anchor's two runs never share an id with each other
    or with a job, and every job of a plan without an anchor keeps its id.

    `params` is the params model's `model_dump(mode="json", exclude_unset=True)`, so
    `1GiB` and `1073741824` give one id, and `target` is the plan's target name or
    list of names, so one plan gives the same ids on every site. `neighbor` holds
    target names and params dumped the same way, and hashes as its
    `model_dump(mode="json")` without `qos_cap_bps`, so a victim with and without a
    neighbor gets two ids and a site's QoS cap changes none. Records and later
    campaigns key on these ids, so the hashed fields are a contract.
    """
    doc: dict[str, Any] = {
        "scenario": scenario,
        "params": params,
        "target": target,
        "ranks": ranks,
        "repeat_index": repeat_index,
    }
    if neighbor is not None:
        doc["neighbor"] = neighbor.model_dump(mode="json", exclude={"qos_cap_bps"})
    if anchor is not None:
        doc["anchor"] = anchor
    canonical = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def validate_plan(
    plan: QualificationPlan,
    site: SiteProfile | None = None,
    *,
    require_paths: bool = True,
) -> list[dict[str, str]]:
    """Return every error in `plan` on `site` that the plan's schema cannot see, each as
    one `{"loc", "msg"}` entry, in plan order. An empty list means `expand` accepts it.

    The checks cover target paths (skipped when `require_paths` is False), job
    names, which are unique because criteria and `evaluate` find a job by name,
    scenario names, each cell's params against its scenario's `Params` model, the
    runner's job rules (`runner.check_job`), with a target's name standing in for
    a path it lacks, the rank and node rules of each cell's params
    (`ParamsBase.world_error`, which setup raises), each criterion's job, phase,
    metric, and unit, the anchor's target, scenario, params, and rank and node
    rules, a job that takes a name of `ANCHOR_JOBS` beside an anchor, and, when
    nothing else failed, two cells that expand to one job id. The node rules,
    such as `cross_node` on 1 node, need the node count, so only `site` checks
    them. A params error's loc points at the key's source, such as
    `jobs[0].matrix.file_size`. Raises `IoError` kind `io_error` if validation
    needs a shipped file that cannot be read or is not UTF-8.
    """
    paths, missing = _target_paths(plan, site)
    errors: dict[tuple[str, str], None] = dict.fromkeys(
        missing if require_paths else []
    )
    named: dict[str, int] = {}
    phases: dict[str, set[str]] = {}
    for i, job in enumerate(plan.jobs):
        if (j := named.setdefault(job.name, i)) != i:
            errors[f"jobs[{i}].name", f"jobs[{j}] already has name {job.name!r}"] = None
        job_errors, job_phases = _job_errors(plan, i, paths, site)
        errors.update(dict.fromkeys(job_errors))
        if job_phases is not None:
            phases[job.name] = job_phases
    if plan.anchor is not None:
        errors.update(dict.fromkeys(_anchor_errors(plan, plan.anchor, site)))
    errors.update(dict.fromkeys(_criteria_errors(plan, phases)))
    if not errors:
        planned = _planned(plan, site)
        errors.update(dict.fromkeys(_shared_cells(plan, planned)))
    return [{"loc": loc, "msg": msg} for loc, msg in errors]


def _job_errors(
    plan: QualificationPlan, i: int, paths: Mapping[str, str], site: SiteProfile | None
) -> tuple[list[tuple[str, str]], set[str] | None]:
    """Return job `i`'s errors and its cells' phases, None if invalid."""
    job = plan.jobs[i]
    at = f"jobs[{i}]"
    named = [(f"{at}.target", job.target)]
    if job.neighbor is not None and job.neighbor.target is not None:
        named.append((f"{at}.neighbor.target", job.neighbor.target))
    names = [(loc, name) for loc, target in named for name in _names(target)]
    errors = [
        (loc, f"no target named {name!r}")
        for loc, name in names
        if name not in plan.targets
    ]
    if "ranks" not in job.matrix and not (job.ranks or plan.defaults.ranks):
        errors.append((f"{at}.ranks", "no ranks in the job, its matrix, or defaults"))
    nb_errors = [] if job.neighbor is None else _neighbor_errors(i, job.neighbor)
    errors += nb_errors
    if job.scenario not in REGISTRY:
        return [(f"{at}.scenario", f"unknown scenario {job.scenario!r}"), *errors], None
    # The job rules build the neighbor's params model, so they need a valid one.
    resolved = not nb_errors and all(name in plan.targets for _, name in names)
    cell_errors, phases = _cell_errors(plan, i, paths, site, resolved=resolved)
    return errors + cell_errors, phases


def _neighbor_errors(i: int, nb: NeighborSpec) -> list[tuple[str, str]]:
    """Return the errors of job `i`'s neighbor: an unknown scenario, else each
    error of its params against the scenario's `Params` model."""
    if nb.scenario not in REGISTRY:
        known = ", ".join(sorted(REGISTRY))
        msg = f"unknown scenario {nb.scenario!r}, known: {known}"
        return [(f"jobs[{i}].neighbor.scenario", msg)]
    try:
        load_scenario(nb.scenario).Params.model_validate(nb.params)
    except ValidationError as err:
        return [
            (
                bracket_loc(["jobs", i, "neighbor", "params", *e["loc"]]),
                _param_msg(nb.scenario, e),
            )
            for e in err.errors()
        ]
    return []


def _cell_errors(
    plan: QualificationPlan,
    i: int,
    paths: Mapping[str, str],
    site: SiteProfile | None,
    *,
    resolved: bool,
) -> tuple[list[tuple[str, str]], set[str] | None]:
    """Return job `i`'s cell errors and their phases, None if invalid."""
    job = plan.jobs[i]
    rule_loc = f"jobs[{i}].target" if job.neighbor is None else f"jobs[{i}].neighbor"
    scenario = load_scenario(job.scenario)()
    errors, cell_phases = [], []
    valid = True
    for params, ranks in job_cells(plan, job):
        try:
            parsed = scenario.Params.model_validate(params)
        except ValidationError as err:
            errors += [_params_error(plan, i, e) for e in err.errors()]
            valid = False
            continue
        cell_phases.append({p.name for p in scenario.phases(parsed)})
        if not resolved or ranks is None:
            continue
        if msg := _job_rule(paths, job, scenario, parsed, ranks):
            errors.append((rule_loc, msg))
        elif msg := parsed.world_error(ranks, _site_nodes(site, ranks)):
            errors.append((f"jobs[{i}].ranks", msg))
    return errors, set.intersection(*cell_phases) if valid else None


def _anchor_errors(
    plan: QualificationPlan, anchor: AnchorSpec, site: SiteProfile | None
) -> list[tuple[str, str]]:
    """Return the errors of `plan`'s `anchor` and of the jobs that take its names."""
    errors = [
        (f"jobs[{i}].name", f"the name {job.name} is reserved for the plan's anchor")
        for i, job in enumerate(plan.jobs)
        if job.name in ANCHOR_JOBS
    ]
    if anchor.target not in plan.targets:
        errors.append(("anchor.target", f"no target named {anchor.target!r}"))
    if anchor.scenario not in REGISTRY:
        return [*errors, ("anchor.scenario", f"unknown scenario {anchor.scenario!r}")]
    try:
        params = load_scenario(anchor.scenario).Params.model_validate(anchor.params)
    except ValidationError as err:
        return errors + [
            (
                bracket_loc(["anchor", "params", *e["loc"]]),
                _param_msg(anchor.scenario, e),
            )
            for e in err.errors()
        ]
    if msg := params.world_error(anchor.ranks, _site_nodes(site, anchor.ranks)):
        errors.append(("anchor.ranks", msg))
    return errors


def _criteria_errors(
    plan: QualificationPlan, phases: Mapping[str, set[str]]
) -> Iterator[tuple[str, str]]:
    """Yield each criterion's errors, given the phases each valid job runs."""
    jobs = {job.name: job for job in plan.jobs}
    for i, c in enumerate(plan.criteria):
        job = jobs.get(c.job)
        found = {
            "job": None if job is not None else f"no job named {c.job!r}",
            "phase": _phase_error(c, job, phases.get(c.job)),
            "metric": _metric_error(c, job),
            "baseline_target": _baseline_error(c, job, plan.targets),
            "compare": (
                "compare difference needs baseline_target"
                if c.compare == "difference" and c.baseline_target is None
                else None
            ),
            "unit": _unit_error(c),
        }
        yield from ((f"criteria[{i}].{k}", m) for k, m in found.items() if m)


def _phase_error(
    c: Criterion, job: PlanJob | None, job_phases: set[str] | None
) -> str | None:
    if job is None or job_phases is None or c.phase in job_phases:
        return None
    return f"scenario {job.scenario} has no phase {c.phase!r}"


HAZARD_SCENARIOS: Mapping[str, Mapping[str, frozenset[str]]] = {
    "append": {"coord.append": frozenset({"append"})},
    "lock_wait": {
        "coord.lock": frozenset({"lock"}),
        "swarm.checkout": frozenset({"fork", "remove"}),
        "swarm.sqlite": frozenset({"txn"}),
        "swarm.state": frozenset({"update"}),
    },
    "stale_read": {
        "coord.visibility": frozenset({"visibility"}),
        "swarm.board": frozenset({"visibility", "race"}),
    },
    "leftovers": {
        "swarm.checkout": frozenset({"remove"}),
        "swarm.publish": frozenset({"reap"}),
    },
    "segments": {"swarm.eventlog": frozenset({"append"})},
    "sqlite": {"swarm.sqlite": frozenset({"txn"})},
}
"""The phases, by block of `phases[].hazards` and then by scenario, that record
the block, except that `swarm.state` takes no lock under `style=link`, so it
records `lock_wait` only under `style=lock_replace`, and `swarm.sqlite` records
its blocks only under `share=host` or with `sessions_per_rank` above 1."""

SEMANTICS_SCENARIOS: Mapping[str, frozenset[str]] = {
    "close_to_open": frozenset(
        {
            "coord.pingpong",
            "coord.replace",
            "swarm.board",
            "swarm.checkout",
            "swarm.eventlog",
            "swarm.publish",
            "swarm.state",
        }
    ),
    "rename_exclusive": frozenset({"coord.claim"}),
    "fcntl_exclusion": frozenset({"coord.lock", "swarm.sqlite"}),
    "flock_exclusion": frozenset({"coord.lock", "swarm.checkout"}),
    "excl_create": frozenset({"coord.lock"}),
    "atomic_replace": frozenset(
        {"agent.session", "coord.replace", "swarm.board", "swarm.state"}
    ),
    "no_estale": frozenset(
        {
            "agent.session",
            "coord.replace",
            "swarm.eventlog",
            "swarm.publish",
            "swarm.state",
        }
    ),
    "append_atomic": frozenset({"agent.session", "coord.append", "swarm.board"}),
    "visible_within_timeout": frozenset(
        {"coord.visibility", "swarm.board", "swarm.eventlog", "swarm.publish"}
    ),
    "inplace_atomic": frozenset({"agent.session", "swarm.board"}),
    "link_exclusive": frozenset({"swarm.state"}),
    "write_visible": frozenset({"swarm.board"}),
}
"""The scenarios that may record a check of each POSIX property in `semantics`,
the "checked by" column of docs/posix-semantics.md. A change that makes a
scenario check a property adds it here and there."""

_METRICS: Mapping[str, Dimension] = {
    **CRITERION_METRICS,
    **{
        f"semantics.{p}.{field}": dimension
        for p in SEMANTICS_SCENARIOS
        for field, dimension in SEMANTICS_FIELDS.items()
    },
}
"""Every metric a criterion may name, with its dimension."""


def _metric_error(c: Criterion, job: PlanJob | None) -> str | None:
    if c.metric not in _METRICS:
        return f"unknown metric {c.metric!r}"
    no_neighbor = job is not None and job.neighbor is None
    if c.metric.startswith("neighbor_effect.") and no_neighbor:
        return f"metric {c.metric} needs a job with neighbor"
    family, _, rest = c.metric.partition(".")
    if job is None or family not in ("hazards", "semantics"):
        return None
    block = rest.split(".")[0]
    hazards = family == "hazards"
    scenarios = HAZARD_SCENARIOS[block] if hazards else SEMANTICS_SCENARIOS[block]
    if job.scenario not in scenarios:
        return (
            f"metric {c.metric} needs scenario {' or '.join(sorted(scenarios))}, "
            f"job {c.job!r} runs {job.scenario}"
        )
    stale = block == "stale_read"
    if stale and c.phase not in HAZARD_SCENARIOS[block][job.scenario]:
        return (
            f"metric {c.metric} reads readers' polls, and phase {c.phase!r} of "
            f"{job.scenario} has no readers"
        )
    if (
        stale
        and job.scenario == "swarm.board"
        and c.phase == "race"
        and c.metric != "hazards.stale_read.poller_spread"
    ):
        return (
            f"metric {c.metric} reads polls, and phase 'race' of swarm.board "
            "records none; use hazards.stale_read.poller_spread"
        )
    return None


def _baseline_error(
    c: Criterion, job: PlanJob | None, targets: Mapping[str, str | None]
) -> str | None:
    baseline = c.baseline_target
    if baseline is not None and baseline not in targets:
        return f"no target named {baseline!r}"
    if baseline is not None and job is not None and baseline == job.target:
        return "baseline_target is the job's target"
    is_count = _METRICS.get(c.metric) == "count"
    if baseline is not None and c.compare == "ratio" and is_count:
        return (
            f"metric {c.metric} is a count, so a baseline_target ratio is undefined "
            "when the baseline counts 0; write compare: difference, or bound it on "
            "each target"
        )
    return None


def _unit_error(c: Criterion) -> str | None:
    unit = UNITS.get(c.unit)
    if unit is None:
        return f"unknown unit {c.unit!r}"
    if c.baseline_target is not None and c.compare == "ratio":
        return None if c.unit == "ratio" else "baseline_target needs unit ratio"
    dimension = _METRICS.get(c.metric)
    if dimension is not None and unit.dimension != dimension:
        return f"unit {c.unit!r} is {unit.dimension}, metric {c.metric} is {dimension}"
    return None


def _shared_cells(
    plan: QualificationPlan, planned: list[tuple[int, PlannedJob]]
) -> Iterator[tuple[str, str]]:
    """Yield a `(loc, msg)` error each time a planned job, with the index of its
    plan job, has the job id of an earlier one. Two baseline cells, which run on
    a target other than their job's own, may share an id."""
    first: dict[str, tuple[int, PlannedJob, bool]] = {}
    for i, job in planned:
        own = job.target == plan.jobs[i].target
        j, earlier, earlier_own = first.setdefault(job.spec.job_id, (i, job, own))
        if earlier is job or not (own or earlier_own):
            continue
        params = json.dumps(job.spec.params, sort_keys=True)
        cell = (
            f"the same cell (target {job.target!r}, ranks {job.spec.ranks}, "
            f"params {params}); repeat runs a cell more than once"
        )
        if i == j:
            yield f"jobs[{i}].matrix", f"job {job.job!r} expands twice to {cell}"
        else:
            msg = f"jobs {earlier.job!r} and {job.job!r} expand to {cell}"
            yield f"jobs[{j}],jobs[{i}]", msg


def _names(target: str | list[str]) -> list[str]:
    return [target] if isinstance(target, str) else target


def _target_paths(
    plan: QualificationPlan, site: SiteProfile | None
) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Return the path of each plan target name, a mount in `site` winning over the
    plan's path, and a `(loc, msg)` error for each name with neither. A name with
    neither maps to itself, so a check that needs no path, such as every job rule
    but distinct paths, still runs, and distinct names stay distinct paths."""
    paths, errors = {}, []
    for name, path in plan.targets.items():
        mount = None if site is None else site.mount(name)
        if mount is not None:
            paths[name] = mount.path
        elif path is not None:
            paths[name] = path
        else:
            paths[name] = name
            cause = "no --site given" if site is None else f"no mount in {site.name}"
            errors.append((f"targets.{name}", f"no path in plan and {cause}"))
    return paths, errors


def _resolve(paths: Mapping[str, str], target: str | list[str]) -> str | list[str]:
    if isinstance(target, str):
        return paths[target]
    return [paths[name] for name in target]


def _job_rule(
    paths: Mapping[str, str],
    job: PlanJob,
    scenario: Scenario[Any],
    params: BaseModel,
    ranks: int,
) -> str | None:
    """Return the message of the runner's job rule that one cell of `job`, with
    parsed `params` and `ranks`, breaks, or None."""
    # runner.py imports plan.model, which loads this package, so a module-level
    # import here would be circular.
    from prism_bench.runner import check_job

    target = _resolve(paths, job.target)
    spec = JobSpec(
        job_id="",
        scenario=job.scenario,
        params=params.model_dump(mode="json", exclude_unset=True),
        target=target,
        ranks=ranks,
        repeat_index=0,
        neighbor=_resolved(paths, job.neighbor),
    )
    try:
        check_job(scenario, params, target, spec)
    except UsageError as err:
        return err.message
    return None


def _site_nodes(site: SiteProfile | None, ranks: int) -> tuple[int, int] | None:
    """Return `nodes_for` of `ranks` ranks on `site`, or None without a site or
    when the ranks do not fill whole nodes, which `write_expansion` reports."""
    # render.py imports this module, so a module-level import would be circular.
    from prism_bench.sites.render import nodes_for

    if site is None:
        return None
    try:
        return nodes_for(ranks, site.launch.ranks_per_node)
    except UsageError:
        return None


def job_cells(
    plan: QualificationPlan, job: PlanJob
) -> Iterator[tuple[dict[str, Any], int | None]]:
    """Yield the raw params and the ranks of each cell of `job`, in matrix order. A
    cell's params are the plan defaults, then the job's params, then the cell's
    matrix values, unparsed, and its ranks are None when neither the matrix, the
    job, nor the defaults set them. Raises nothing."""
    base = {**plan.defaults.params, **job.params}
    for values in itertools.product(*job.matrix.values()):
        cell = dict(zip(job.matrix, values))
        ranks = cell.pop("ranks", job.ranks or plan.defaults.ranks)
        yield {**base, **cell}, ranks


def _params_error(
    plan: QualificationPlan, i: int, error: ErrorDetails
) -> tuple[str, str]:
    """Return the located `(loc, msg)` of one params error of job `i`."""
    return _param_loc(plan, i, error["loc"]), _param_msg(plan.jobs[i].scenario, error)


def _param_loc(plan: QualificationPlan, i: int, path: Sequence[int | str]) -> str:
    """Return the loc of the param at `path` in job `i`'s cells: in the job's
    matrix, in the plan defaults, or else in the job's params."""
    job = plan.jobs[i]
    source: list[int | str]
    if path and path[0] in job.matrix:
        source = ["jobs", i, "matrix"]
    elif path and path[0] in plan.defaults.params and path[0] not in job.params:
        source = ["defaults", "params"]
    else:
        source = ["jobs", i, "params"]
    return bracket_loc([*source, *path])


def _param_msg(scenario: str, error: ErrorDetails) -> str:
    if error["type"] == "extra_forbidden":
        return f"unknown parameter {error['loc'][-1]!r} for {scenario}"
    return error["msg"]


def plan_warnings(plan: QualificationPlan) -> list[dict[str, str]]:
    """Return a `{"loc", "msg"}` entry for each cell or sweep of `plan`, a plan
    that `validate_plan` accepts, that `prism report` cannot judge as planned,
    each once. First, in plan order, come the cells with think time whose
    `duration_s` is null, whose level 1, one agent on one rank, runs shorter
    than `think_duration_s` rounded up to a multiple of 5 s, or whose
    `iterations` an agent could reach before `duration_s` ends. Then come the
    sets of one-rank `agent.session` cells without `agents_per_rank` 1 whose
    params differ only in `agents_per_rank` and in `duration_s` or
    `iterations` from a set that has it, at the set without it. Last come the
    `latency.p99_ns` criteria whose phase pools fewer than `P99_OPS_NEEDED` ops in
    a repeat of some cell, counted as ranks times `iterations` for a phase that
    fixes every rank's op count, at the criterion. Raises nothing."""
    warnings: dict[tuple[str, str], None] = {}
    # sweep key -> (duration_s, iterations) -> (first job, agents_per_rank levels)
    sweeps: dict[str, dict[tuple[float | None, int], tuple[int, set[int]]]] = {}
    for i, job in enumerate(plan.jobs):
        model = load_scenario(job.scenario).Params
        for raw, ranks in job_cells(plan, job):
            assert ranks is not None  # validate_plan rejects a job with no ranks
            params = model.model_validate(raw).model_dump(mode="json")
            warnings.update(dict.fromkeys(_think_warnings(plan, i, params, ranks)))
            # The report sweeps agents_per_rank only on one rank of one node.
            if job.scenario != "agent.session" or ranks != 1:
                continue
            limits = params.pop("duration_s"), params.pop("iterations")
            level = params.pop("agents_per_rank")
            key = json.dumps([job.target, params], sort_keys=True)
            _, levels = sweeps.setdefault(key, {}).setdefault(limits, (i, set()))
            levels.add(level)
    for by_limits in sweeps.values():
        for (a, (i, a_levels)), (b, (j, b_levels)) in itertools.combinations(
            by_limits.items(), 2
        ):
            if (1 in a_levels) == (1 in b_levels):
                continue
            if 1 in a_levels:
                (a, i), (b, j) = (b, j), (a, i)
            diffs = " and ".join(
                f"{name} ({_shown(x)} vs {_shown(y)})"
                for name, x, y in zip(("duration_s", "iterations"), a, b)
                if x != y
            )
            msg = (
                f"jobs[{i}] differs from jobs[{j}] only in agents_per_rank and "
                f"{diffs}, and has no agents_per_rank 1; prism report judges a "
                "level only against level 1 of the levels that share every other "
                f"param, so it judges no level of jobs[{i}]"
            )
            warnings[f"jobs[{i}]", msg] = None
    warnings.update(dict.fromkeys(_p99_warnings(plan)))
    return [{"loc": loc, "msg": msg} for loc, msg in warnings]


def _p99_warnings(plan: QualificationPlan) -> Iterator[tuple[str, str]]:
    """Yield the `latency.p99_ns` `plan_warnings` of `plan`. A cell without the
    phase, a stonewalled phase, a co-phase, and a phase whose op count varies by
    rank make no claim."""
    jobs = {job.name: job for job in plan.jobs}
    for k, c in enumerate(plan.criteria):
        if c.metric != "latency.p99_ns":
            continue
        job = jobs[c.job]
        scenario = load_scenario(job.scenario)
        for raw, ranks in job_cells(plan, job):
            assert ranks is not None  # validate_plan rejects a job with no ranks
            params = scenario.Params.model_validate(raw)
            phases = (p for p in scenario().phases(params) if p.name == c.phase)
            phase = next(phases, None)
            if phase is None or phase.stonewall_ns is not None:
                continue
            if phase.window is not None or phase.ops_vary:
                continue
            ops = ranks * phase.iterations
            if ops < P99_OPS_NEEDED:
                msg = (
                    f"the {ranks}-rank cell of {c.job} runs {ops} {c.phase} ops per "
                    f"repeat ({ranks} x {phase.iterations}), and a record holds "
                    f"latency.p99_ns only from {P99_OPS_NEEDED}, so the criterion "
                    "is inconclusive there"
                )
                yield f"criteria[{k}]", msg


def _shown(value: float | None) -> str:
    """Return a param's value as a plan writes it, such as `60`, `0.5`, or
    `null`."""
    return json.dumps(
        int(value) if isinstance(value, float) and value.is_integer() else value
    )


def think_duration_s(mean_ns: float, cv: float, needed: int) -> float:
    """Return the seconds in which one agent whose pauses have mean `mean_ns` and
    coefficient of variation `cv` takes `needed` steps in nearly every repeat:
    `needed` times a step of `STEP_GUESS_NS` and a mean pause, times the margin
    `1 + THINK_Z * cv / sqrt(needed)`, which covers a run of long pauses."""
    cycle_s = (mean_ns + STEP_GUESS_NS) / 1e9
    return needed * cycle_s * (1 + THINK_Z * cv / math.sqrt(needed))


def _think_warnings(
    plan: QualificationPlan, i: int, params: Mapping[str, Any], ranks: int
) -> Iterator[tuple[str, str]]:
    """Yield the think time `plan_warnings` of one cell of job `i`, whose parsed
    params are `params`, on `ranks` ranks."""
    scenario = plan.jobs[i].scenario
    mean = think_mean_ns(scenario, params)
    if mean == 0:
        return
    words = think_words(scenario, params)
    duration, iterations = params["duration_s"], params["iterations"]
    at = _param_loc(plan, i, ["duration_s"])
    if duration is None:
        msg = (
            f"duration_s null runs every agent to the cap of iterations "
            f"{iterations} steps, so no repeat counts; set duration_s by the "
            "duration rule (docs/qualification.md#warnings)"
        )
        yield at, f"{words}: {msg}"
        return
    # The run stops at round(duration_s * 10**9) ns and draws each pause in whole
    # ns, so the counts take both in whole ns, which keeps a duration and a mean
    # that a plan gives in decimals exact.
    run_ns, mean_ns = round(duration * 10**9), round(mean)
    cycle_s = (mean_ns + STEP_GUESS_NS) / 1e9
    mean_steps = Fraction(run_ns, mean_ns + STEP_GUESS_NS)
    need = think_duration_s(mean_ns, think_cv(scenario, params), THINK_STEPS_NEEDED)
    least_s = 5 * math.ceil(need / 5)
    if params["agents_per_rank"] * ranks == 1 and duration < least_s:
        steps = math.floor(mean_steps)
        margin = need / (THINK_STEPS_NEEDED * cycle_s)
        msg = (
            f"duration_s {_shown(duration)} gives level 1 about {steps} steps per repeat "
            f"and judging needs {THINK_STEPS_NEEDED} in nearly every repeat; set "
            f"duration_s to at least {least_s} ({THINK_STEPS_NEEDED} steps x "
            f"{cycle_s:.3g} s per step and pause x margin {margin:.3g})"
        )
        yield at, f"{words}: {msg}"
    # Twice the mean steps leaves room for an agent whose pauses run short.
    least = math.ceil(2 * mean_steps)
    if iterations < least:
        msg = (
            f"iterations {iterations} can stop an agent before duration_s "
            f"{_shown(duration)} ends, and a repeat with an agent at the cap does "
            f"not count; set iterations to at least {least}"
        )
        yield _param_loc(plan, i, ["iterations"]), f"{words}: {msg}"


def expand(
    plan: QualificationPlan,
    site: SiteProfile | None = None,
    *,
    require_paths: bool = True,
) -> list[PlannedJob]:
    """Return every job of `plan` on `site` as a `PlannedJob`, in run order.

    A job runs once per repeat of each cell of its `matrix`, with the repeat index
    outermost across the whole plan, so slow drift on the storage spreads over every
    cell. A `baseline_target` criterion runs each cell of its job on the baseline target
    right after its own target. The plan's anchor runs first, as job
    `anchor-start`, and last, as job `anchor-end`, each with repeat index 0. A
    mount in `site` gives a target's path and adds the site's `cache_drop`,
    neither of which changes the job id. With `require_paths` False, a target
    with no path holds its name in place of a path.

    Raises `UsageError` with kind `validation` (exit 2) when `validate_plan` finds any
    error, with its entries as `details`. Raises `IoError` kind `io_error` as
    `validate_plan` does.
    """
    if errors := validate_plan(plan, site, require_paths=require_paths):
        raise _plan_error(errors)
    jobs = [job for _, job in _planned(plan, site)]
    if plan.anchor is None:
        return jobs
    paths, _ = _target_paths(plan, site)
    return [
        _anchor_job(plan.anchor, "start", paths, site),
        *jobs,
        _anchor_job(plan.anchor, "end", paths, site),
    ]


def _anchor_job(
    anchor: AnchorSpec,
    at: Literal["start", "end"],
    paths: Mapping[str, str],
    site: SiteProfile | None,
) -> PlannedJob:
    """Return the run of `anchor` that `at` names."""
    params = _canonical_params(anchor.scenario, anchor.params)
    job_id = job_id_of(
        anchor.scenario, params, anchor.target, anchor.ranks, 0, anchor=at
    )
    return PlannedJob(
        f"anchor-{at}",
        anchor.target,
        JobSpec(
            job_id=job_id,
            scenario=anchor.scenario,
            params=params,
            target=_resolve(paths, anchor.target),
            ranks=anchor.ranks,
            repeat_index=0,
            cache_drop=None if site is None else site.cache_drop,
            promises=_declared(site, anchor.target, None),
            anchor=at,
        ),
    )


def anchor_jobs(plan: QualificationPlan) -> list[PlanJob]:
    """Return the plan job of each run of `plan`'s anchor, `anchor-start` then
    `anchor-end`, with the anchor's scenario, params, target, and ranks, so
    `evaluate` judges each run as a cell of one repeat. Empty without an
    anchor. Raises nothing."""
    a = plan.anchor
    if a is None:
        return []
    return [
        PlanJob(
            name=name,
            scenario=a.scenario,
            params=a.params,
            target=a.target,
            ranks=a.ranks,
        )
        for name in ANCHOR_JOBS
    ]


def distinct_jobs(jobs: Iterable[PlannedJob]) -> list[PlannedJob]:
    """Return `jobs` in order, keeping only the first job of each job id. Jobs
    whose criteria name one `baseline_target` each list its baseline cells, so
    callers that run or write jobs use this to run each cell once. Raises nothing."""
    first: dict[str, PlannedJob] = {}
    for job in jobs:
        first.setdefault(job.spec.job_id, job)
    return list(first.values())


def _planned(
    plan: QualificationPlan, site: SiteProfile | None
) -> list[tuple[int, PlannedJob]]:
    """Return what `expand` returns for a plan with no other `validate_plan`
    error, each job with the index of its plan job."""
    paths, _ = _target_paths(plan, site)
    passes = [_passes(plan, job, paths, site) for job in plan.jobs]
    return [
        (i, planned)
        for r in range(max(map(len, passes)))
        for i, job_passes in enumerate(passes)
        if r < len(job_passes)
        for planned in job_passes[r]
    ]


def _passes(
    plan: QualificationPlan,
    job: PlanJob,
    paths: Mapping[str, str],
    site: SiteProfile | None,
) -> list[list[PlannedJob]]:
    """Return the planned jobs of each repeat of `job`, one list per repeat index."""
    cells = []
    for params, ranks in job_cells(plan, job):
        assert ranks is not None  # validate_plan rejects a job with no ranks
        cells.append((_canonical_params(job.scenario, params), ranks))
    repeat = job.repeat if "repeat" in job.model_fields_set else plan.defaults.repeat
    baselines = (c.baseline_target for c in plan.criteria if c.job == job.name)
    targets = [job.target, *dict.fromkeys(b for b in baselines if b is not None)]
    neighbor = job.neighbor
    if neighbor is not None:
        dumped = _canonical_params(neighbor.scenario, neighbor.params)
        neighbor = neighbor.model_copy(update={"params": dumped})
    return [
        [
            PlannedJob(
                job.name,
                target,
                JobSpec(
                    job_id=job_id_of(job.scenario, params, target, ranks, r, neighbor),
                    scenario=job.scenario,
                    params=params,
                    target=_resolve(paths, target),
                    ranks=ranks,
                    repeat_index=r,
                    neighbor=_resolved(paths, _capped(site, neighbor, target)),
                    cache_drop=None if site is None else site.cache_drop,
                    promises=_declared(site, target, neighbor),
                ),
            )
            for params, ranks in cells
            for target in targets
        ]
        for r in range(repeat)
    ]


def _canonical_params(scenario: str, params: Mapping[str, Any]) -> dict[str, Any]:
    """Return `params` dumped by `scenario`'s model the way `job_id_of` hashes them."""
    parsed: BaseModel = load_scenario(scenario).Params.model_validate(params)
    return parsed.model_dump(mode="json", exclude_unset=True)


def _resolved(
    paths: Mapping[str, str], neighbor: NeighborSpec | None
) -> NeighborSpec | None:
    """Return `neighbor` with the paths of its target names."""
    if neighbor is None or neighbor.target is None:
        return neighbor
    return neighbor.model_copy(update={"target": _resolve(paths, neighbor.target)})


def _declared(
    site: SiteProfile | None, target: str | list[str], neighbor: NeighborSpec | None
) -> list[Property] | None:
    """Return the properties that `site` declares, in the `promises` of its mounts,
    for every plan target name of `target` and of `neighbor`'s own targets, in the
    order of `Property`, or None when no property is declared for all of them. A
    property between two clients depends on both mounts, so one target without it
    takes it from the job."""
    if site is None:
        return None
    names = [*_names(target)]
    if neighbor is not None and neighbor.target is not None:
        names += _names(neighbor.target)
    mounts = [site.mount(name) for name in names]
    common = [
        p
        for p in get_args(Property)
        if all(m is not None and p in (m.promises or ()) for m in mounts)
    ]
    return common or None


def _capped(
    site: SiteProfile | None, neighbor: NeighborSpec | None, target: str | list[str]
) -> NeighborSpec | None:
    """Return `neighbor`, beside a victim on the plan target names `target`, with
    the `qos_cap_bps` of its one target's mount in `site` when it has none."""
    if site is None or neighbor is None or neighbor.qos_cap_bps is not None:
        return neighbor
    names = set(_names(target if neighbor.target is None else neighbor.target))
    mount = site.mount(names.pop()) if len(names) == 1 else None
    if mount is None or mount.qos_cap_bps is None:
        return neighbor
    return neighbor.model_copy(update={"qos_cap_bps": mount.qos_cap_bps})
