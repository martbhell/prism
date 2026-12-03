# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`JobSpec`, one job as a `job.json` file holds it, the model `prism run --job`
reads and a planner writes, `NeighborSpec`, the noisy neighbor a job may run beside
its scenario, `QualificationPlan`, the `prism.plan/v1` document `plan expand`
turns into JobSpecs, its `AnchorSpec`, and the `CRITERION_METRICS`,
`SEMANTICS_FIELDS`, and `UNITS` a criterion names."""

from collections.abc import Mapping
from typing import Annotated, Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator

from prism_bench.properties import Property
from prism_bench.units import PositiveBps, PositiveSeconds, Seconds


class NeighborSpec(BaseModel):
    """A second load that runs inside the job, on `ranks` of the job's ranks, while
    the job's own scenario, the victim, runs on the rest. The neighbor runs
    `scenario` with `params` against `target`, the victim's target when None.
    `separate_nodes` gives the neighbor its own nodes, and `same_nodes` gives it the
    same share of every node. The victim starts `lead_s` after the neighbor, and the
    neighbor runs `tail_s` past the victim's `duration_s`. `qos_cap_bps` is the
    target's QoS cap, which the record compares with the neighbor's throughput.
    Every number is finite. Unknown fields fail validation."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    ranks: Annotated[int, Field(ge=1)]
    scenario: str
    params: dict[str, Any] = {}
    target: str | list[str] | None = None
    placement: Literal["separate_nodes", "same_nodes"] = "separate_nodes"
    lead_s: PositiveSeconds = 1.0
    tail_s: Seconds = 1.0
    qos_cap_bps: PositiveBps | None = None


class JobSpec(BaseModel):
    """One job: run `scenario` with `params` on `ranks` ranks against the directory
    `target`, or against a target list, whose node k uses `target[k % len(target)]`.
    A path repeated in the list gets more nodes. `job_id` is the key the run record
    carries so a reader can match the record to its job, and `repeat_index` counts
    this job's repeats from 0. With `neighbor`, the neighbor takes `neighbor.ranks`
    of the `ranks` and the scenario runs on the rest. `anchor` marks the plan
    anchor's run before every other job, `start`, or after them, `end`, and is
    None for every other job.

    `params` stay unvalidated until the run checks them against the scenario.
    Each target may hold `${VAR}` references, which each rank expands from its own
    environment. `cache_drop` is the site profile's argv that one rank of each node
    runs before each phase that any rank on that node runs `cold`, None without a
    site. `promises` holds the POSIX properties that the site profile declares for
    every target of the job, the victim's and the neighbor's, in the `promises` of
    their mounts, None when it declares none. Unknown fields fail validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    job_id: str
    scenario: str
    params: dict[str, Any]
    target: str | list[str]
    ranks: int
    repeat_index: int
    neighbor: NeighborSpec | None = None
    cache_drop: Annotated[list[str], Field(min_length=1)] | None = None
    promises: Annotated[list[Property], Field(min_length=1)] | None = None
    anchor: Literal["start", "end"] | None = None


class PlanDefaults(BaseModel):
    """The `params`, `ranks`, and `repeat` a plan's jobs take when they leave them
    unset. Unknown fields fail validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    params: dict[str, Any] = {}
    ranks: PositiveInt | None = None
    repeat: PositiveInt = 1


class PlanJob(BaseModel):
    """One named job of a plan: run `scenario` with `params` on `ranks` ranks against
    the plan target named `target`, or a list of target names, `repeat` times. No
    two jobs of a plan share a `name`, which `validate_plan` checks.
    `matrix` maps a param name, or `ranks`, to the values to sweep, and the job runs
    once per combination. A matrix value wins over `params` and `ranks`, and a job
    key wins over the plan defaults, param by param. `neighbor` runs beside the job
    as in a JobSpec, with target names in `neighbor.target`. Unknown fields fail
    validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    scenario: str
    params: dict[str, Any] = {}
    target: str | list[str]
    ranks: PositiveInt | None = None
    matrix: dict[str, Annotated[list[Any], Field(min_length=1)]] = {}
    repeat: PositiveInt = 1
    neighbor: NeighborSpec | None = None

    @field_validator("matrix")
    @classmethod
    def _rank_axis(cls, matrix: dict[str, list[Any]]) -> dict[str, list[Any]]:
        if not all(type(r) is int and r >= 1 for r in matrix.get("ranks", [])):
            raise ValueError("matrix ranks must be positive integers")
        return matrix


Plane = Literal[
    "workspace", "environment", "record", "coordination", "artifact", "lifecycle"
]


class Criterion(BaseModel):
    """A bound on one metric of one phase of a job: `metric op value unit`, checked
    on the `aggregate` of the metric over the job's repeats, on runs whose timing is
    `good` unless `timing` is `any`. `metric` names a `CRITERION_METRICS` entry, or
    a `semantics.<property>.<field>` metric that reads the record's checks of one
    POSIX property instead of a phase field, and `unit` a `UNITS` entry of the
    same dimension, which `validate_plan` checks.

    With `baseline_target`, a plan target name, the criterion is an A/B check
    (docs/qualification.md): it bounds `aggregate(metric on the job's target) /
    aggregate(metric on baseline_target)`, in unit `ratio`, or with `compare`
    `difference` the first aggregate minus the second, in a unit of the metric's
    dimension. `vary` names the `mount_options` keys or `fs_type` the comparison
    means to change, `clients` permits a client difference without requiring one,
    `toolchain` permits a difference in the tool binaries the same way, and `"*"`
    accepts any mount difference, as between NFS and a FUSE mount.

    `plane` names the storage use the criterion's requirement belongs to, and
    changes no judgment. `value` is finite. Unknown fields fail validation."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    job: str
    phase: str
    metric: str
    op: Literal[">=", "<="]
    value: float
    unit: str
    aggregate: Literal["min", "median", "max"]
    timing: Literal["good", "any"] = "good"
    baseline_target: str | None = None
    compare: Literal["ratio", "difference"] = "ratio"
    vary: list[str] = []
    plane: Plane | None = None


class AnchorSpec(BaseModel):
    """The plan's anchor: one cell, `scenario` with `params` on `ranks` ranks
    against the plan target named `target`, that runs once before every other job
    of the plan and once after them, so a change of the system while the plan ran
    shows as a difference between the two runs. Unknown fields fail validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario: str
    params: dict[str, Any] = {}
    target: str
    ranks: PositiveInt


class QualificationPlan(BaseModel):
    """A qualification plan: the `jobs` to run on the named `targets`, each target
    a directory path, or null when the site profile's `mounts` give it, the
    `criteria` their records must meet, and an optional `anchor`. `intent` is the
    request in prose that the plan answers. Unknown fields fail validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_: Literal["prism.plan/v1"] = Field(alias="schema")
    name: str
    intent: str
    targets: dict[str, str | None]
    defaults: PlanDefaults = PlanDefaults()
    jobs: Annotated[list[PlanJob], Field(min_length=1)]
    criteria: list[Criterion] = []
    anchor: AnchorSpec | None = None


Dimension = Literal["rate", "op_rate", "time", "ratio", "count"]


class Unit(NamedTuple):
    """A criterion unit: its `dimension`, and the `scale` that turns a value in it
    into the record's base unit, bytes/s, ops/s, ns, a plain ratio, or a count."""

    dimension: Dimension
    scale: int


# Each metric is a phase field of the record, with `.` stepping into a block. A
# `neighbor_effect.*` metric reads the victim's `contended` phase of a neighbor job.
# A `hazards.<block>.<field>` metric reads the phase's unpromised outcomes
# (docs/metrics.md, "Unpromised hazards").
CRITERION_METRICS: Mapping[str, Dimension] = {
    "wall_ns": "time",
    "throughput_bps": "rate",
    "throughput_bps_lower": "rate",
    "throughput_steady_bps": "rate",
    "ops_per_s": "op_rate",
    "straggler_ratio": "ratio",
    "herd_ratio": "ratio",
    "latency.p50_ns": "time",
    "latency.p90_ns": "time",
    "latency.p99_ns": "time",
    "latency.p999_ns": "time",
    "latency.mean_ns": "time",
    "latency.max_ns": "time",
    "onset_latency.p50_ns": "time",
    "onset_latency.p99_ns": "time",
    "onset_latency.max_ns": "time",
    "neighbor_effect.slowdown_p99": "ratio",
    "neighbor_effect.throughput_retained": "ratio",
    "neighbor_effect.neighbor_bps": "rate",
    "hazards.append.lost": "count",
    "hazards.append.torn": "count",
    "hazards.append.duplicated": "count",
    "hazards.append.out_of_order": "count",
    "hazards.append.foreign": "count",
    "hazards.append.lost_share": "ratio",
    "hazards.stale_read.first_try_stale": "count",
    "hazards.stale_read.first_try_stale_share": "ratio",
    "hazards.stale_read.poller_spread": "ratio",
    "hazards.sqlite.busy_retries": "count",
    "hazards.sqlite.reader_busy_retries": "count",
    "hazards.sqlite.read_p99_ns": "time",
    "hazards.sqlite.read_max_ns": "time",
}

SEMANTICS_FIELDS: Mapping[str, Dimension] = {
    "violations": "count",
    "checked": "count",
    "timed_out": "count",
    "faults": "count",
    "violation_share": "ratio",
}
"""The fields of a `semantics.<property>.<field>` metric, each summed over the
record's checks of the property, with their dimensions. `faults` sums every
errno of every check, and `violation_share` is the summed violations over the
summed checked (docs/qualification.md, "Semantics criteria")."""

UNITS: Mapping[str, Unit] = {
    "B/s": Unit("rate", 1),
    "MB/s": Unit("rate", 10**6),
    "GB/s": Unit("rate", 10**9),
    "MiB/s": Unit("rate", 2**20),
    "GiB/s": Unit("rate", 2**30),
    "ops/s": Unit("op_rate", 1),
    "ns": Unit("time", 1),
    "us": Unit("time", 10**3),
    "ms": Unit("time", 10**6),
    "s": Unit("time", 10**9),
    "ratio": Unit("ratio", 1),
    "count": Unit("count", 1),
}
