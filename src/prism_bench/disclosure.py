# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The disclosure of a report: what its records held fixed and what a reader needs
to judge them beside another site's, as the `prism.disclosure/v1` document that
`build_disclosure` makes from the records."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Final, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

from prism_bench.record import Property, RunRecord
from prism_bench.scenarios.coord import MountClass, mount_class
from prism_bench.units import format_exact_size

NOT_RECORDED: Final = "not recorded"
_IDLE: Mapping[bool | None, Literal["true", "false", "unknown"]] = {
    True: "true",
    False: "false",
    None: "unknown",
}


class _Model(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", validate_by_name=True, serialize_by_alias=True
    )


class Site(_Model):
    """The distinct launchers, ranks per node, and node counts of the records."""

    launchers: list[str]
    ranks_per_node: list[int]
    nodes: list[int]


class SystemFacts(_Model):
    """One storage system, the records' targets that share one mount source.
    `mount_options` holds the mount options that every target and every node that
    resolved the mount shares. `effective_options` holds the effective NFS options
    that every node of every record shares, None unless every node of every record
    recorded them. `options_differ` names each option of either map that some
    target or node that recorded the map holds with another value or not at all.
    `nodes` counts the distinct hosts of the records with a target there, and the
    client facts are the distinct values their nodes reported, empty when none
    did, so a record with a target list gives each of its systems all its nodes.
    `declared_promises` holds each property that a record with a target there took
    as declared (`RunRecord.declared_promises`), in the order of `Property`, so a
    reader can tell a promise the site declared from one of the mount class."""

    source: str
    fs_type: str
    mount_class: MountClass
    mount_options: dict[str, str]
    effective_options: dict[str, str] | None
    options_differ: list[str]
    nodes: int
    kernels: list[str]
    cpu_models: list[str]
    cpus: list[int]
    mem_total_bytes: list[int]
    declared_promises: list[Property] = []


class Overlap(_Model):
    """Two runs on one storage system whose windows overlap: `first` started
    first, and both ran for `overlap_s` seconds."""

    system: str
    first: str
    second: str
    overlap_s: float


class Disclosure(_Model):
    """The `prism.disclosure/v1` document. `versions` are the records' distinct
    PRISM versions, and `builds` and `bundles` their distinct source and bundle
    digests, `not recorded` standing for a missing one.
    `schedule` lists every overlap of two runs on one system among the
    `schedule_checked` records, and `idle` counts their `client_idle` values."""

    schema_: Literal["prism.disclosure/v1"] = Field(
        default="prism.disclosure/v1", alias="schema"
    )
    versions: list[str]
    builds: list[str]
    bundles: list[str]
    site: Site
    systems: list[SystemFacts]
    schedule: list[Overlap]
    schedule_checked: int
    idle: dict[Literal["true", "false", "unknown"], int]


def build_disclosure(records: Sequence[RunRecord]) -> Disclosure:
    """Return the disclosure of `records`. Raises nothing."""
    by_source: dict[str, list[tuple[RunRecord, int]]] = {}
    for r in records:
        for index, t in enumerate(r.targets or [r.target]):
            by_source.setdefault(t.mount_source, []).append((r, index))
    idle = Counter(_IDLE[r.client_idle] for r in records)
    return Disclosure(
        versions=sorted({r.tool.version for r in records}),
        builds=_distinct(r.tool.source_digest for r in records),
        bundles=_distinct(r.tool.bundle_digest for r in records),
        site=Site(
            launchers=sorted({r.ranks.launcher for r in records}),
            ranks_per_node=sorted({r.ranks.ranks_per_node for r in records}),
            nodes=sorted({r.ranks.num_nodes for r in records}),
        ),
        systems=[_system(source, on) for source, on in sorted(by_source.items())],
        schedule=[
            o
            for source, on in sorted(by_source.items())
            for o in overlaps(source, list({r.run_id: r for r, _ in on}.values()))
        ],
        schedule_checked=len(records),
        idle={k: idle[k] for k in _IDLE.values()},
    )


def overlaps(system: str, records: Sequence[RunRecord]) -> list[Overlap]:
    """Return each pair of `records`, the runs on `system`, whose windows
    overlap, by start time. Windows that only touch do not overlap."""
    ordered = sorted(records, key=lambda r: (r.started_at, r.run_id))
    found = []
    for k, a in enumerate(ordered):
        for b in ordered[k + 1 :]:
            if b.started_at >= a.finished_at:
                break
            shared = min(a.finished_at, b.finished_at) - b.started_at
            found.append(
                Overlap(
                    system=system,
                    first=a.run_id,
                    second=b.run_id,
                    overlap_s=shared.total_seconds(),
                )
            )
    return found


def text_rows(d: Disclosure) -> list[tuple[str, str]]:
    """Return the disclosure block of the text report and the evidence page as
    `(name, value)` rows, a continued value under an empty name."""
    site = d.site
    rows = [
        ("versions", _words(d.versions)),
        ("builds", _words(d.builds)),
        ("bundles", _words(d.bundles)),
        (
            "site",
            "; ".join(
                [
                    f"launchers {_words(site.launchers)}",
                    f"ranks per node {_words(site.ranks_per_node)}",
                    f"nodes {_words(site.nodes)}",
                ]
            ),
        ),
    ]
    for s in d.systems:
        effective = NOT_RECORDED
        if s.effective_options is not None:
            effective = _options(s.effective_options)
        clients = [
            f"nodes {s.nodes}",
            f"kernels {_words(s.kernels)}",
            f"cpu models {_words(s.cpu_models)}",
            f"cpus {_words(s.cpus)}",
            f"memory {_words(map(format_exact_size, s.mem_total_bytes))}",
        ]
        # Only a system with a declaration gets the row, so every other report
        # keeps its lines.
        declared = [("", f"declared promises {', '.join(s.declared_promises)}")]
        rows += [
            ("system", f"{s.source} {s.fs_type} ({s.mount_class})"),
            *(declared if s.declared_promises else []),
            ("", f"mount options {_options(s.mount_options)}"),
            ("", f"effective options {effective}"),
            ("", f"options that differ {', '.join(s.options_differ) or 'none'}"),
            ("", "; ".join(clients)),
        ]
    schedule = [
        f"overlaps {len(d.schedule)}",
        f"records compared {d.schedule_checked}",
        f"systems {len(d.systems)}",
    ]
    rows.append(("schedule", "; ".join(schedule)))
    rows += [
        ("", f"{o.first} and {o.second} ran together {o.overlap_s:.1f} s on {o.system}")
        for o in d.schedule
    ]
    idle = ", ".join(f"{k} {n}" for k, n in d.idle.items())
    rows.append(("idle", f"client_idle {idle}"))
    return rows


def _system(source: str, on: Sequence[tuple[RunRecord, int]]) -> SystemFacts:
    """Return the facts of the system at `source` from `on`, each record with a
    target there and that target's index."""
    targets = [(r.targets or [r.target])[index] for r, index in on]
    views = [
        f.mounts[index] if index < len(f.mounts) else None
        for r, index in on
        for f in r.node_facts or []
    ]
    mounts = [m for m in views if m is not None]
    mount_options, differ = _shared(
        [t.mount_options for t in targets] + [m.options for m in mounts]
    )
    effective = [m.effective_options for m in mounts if m.effective_options is not None]
    effective_options = None
    if effective:
        shared, more = _shared(effective)
        differ |= more
        if all(r.node_facts for r, _ in on) and len(effective) == len(views):
            effective_options = shared
    facts = [f for r, _ in on for f in r.node_facts or []]
    return SystemFacts(
        source=source,
        fs_type=targets[0].fs_type,
        mount_class=mount_class(targets[0].fs_type),
        mount_options=mount_options,
        effective_options=effective_options,
        options_differ=sorted(differ),
        nodes=len({h for r, _ in on for h in r.ranks.nodes}),
        kernels=sorted({f.kernel for f in facts if f.kernel}),
        cpu_models=sorted({f.cpu_model for f in facts if f.cpu_model}),
        declared_promises=[
            p
            for p in get_args(Property)
            if any(p in (r.declared_promises or ()) for r, _ in on)
        ],
        cpus=sorted({f.cpus for f in facts if f.cpus}),
        mem_total_bytes=sorted({f.mem_total_bytes for f in facts if f.mem_total_bytes}),
    )


def _shared(maps: Sequence[Mapping[str, str]]) -> tuple[dict[str, str], set[str]]:
    """Return the pairs that every map of `maps` holds, and the names of the
    other options."""
    first, *rest = maps
    shared = {k: v for k, v in first.items() if all(m.get(k) == v for m in rest)}
    return shared, {k for m in maps for k in m} - shared.keys()


def _distinct(values: Iterable[str | None]) -> list[str]:
    return sorted({NOT_RECORDED if v is None else v for v in values})


def _words(values: Iterable[object]) -> str:
    return ", ".join(map(str, values)) or NOT_RECORDED


def _options(options: Mapping[str, str]) -> str:
    return (
        ",".join(f"{k}={v}" if v else k for k, v in sorted(options.items())) or "none"
    )
