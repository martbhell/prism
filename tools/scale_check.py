# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Check what each scenario's defaults give one rank and one node at a reference world.

For every registered scenario it reads the defaults, phases, and `workload.param_scale`
of `prism describe`, computes each work param's value for one rank and one node, the
ops each rank runs in each measured phase that has a window of its own, with no claim
where that count is not fixed and the same on every rank, and the entries in each
directory, and flags each value below a floor that the code or the docs set, or at a
floor that the docs measure as the defect. It also flags the world when the scenario's
`world_error` refuses the defaults there, so a default that cannot run at that world
never reads as clean. Usage:
`python tools/scale_check.py [--nodes N] [--ranks-per-node R] [--only NAME]...
[--exempt FILE]`. It prints one JSON document and exits 1 on a flag without a row in
the exemption table, `tests/fixtures/scale_exempt.json` by default.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from prism_bench.cli import describe
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.summary import IOPS_OP_BYTES, rate_metric

ROOT = Path(__file__).resolve().parents[1]
EXEMPT = ROOT / "tests" / "fixtures" / "scale_exempt.json"
# The reference world: 32 nodes of 8 ranks, 256 ranks.
NODES = 32
RANKS_PER_NODE = 8


@dataclass(frozen=True)
class Floor:
    """The least value a quantity may have, and where the code or docs set it:
    `source` is `path:line`, and `needle` is text on that line, which
    tests/unit/test_scale_check.py finds there so the citation stays true. When
    `exclusive`, the docs measure `value` itself as the defect, so a quantity must
    be above it."""

    value: float
    source: str
    needle: str
    exclusive: bool = False

    def fails(self, value: float) -> bool:
        """Return whether `value` lies below this floor, or at it when exclusive."""
        return value <= self.value if self.exclusive else value < self.value


# src/prism_bench/stats.py:92: a rank's latency p50 needs 2 samples, so a phase of
# one op per rank has no per-rank median and its rate is one op's time.
OP_SAMPLES = Floor(2, "src/prism_bench/stats.py:92", "p50 needs 2")
# src/prism_bench/record.py:1531: the ranks split a `total` param, so a share under one
# unit leaves some rank with none of the work.
UNIT_SHARE = Floor(1, "src/prism_bench/record.py:1531", "which its ranks split")
# src/prism_bench/summary.py:230: an op that moves less is bound by the cost of each
# op more than by bandwidth, so a byte rate measures per-op cost.
OP_BYTES = Floor(IOPS_OP_BYTES, "src/prism_bench/summary.py:230", "IOPS_OP_BYTES")
# src/prism_bench/scenarios/docs/checkpoint.dcp_save.md:37: DCP planning is most of a
# save of a 4 MiB and of a 64 MiB shard on a fast target, so a shard of 64 MiB or less
# times planning. src/prism_bench/scenarios/docs/checkpoint.dcp_load.md:37: planning
# is about half of a load of a 4 MiB shard, the one size that page measures, so a
# shard of 4 MiB or less times planning.
_DCP_SAVE = Floor(
    64 * 2**20,
    "src/prism_bench/scenarios/docs/checkpoint.dcp_save.md:37",
    "save at 64 MiB",
    exclusive=True,
)
_DCP_LOAD = Floor(
    4 * 2**20,
    "src/prism_bench/scenarios/docs/checkpoint.dcp_load.md:37",
    "ms at 4 MiB",
    exclusive=True,
)
SCENARIO_FLOORS: dict[tuple[str, str], Floor] = {
    ("checkpoint.dcp_save", "target_bytes"): _DCP_SAVE,
    ("checkpoint.dcp_load", "target_bytes"): _DCP_LOAD,
}
"""Floors that the benchmark page of a scenario sets for one of its params, over the
general ones."""


@dataclass(frozen=True)
class Row:
    """One quantity of one scenario at the reference world. `phase` is null for a
    param, which every measured phase uses. `verdict` is `flag` when the value fails
    its floor, `exempt` for a flag with a row in the exemption table, whose reason
    the row holds as `exemption`, `ok` when it clears it, `info` for a value with no
    floor, `no_claim` for a value the scenario does not fix, and `unset` for a param
    whose default is null.

    A param row is `no_claim` when the scenario claims no scale for the param, or
    when its scale is `total` and a phase has `ops_vary`, so the ranks that split
    it are not all the ranks. Its value is then the default itself, the most work
    any one rank can get from it. So it is a `flag` when even that fails the floor,
    and otherwise `no_claim`, since a rank's share may be smaller. A stonewalled
    phase's ops rows hold its cap, `iterations`, the same way. A phase whose op
    count varies by rank or world size (`ops_vary`), such as one where only rank 0
    saves, readers read until a writer's last version, or every rank reads every
    rank's files, has ops rows with a null value, since `iterations` then neither
    counts nor bounds each rank's ops. In a scenario with such a phase, each
    `<param>_per_node` row has a null value too, since not every rank of a node
    need run the work.

    The `world` row, one per scenario and first, holds the world's ranks. It is a
    `flag` with the scenario's `world_error` message as its `reason` when that
    refuses the defaults on the world's nodes, and `ok` otherwise. It stays a
    `flag` unless an exemption names that message as its refusal, and an exempt
    `world` row keeps the message as its `reason`."""

    scenario: str
    phase: str | None
    quantity: str
    value: float | None
    floor: float | None
    floor_source: str | None
    verdict: str
    reason: str | None = None
    exemption: str | None = None


def _is_bytes(schema: Mapping[str, Any]) -> bool:
    """Return whether a param's JSON Schema is a `ByteCount`, an int or a text
    such as `4KiB`, alone, optional, or in a list."""
    options = schema.get("anyOf", [])
    if {o.get("type") for o in options} >= {"integer", "string"}:
        return True
    nested = [*options, schema.get("items", {})]
    return any(_is_bytes(o) for o in nested if o)


def _amount(value: Any) -> float | None:
    """Return a param's amount, the least item of a list, or None for null."""
    if isinstance(value, list):
        return min(value) if value else None
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return value


def _judge(
    scenario: str, phase: str | None, quantity: str, value: float, floor: Floor | None
) -> Row:
    if floor is None:
        return Row(scenario, phase, quantity, value, None, None, "info")
    verdict = "flag" if floor.fails(value) else "ok"
    return Row(scenario, phase, quantity, value, floor.value, floor.source, verdict)


def _unclaimed(row: Row) -> Row:
    """Return `row` as `no_claim` unless it is a flag, for a value that is the most
    work a rank or node can get rather than the work it gets."""
    return (
        row if row.verdict == "flag" else Row(**{**asdict(row), "verdict": "no_claim"})
    )


def _world(
    name: str, defaults: Mapping[str, Any], nodes: int, ranks_per_node: int
) -> Row:
    """Return the `world` row of scenario `name` for `defaults` on `nodes` nodes of
    `ranks_per_node` ranks. The params are built unvalidated, as `describe` builds
    its defaults, so a scenario with a required param still gets its row."""
    world = nodes * ranks_per_node
    params = load_scenario(name).Params.model_construct(**defaults)
    refusal = params.world_error(world, (nodes, ranks_per_node))
    verdict = "ok" if refusal is None else "flag"
    return Row(name, None, "world", world, None, None, verdict, refusal)


def check(
    name: str, doc: Mapping[str, Any], nodes: int, ranks_per_node: int
) -> list[Row]:
    """Return the rows of scenario `name` whose `prism describe` document is `doc`,
    at a world of `nodes` nodes of `ranks_per_node` ranks."""
    world = nodes * ranks_per_node
    defaults = doc["defaults"]
    props = doc["params_schema"]["properties"]
    byte_rate = rate_metric(name) == "throughput_bps"
    # When the ranks' op counts vary by role, the ranks that split a `total` param
    # and the ranks of a node that run a `per_rank` one are not all the ranks.
    roles = any(phase["ops_vary"] for phase in doc["phases"])
    rows = [_world(name, defaults, nodes, ranks_per_node)]
    for param, scale in doc["workload"]["param_scale"].items():
        amount = _amount(defaults[param])
        if amount is None:
            rows.append(Row(name, None, param, None, None, None, "unset"))
            continue
        if _is_bytes(props[param]):
            floor = SCENARIO_FLOORS.get((name, param), OP_BYTES if byte_rate else None)
        else:
            floor = UNIT_SHARE if scale != "per_rank" else None
        if scale is None or (roles and scale == "total"):
            rows.append(_unclaimed(_judge(name, None, param, amount, floor)))
            continue
        rank = amount if scale == "per_rank" else amount / world
        rows.append(_judge(name, None, param, rank, floor))
        per_node = f"{param}_per_node"
        if roles:
            rows.append(Row(name, None, per_node, None, None, None, "no_claim"))
        else:
            rows.append(_judge(name, None, per_node, rank * ranks_per_node, None))
    for phase in doc["phases"]:
        # A co-phase has `iterations` 0, since its lead's loop runs its ops, so the
        # lead's rows hold the op count of their shared window.
        if phase["kind"] != "measured" or phase["window"] is not None:
            continue
        if phase["ops_vary"]:
            for quantity in ("ops_per_rank", "ops_per_node"):
                rows.append(
                    Row(name, phase["name"], quantity, None, None, None, "no_claim")
                )
            continue
        ops = phase["iterations"]
        ops_rows = [
            _judge(name, phase["name"], "ops_per_rank", ops, OP_SAMPLES),
            _judge(name, phase["name"], "ops_per_node", ops * ranks_per_node, None),
        ]
        if phase["stonewall_ns"] is not None:
            ops_rows = [_unclaimed(r) for r in ops_rows]
        rows += ops_rows
    if isinstance(defaults.get("files_per_rank"), int) and "layout" in defaults:
        ranks = world if defaults["layout"] == "shared" else 1
        rows.append(
            _judge(
                name, None, "entries_per_dir", defaults["files_per_rank"] * ranks, None
            )
        )
    if isinstance(defaults.get("files_per_dir"), int):
        rows.append(
            _judge(name, None, "files_per_dir", defaults["files_per_dir"], None)
        )
    return rows


Key = tuple[str, str | None, str, str | None]
"""An exemption's scenario, phase, quantity, and refusal. A null phase covers every
row of the quantity, the param rows and the rows of every phase. The refusal is the
`world_error` message that the exemption of a `world` row accepts, and null for
every other quantity, so the exemption covers no world whose refusal differs."""


def load_exemptions(path: Path) -> dict[Key, str]:
    """Return the exemption table at `path`, a JSON list of rows with `scenario`,
    `phase`, `quantity`, `reason`, and for a `world` row `refusal`, keyed by
    scenario, phase, quantity, and refusal."""
    rows = json.loads(path.read_text())
    return {
        (r["scenario"], r["phase"], r["quantity"], r.get("refusal")): r["reason"]
        for r in rows
    }


def exemption(row: Row, exemptions: Mapping[Key, str]) -> Key | None:
    """Return the key of the exemption that covers `row`, its phase's or the one
    for every phase, with the row's own reason as its refusal, or None. Only a
    `world` flag has a reason of its own, its `world_error` message."""
    for key in [
        (row.scenario, row.phase, row.quantity, row.reason),
        (row.scenario, None, row.quantity, row.reason),
    ]:
        if key in exemptions:
            return key
    return None


def run(
    names: Sequence[str],
    nodes: int,
    ranks_per_node: int,
    exemptions: Mapping[Key, str],
) -> list[Row]:
    """Return every row of the scenarios `names`, each flag that has an exemption
    turned into `exempt` with the exemption's reason as its `exemption`."""
    rows = []
    for name in names:
        for row in check(name, describe(name), nodes, ranks_per_node):
            key = exemption(row, exemptions)
            if row.verdict == "flag" and key is not None:
                why = exemptions[key]
                row = Row(**{**asdict(row), "verdict": "exempt", "exemption": why})
            rows.append(row)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    """Print the JSON document and return 1 on a flag without an exemption, else 0."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=NODES, help="nodes in the world")
    parser.add_argument(
        "--ranks-per-node", type=int, default=RANKS_PER_NODE, help="ranks on each node"
    )
    parser.add_argument(
        "--only", action="append", choices=sorted(REGISTRY), help="check this scenario"
    )
    parser.add_argument(
        "--exempt", type=Path, default=EXEMPT, help="the exemption table to apply"
    )
    args = parser.parse_args(argv)
    if args.nodes < 1 or args.ranks_per_node < 1:
        parser.error("--nodes and --ranks-per-node must be at least 1")
    rows = run(
        args.only or sorted(REGISTRY),
        args.nodes,
        args.ranks_per_node,
        load_exemptions(args.exempt),
    )
    flags = [r for r in rows if r.verdict == "flag"]
    doc = {
        "world": {
            "nodes": args.nodes,
            "ranks_per_node": args.ranks_per_node,
            "ranks": args.nodes * args.ranks_per_node,
        },
        "ok": not flags,
        "flags": len(flags),
        "rows": [asdict(r) for r in rows],
    }
    print(json.dumps(doc, indent=2))
    return 1 if flags else 0


if __name__ == "__main__":
    sys.exit(main())
