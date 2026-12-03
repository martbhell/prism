# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The `prism list`, `describe`, and `env` requirements documents, and `prism run`
usage errors, its `--json` record, the `job_id` a `--job` run records, and the
params `--profile quick` sets."""

import inspect
import json
import math
import shutil
import sys
from importlib import resources
from pathlib import Path
from typing import Any

import pytest
from support.fakes import run_on_fake_clock

from prism_bench import runner
from prism_bench.cli import describe, main
from prism_bench.scenarios import REGISTRY, load_scenario


def test_env_requirements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name, path=None: None)
    monkeypatch.setitem(sys.modules, "numpy", None)
    # An empty PATH also hides nvidia-smi from the gpu probe.
    monkeypatch.setenv("PATH", str(tmp_path))
    assert main(["env", "--json"]) == 0
    env = json.loads(capsys.readouterr().out)
    assert sorted(env["requirements"]) == [
        "conda",
        "direct_io",
        "fio",
        "fsspec",
        "git",
        "gpu",
        "numpy",
        "root",
        "torch",
    ]
    assert (env["requirements"]["fio"], env["requirements"]["gpu"]) == (False, False)
    assert env["requirements"]["conda"] is False
    assert env["requirements"]["numpy"] is False
    assert env["requirements"]["direct_io"] is None


def test_env_says_when_the_gpu_probe_gives_no_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An `nvidia-smi -L` that gives no answer within `GPU_PROBE_S`, here 0.3 s, as
    on a node whose GPU fell off the bus, leaves `gpu` unknown in `prism env` and
    says so on stderr, rather than reading as a host without a GPU."""
    fake = tmp_path / "nvidia-smi"
    fake.write_text("#!/bin/sh\nexec /bin/sleep 30\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(runner, "GPU_PROBE_S", 0.3)
    assert main(["env", "--json"]) == 0
    out = capsys.readouterr()
    said = (
        "prism: nvidia-smi -L gave no answer within 0.3 s, "
        "so whether this host has a GPU is unknown\n"
    )
    assert (json.loads(out.out)["requirements"]["gpu"], out.err) == (None, said)


def test_list_scenarios(capsys: pytest.CaptureFixture[str]) -> None:
    """`prism list` names every registered scenario, each with a benchmark page, and
    summarizes each by the first line of its class docstring."""
    assert main(["list", "--json"]) == 0
    scenarios = json.loads(capsys.readouterr().out)["scenarios"]
    assert [e["name"] for e in scenarios] == sorted(REGISTRY)
    rows = {e["name"]: e for e in scenarios}
    pages = resources.files("prism_bench.scenarios") / "docs"
    assert all((pages / f"{name}.md").is_file() for name in rows)
    for name, row in rows.items():
        cls = load_scenario(name)
        assert row["summary"] == (inspect.getdoc(cls) or "").splitlines()[0]
        assert row["version"] == cls.version
        assert row["requires"] == sorted(cls.requires)
    assert list(rows["checkpoint.dcp_load"].items()) == [
        ("name", "checkpoint.dcp_load"),
        ("summary", "Load a DCP checkpoint into the state dict sharded as saved."),
        ("version", 9),
        ("requires", ["numpy", "torch"]),
    ]


def test_describe_selftest_sleep(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["describe", "selftest.sleep", "--json"]) == 0
    describe = json.loads(capsys.readouterr().out)
    assert list(describe) == [
        "version",
        "params_schema",
        "defaults",
        "phases",
        "metrics",
        "requires",
        "workload",
    ]
    assert describe["version"] == 2
    assert describe["phases"] == [
        {
            "name": "sleep",
            "kind": "measured",
            "cache": "as-is",
            "iterations": 1000,
            "stonewall_ns": None,
            "window": None,
            "aligned_start": False,
            "ops_vary": False,
        }
    ]


def test_describe_reports_each_scenario_version() -> None:
    """`prism describe` gives the `scenario_version` that the scenario's records
    hold."""
    for name in REGISTRY:
        assert describe(name)["version"] == load_scenario(name).version, name


@pytest.mark.parametrize(
    ("name", "op_unit", "synchronized", "param", "scale"),
    [
        (
            "checkpoint.dcp_load",
            "one rank's load of its shards of one checkpoint",
            True,
            "target_bytes",
            "per_rank",
        ),
        (
            "checkpoint.dcp_load_full",
            "one rank's load of a whole checkpoint",
            True,
            "target_bytes",
            None,
        ),
        (
            "checkpoint.torch_load",
            "one rank's load of a whole checkpoint file",
            False,
            "target_bytes",
            None,
        ),
        ("data.read", "one whole-file read", False, "files_per_rank", "per_rank"),
        ("metadata.create", "one file create", False, "files_per_rank", "per_rank"),
        (
            "checkpoint.dcp_save",
            "one rank's part in the save of one checkpoint",
            True,
            "target_bytes",
            "per_rank",
        ),
        (
            "checkpoint.torch_save",
            "one rank's save of a whole checkpoint file",
            False,
            "target_bytes",
            None,
        ),
    ],
)
def test_describe_states_what_an_op_is_and_how_work_scales(
    name: str, op_unit: str, synchronized: bool, param: str, scale: str | None
) -> None:
    workload = describe(name)["workload"]
    assert (workload["op_unit"], workload["synchronized"]) == (op_unit, synchronized)
    assert workload["param_scale"][param] == scale


def test_describe_shows_the_workload_of_the_defaults() -> None:
    # The default readers=1 makes a reader's read ops grow with the experimenters.
    assert describe("swarm.checkout")["workload"]["param_scale"] == {
        "experiments_per_rank": None,
        "files_per_commit": None,
        "file_size": None,
        "num_files": None,
        "total_bytes": None,
    }


@pytest.mark.parametrize(
    ("args", "kind", "message"),
    [
        pytest.param(
            ["nope.nope", "--target", "target"],
            "unknown_scenario",
            "nope.nope",
            id="unknown_scenario",
        ),
        pytest.param(
            ["selftest.sleep", "--target", "target", "--set", "nope=1"],
            "validation",
            "nope",
            id="unknown_set_key",
        ),
        pytest.param(
            ["selftest.sleep", "--job", "job.json", "--set", "ops=5"],
            "usage",
            "--job takes no --target, --set, --params, --profile, or --promise",
            id="job_with_set",
        ),
        pytest.param(
            ["selftest.sleep", "--job", "job.json", "--profile", "quick"],
            "usage",
            "--job takes no --target, --set, --params, --profile, or --promise",
            id="job_with_profile",
        ),
        pytest.param(
            ["selftest.sleep", "--job", "job.json", "--promise", "close_to_open"],
            "usage",
            "--job takes no --target, --set, --params, --profile, or --promise",
            id="job_with_promise",
        ),
        pytest.param(
            ["selftest.sleep", "--target", "target", "--promise", "posix"],
            "usage",
            "argument --promise: invalid choice: 'posix'",
            id="unknown_promise",
        ),
        pytest.param(
            ["selftest.sleep", "--target", "target", "--profile", "slow"],
            "usage",
            "argument --profile: 'slow' is not one of quick",
            id="unknown_profile",
        ),
        pytest.param(
            ["selftest.sleep", "--job", "job4.json"],
            "context_conflict",
            "job 0123456789ab runs on 4 ranks, not 1",
            id="job_ranks_mismatch",
        ),
        pytest.param(
            ["selftest.sleep", "--job", "job.json", "--target", "target"],
            "usage",
            "--job takes no --target, --set, --params, --profile, or --promise",
            id="job_with_target",
        ),
        pytest.param(
            ["metadata.create", "--job", "job.json"],
            "usage",
            "job 0123456789ab runs selftest.sleep, not metadata.create",
            id="job_other_scenario",
        ),
        pytest.param(
            ["selftest.sleep", "--job", "job_extra.json"],
            "validation",
            "invalid job: nodes: Extra inputs are not permitted",
            id="job_unknown_field",
        ),
        pytest.param(
            ["metadata.create", "--job", "job_shared.json"],
            "validation",
            "metadata layout=shared needs one target and no neighbor",
            id="shared_layout_targets",
        ),
        pytest.param(
            ["selftest.sleep", "--job", "job_same.json"],
            "validation",
            "a target list needs two distinct paths",
            id="one_distinct_target",
        ),
        pytest.param(
            ["coord.lock", "--job", "job_coord.json"],
            "validation",
            "scenario coord.lock cannot run with a neighbor, a target list, or "
            "node_sweep",
            id="target_list_scenario",
        ),
        pytest.param(
            ["selftest.sleep", "--job", "job_nb_no_duration.json"],
            "validation",
            "a neighbor job needs duration_s on the victim",
            id="neighbor_no_duration",
        ),
        pytest.param(
            ["selftest.sleep", "--job", "job_nb_fio.json"],
            "validation",
            "neighbor scenario fio.job has no duration_s",
            id="neighbor_fio",
        ),
        pytest.param(
            ["fio.job", "--job", "job_nb_fio_victim.json"],
            "validation",
            "a neighbor job needs duration_s on the victim",
            id="neighbor_fio_victim",
        ),
        pytest.param(
            ["selftest.sleep", "--job", "job_nb_workflow.json"],
            "validation",
            "scenario workflow.tar cannot run with a neighbor, a target list, or "
            "node_sweep",
            id="neighbor_workflow",
        ),
        pytest.param(
            ["selftest.sleep", "--job", "job_nb_sweep.json"],
            "validation",
            "node_sweep cannot run in a neighbor job",
            id="neighbor_node_sweep",
        ),
        pytest.param(
            ["selftest.sleep", "--job", "job_nb_ranks.json"],
            "validation",
            "neighbor.ranks must be below ranks",
            id="neighbor_ranks",
        ),
        pytest.param(
            ["selftest.sleep", "--job", "job_nb_endless_lead.json"],
            "validation",
            "invalid job: neighbor.lead_s: Input should be a finite number",
            id="neighbor_endless_lead",
        ),
        pytest.param(
            ["selftest.sleep", "--job", "job_nb_sets_duration.json"],
            "validation",
            "the runner sets the neighbor's duration_s",
            id="neighbor_sets_duration",
        ),
        pytest.param(
            ["selftest.sleep", "--job", "job_nb_two_measured.json"],
            "validation",
            "a neighbor job needs one measured phase per scenario",
            id="neighbor_two_measured",
        ),
        pytest.param(
            ["metadata.create", "--job", "job_nb_shared_layout.json"],
            "validation",
            "metadata layout=shared needs one target and no neighbor",
            id="neighbor_shared_layout",
        ),
        pytest.param(
            ["selftest.sleep", "--job", "job_drop.json"],
            "validation",
            "invalid job: cache_drop: List should have at least 1 item after "
            "validation, not 0",
            id="empty_cache_drop",
        ),
        pytest.param(
            ["metadata.stat", "--target", "target", "--set", "fsync_dir=true"],
            "validation",
            "fsync_dir: Extra inputs are not permitted",
            id="stat_fsync_dir",
        ),
        # python_import builds no tree, so it takes no tree param.
        pytest.param(
            ["workflow.python_import", "--target", "target", "--set", "num_files=4"],
            "validation",
            "num_files: Extra inputs are not permitted",
            id="python_import_num_files",
        ),
        pytest.param(
            ["metadata.stat", "--target", "target", "--set", "hot=true"],
            "validation",
            "hot needs layout=shared",
            id="stat_hot_per_rank",
        ),
        pytest.param(
            ["metadata.stat", "--target", "target", "--set", "hot=true"]
            + ["--set", "layout=shared", "--set", "stat_peer=1"],
            "validation",
            "stat_peer needs hot=false",
            id="stat_hot_peer",
        ),
        pytest.param(
            ["metadata.list", "--target", "target", "--set", "tree_depth=1"]
            + ["--set", "layout=shared"],
            "validation",
            "tree_depth needs layout=per_rank",
            id="list_tree_shared",
        ),
        pytest.param(
            ["coord.visibility", "--target", "target", "--set", "poll=scandir"],
            "validation",
            "poll=scandir needs duration_s=null, with rounds as the run's length, "
            "because every round's file stays and each listing grows by one file "
            "per round",
            id="visibility_scandir_stonewall",
        ),
        pytest.param(
            ["coord.visibility", "--target", "target", "--set", "poll=dir_mtime"],
            "validation",
            "poll=dir_mtime needs duration_s=null, with rounds as the run's length, "
            "because every round's file stays and each listing grows by one file "
            "per round under event=create",
            id="visibility_dir_mtime_stonewall",
        ),
        pytest.param(
            ["data.write", "--target", "target", "--set", "io_mode=direct"]
            + ["--set", "block_size=1000"],
            "validation",
            "io_mode=direct needs multiples of 4096 bytes, not block_size=1000",
            id="data_write_unaligned_direct",
        ),
        pytest.param(
            ["agent.session", "--target", "target", "--set", "commit=true"]
            + ["--set", "start_method=git_worktree", "--set", "scratch_target=/tmp"],
            "validation",
            "commit=true needs scratch_target=null",
            id="agent_commit_scratch",
        ),
        pytest.param(
            ["agent.session", "--target", "target", "--set", "share=file"]
            + ["--set", "zipf_s=1.1"],
            "validation",
            "zipf_s > 0 needs share other than file, which sends every pick to one file",
            id="agent_file_zipf",
        ),
        pytest.param(
            ["agent.session", "--target", "target", "--set", "commit=true"],
            "validation",
            "commit=true needs start_method=git_worktree",
            id="agent_commit_copy",
        ),
        pytest.param(
            ["agent.session", "--target", "target", "--set", "share=tree"]
            + ["--set", "start_method=untar"],
            "validation",
            "share=tree needs start_method=copy",
            id="agent_tree_untar",
        ),
        pytest.param(
            ["agent.session", "--target", "target", "--set", "share_group=6"],
            "validation",
            "share_group needs share other than private",
            id="agent_group_private",
        ),
        pytest.param(
            ["agent.session", "--target", "target", "--set", 'probes=["rename"]'],
            "validation",
            "probes rename and unlink need create, which makes their names",
            id="agent_probe_rename_alone",
        ),
        pytest.param(
            ["agent.session", "--target", "target"]
            + ["--set", 'probes=["stat","stat"]'],
            "validation",
            "probes lists stat twice",
            id="agent_probe_twice",
        ),
        pytest.param(
            ["agent.session", "--target", "target", "--set", 'probes=["rmdir"]'],
            "validation",
            "probes rmdir needs mkdir, which makes its directories",
            id="agent_probe_rmdir_alone",
        ),
        pytest.param(
            ["agent.session", "--target", "target", "--set", "episodes=2"],
            "validation",
            "episodes > 1 needs cleanup=true",
            id="agent_episodes_no_cleanup",
        ),
        pytest.param(
            ["agent.session", "--target", "target", "--set", "share=tree"]
            + ["--set", "cleanup=true"],
            "validation",
            "cleanup=true needs share=private",
            id="agent_cleanup_tree",
        ),
        pytest.param(
            ["agent.session", "--target", "target", "--set", "git_status=true"],
            "validation",
            "git_status=true needs start_method=git_worktree",
            id="agent_git_status_copy",
        ),
        pytest.param(
            ["agent.session", "--target", "target", "--set", "memory_files=2"],
            "validation",
            "memory_files needs memory_scan=true",
            id="agent_memory_files_no_scan",
        ),
        pytest.param(
            ["swarm.board", "--target", "target", "--set", "flushes=30"]
            + ["--set", "flush_interval_ms=120000"],
            "validation",
            "timeout_s must cover flushes * flush_interval_ms plus two poll intervals, "
            "so readers outlive the writer",
            id="swarm_board_timeout",
        ),
        pytest.param(
            ["swarm.board", "--target", "target", "--set", "writer_fd=held"],
            "validation",
            "writer_fd=held needs publish=append, because a writer that holds its fd "
            "open appends to one file and never replaces or truncates it",
            id="swarm_board_held_replace",
        ),
        pytest.param(
            ["swarm.board", "--target", "target", "--set", "change=same_size"],
            "validation",
            "change=same_size keeps every generation's size, so check=size never sees "
            "a new one; set check=digest",
            id="swarm_board_same_size_stat",
        ),
        pytest.param(
            ["swarm.board", "--target", "target", "--set", "change=shrink"]
            + ["--set", "publish=append"],
            "validation",
            "change=shrink needs publish rewrite, replace, or copyfile, since append "
            "only adds posts",
            id="swarm_board_shrink_append",
        ),
        pytest.param(
            ["swarm.board", "--target", "target", "--set", "key_dirs=2"],
            "validation",
            "key_dirs must be at most boards (1), so every directory holds a board",
            id="swarm_board_key_dirs",
        ),
        pytest.param(
            ["swarm.sqlite", "--target", "target", "--set", "share=file"],
            "validation",
            "share=file needs journal=delete, since WAL readers share memory on one host",
            id="sqlite_file_wal",
        ),
        pytest.param(
            ["swarm.publish", "--target", "target", "--set", "durability=none"],
            "validation",
            "swarm.publish needs durability close or fsync, since a receipt must "
            "follow the close of every file it names",
            id="publish_durability_none",
        ),
        pytest.param(
            ["coord.replace", "--target", "target", "--set", "keep_versions=1"],
            "validation",
            "keep_versions needs unit=tree",
            id="replace_keep_file",
        ),
        pytest.param(
            ["coord.replace", "--target", "target", "--set", "unit=tree"]
            + ["--set", "mutate=none", "--set", "keep_versions=0"],
            "validation",
            "keep_versions needs mutate=swap",
            id="replace_keep_none",
        ),
        pytest.param(
            ["coord.replace", "--target", "target"]
            + ["--set", "replace_interval_ms=60000"],
            "validation",
            "timeout_s must cover replaces * replace_interval_ms, or readers stop "
            "before the last version",
            id="replace_interval_timeout",
        ),
        pytest.param(
            ["coord.replace", "--target", "target", "--set", "unit=tree"]
            + ["--set", "lookup=stat", "--set", "duration_s=1"],
            "validation",
            "lookup=stat needs unit=file",
            id="replace_lookup_tree",
        ),
        pytest.param(
            ["coord.replace", "--target", "target", "--set", "lookup=open"],
            "validation",
            "lookup=open needs duration_s, since a stat or an open shows no version, "
            "so a reader cannot follow the writers to their last one",
            id="replace_lookup_no_duration",
        ),
        pytest.param(
            ["coord.replace", "--target", "target", "--set", "unit=tree"]
            + ["--set", "holder=writer_node"],
            "validation",
            "holder=writer_node needs unit=file",
            id="replace_holder_tree",
        ),
        pytest.param(
            ["coord.replace", "--target", "target", "--set", "lookup=stat"]
            + ["--set", "duration_s=1", "--set", "holder=reader_node"],
            "validation",
            "holder=reader_node needs lookup read or open, since a stat holds no "
            "file open",
            id="replace_reader_holder_stat",
        ),
        pytest.param(
            ["coord.lock", "--target", "nope", "--set", "hold_ms=-1"],
            "validation",
            "invalid params for coord.lock: hold_ms: Input should be greater than or "
            "equal to 0",
            id="lock_hold_negative",
        ),
        pytest.param(
            ["selftest.sleep", "--target", "target", "--set", "duration_s=Infinity"],
            "validation",
            "invalid params for selftest.sleep: duration_s: Input should be a finite "
            "number",
            id="endless_duration",
        ),
        pytest.param(
            ["selftest.sleep", "--target", "target", "--set", "duration_s=1e300"],
            "validation",
            "invalid params for selftest.sleep: duration_s: Input should be less than "
            "or equal to 1000000",
            id="overflowing_duration",
        ),
        pytest.param(
            ["swarm.state", "--target", "target", "--set", "zipf_s=1e300"],
            "validation",
            "invalid params for swarm.state: zipf_s: Input should be less than or "
            "equal to 16",
            id="overflowing_zipf",
        ),
        pytest.param(
            ["agent.session", "--target", "target", "--set", "think_ms=2000000"]
            + ["--set", "think_scale=1000"],
            "validation",
            "think_ms * think_scale must be at most 1000000000",
            id="agent_think_product",
        ),
        pytest.param(
            ["swarm.eventlog", "--target", "target", "--set", "records_per_s=1e-300"],
            "validation",
            "records_per_s must be 0 or at least records_per_call / 1000000",
            id="eventlog_rate_below_one_call_per_wait",
        ),
        pytest.param(
            ["coord.lock", "--target", "nope", "--set", "hold_ms=60001"],
            "validation",
            "invalid params for coord.lock: hold_ms: Input should be less than or "
            "equal to 60000",
            id="lock_hold_over_a_minute",
        ),
        pytest.param(
            ["coord.lock", "--target", "nope", "--set", "procs_per_rank=4"]
            + ["--set", "ops_per_rank=2"],
            "validation",
            "invalid params for coord.lock: Value error, procs_per_rank must not "
            "exceed ops_per_rank, got 4 and 2, so every process takes the lock",
            id="lock_procs_over_ops",
        ),
        pytest.param(
            ["coord.lock", "--target", "nope", "--set", "procs_per_rank=2"]
            + ["--set", "lock_kind=excl_file"],
            "validation",
            "invalid params for coord.lock: Value error, procs_per_rank above 1 "
            "needs lock_kind fcntl or flock, because a forked excl_file holder that "
            "dies keeps lock-<i>.held and stalls every other contender",
            id="lock_procs_excl_file",
        ),
        pytest.param(
            ["coord.append", "--target", "nope", "--set", "procs_per_rank=8"]
            + ["--set", "records_per_rank=4"],
            "validation",
            "invalid params for coord.append: Value error, procs_per_rank must not "
            "exceed records_per_rank, got 8 and 4, so every process appends at least "
            "one record",
            id="append_procs_over_records",
        ),
        pytest.param(
            ["coord.append", "--target", "nope", "--set", "procs_per_rank=65"],
            "validation",
            "invalid params for coord.append: procs_per_rank: Input should be less "
            "than or equal to 64",
            id="append_procs_over_64",
        ),
        pytest.param(
            ["swarm.sqlite", "--target", "nope", "--set", "sessions_per_rank=2"]
            + ["--set", "share=file", "--set", "journal=delete"],
            "validation",
            "invalid params for swarm.sqlite: Value error, sessions_per_rank above "
            "1 needs share=private or share=host",
            id="sqlite_sessions_shared_file",
        ),
        pytest.param(
            ["swarm.sqlite", "--target", "nope", "--set", "share=host"]
            + ["--set", "journal=delete"],
            "validation",
            "invalid params for swarm.sqlite: Value error, share=host needs "
            "journal=wal, the journal whose readers share memory on one host",
            id="sqlite_host_delete",
        ),
        pytest.param(
            ["swarm.sqlite", "--target", "nope", "--set", "readers_per_rank=1"],
            "validation",
            "invalid params for swarm.sqlite: Value error, readers_per_rank needs "
            "share=host",
            id="sqlite_readers_private",
        ),
        pytest.param(
            ["swarm.sqlite", "--target", "nope", "--set", "share=host"]
            + ["--set", "read_interval_ms=5"],
            "validation",
            "invalid params for swarm.sqlite: Value error, read_interval_ms needs "
            "readers_per_rank above 0",
            id="sqlite_interval_no_readers",
        ),
        pytest.param(
            ["swarm.sqlite", "--target", "nope", "--set", "sessions_per_rank=257"],
            "validation",
            "invalid params for swarm.sqlite: sessions_per_rank: Input should be less "
            "than or equal to 256",
            id="sqlite_sessions_over_256",
        ),
        pytest.param(
            ["coord.visibility", "--target", "nope", "--set", "pollers_per_rank=65"],
            "validation",
            "invalid params for coord.visibility: pollers_per_rank: Input should be "
            "less than or equal to 64",
            id="visibility_pollers_over_64",
        ),
        pytest.param(
            ["coord.visibility", "--target", "nope", "--set", "pollers_per_rank=0"],
            "validation",
            "invalid params for coord.visibility: pollers_per_rank: Input should be "
            "greater than or equal to 1",
            id="visibility_pollers_below_1",
        ),
        pytest.param(
            ["coord.visibility", "--target", "target"]
            + ["--set", "poll_interval_ms=60000"],
            "validation",
            "timeout_s must cover two poll intervals, so a poll tries at least twice "
            "before it times out, got poll_interval_ms 60000 and timeout_s 90.0",
            id="visibility_interval_timeout",
        ),
        pytest.param(
            ["agent.session", "--target", "target"]
            + ["--set", "think_dist=profile", "--set", "think_profile=x"],
            "validation",
            "think_profile x is not installed; installed: public-openhands@1",
            id="think_profile_not_installed",
        ),
        pytest.param(
            ["selftest.sleep"], "usage", "run needs --target or --job", id="no_target"
        ),
        pytest.param(
            ["selftest.sleep", "--target", "nope"],
            "usage",
            "target nope is not a directory",
            id="target_not_directory",
        ),
        pytest.param(
            ["selftest.sleep", "--target", "target", "--set", "nope"],
            "usage",
            "nope",
            id="set_without_eq",
        ),
        pytest.param(
            ["selftest.sleep", "--target", "target", "--params", "nope.json"],
            "usage",
            "nope.json",
            id="params_unreadable",
        ),
        pytest.param(
            ["selftest.sleep", "--target", "target", "--params", "nope_array.json"],
            "usage",
            "nope_array.json",
            id="params_not_object",
        ),
        pytest.param(
            ["selftest.sleep", "--target", "target", "--params", "twice.json"],
            "validation",
            "twice.json is not valid JSON: found key 'ops' twice",
            id="params_key_twice",
        ),
        pytest.param(
            ["selftest.sleep", "--job", "job_twice.json"],
            "validation",
            "job_twice.json is not valid JSON: found key 'job_id' twice",
            id="job_key_twice",
        ),
    ],
)
def test_run_usage_exits_2(
    args: list[str],
    kind: str,
    message: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "nope_array.json").write_text("[]")
    job = {
        "job_id": "0123456789ab",
        "scenario": "selftest.sleep",
        "params": {},
        "target": "target",
        "ranks": 1,
        "repeat_index": 0,
    }
    (tmp_path / "job.json").write_text(json.dumps(job))
    # JSON names each key of an object once, and json.loads keeps the last of two.
    (tmp_path / "twice.json").write_text('{"ops": 1, "ops": 2}')
    twice = json.dumps(job)[:-1] + ', "job_id": "ba9876543210"}'
    (tmp_path / "job_twice.json").write_text(twice)
    (tmp_path / "job4.json").write_text(json.dumps({**job, "ranks": 4}))
    (tmp_path / "job_extra.json").write_text(json.dumps({**job, "nodes": 1}))
    shared = {"scenario": "metadata.create", "params": {"layout": "shared"}}
    targets = {"target": ["target", "target2"]}
    (tmp_path / "job_shared.json").write_text(json.dumps({**job, **shared, **targets}))
    same = {"target": ["target", "target"]}
    (tmp_path / "job_same.json").write_text(json.dumps({**job, **same}))
    coord = {"scenario": "coord.lock", **targets}
    (tmp_path / "job_coord.json").write_text(json.dumps({**job, **coord}))
    # Validation runs before the world size is known, so these jobs ask for 2 ranks.
    timed = {"ranks": 2, "params": {"duration_s": 1}}
    for name, extra in {
        "no_duration": {"ranks": 2, "neighbor": {"ranks": 1, "scenario": "data.write"}},
        "fio": {**timed, "neighbor": {"ranks": 1, "scenario": "fio.job"}},
        "fio_victim": {
            "scenario": "fio.job",
            "ranks": 2,
            "params": {"job": "tiny"},
            "neighbor": {"ranks": 1, "scenario": "selftest.sleep"},
        },
        "workflow": {**timed, "neighbor": {"ranks": 1, "scenario": "workflow.tar"}},
        "sweep": {
            "ranks": 2,
            "params": {"duration_s": 1, "node_sweep": 1},
            "neighbor": {"ranks": 1, "scenario": "selftest.sleep"},
        },
        "ranks": {**timed, "neighbor": {"ranks": 2, "scenario": "selftest.sleep"}},
        "endless_lead": {
            **timed,
            "neighbor": {"ranks": 1, "scenario": "selftest.sleep", "lead_s": math.inf},
        },
        "sets_duration": {
            **timed,
            "neighbor": {
                "ranks": 1,
                "scenario": "selftest.sleep",
                "params": {"duration_s": 1},
            },
        },
        "two_measured": {
            **timed,
            "neighbor": {
                "ranks": 1,
                "scenario": "data.write",
                "params": {"file_size": ["4KiB", "8KiB"]},
            },
        },
        "shared_layout": {
            "scenario": "metadata.create",
            "ranks": 2,
            "params": {"duration_s": 1, "layout": "shared"},
            "neighbor": {"ranks": 1, "scenario": "selftest.sleep"},
        },
    }.items():
        (tmp_path / f"job_nb_{name}.json").write_text(json.dumps({**job, **extra}))
    (tmp_path / "job_drop.json").write_text(json.dumps({**job, "cache_drop": []}))
    (tmp_path / "target").mkdir()
    (tmp_path / "target2").mkdir()
    code = main(["run", *args, "--out", "out", "--json"])
    error = json.loads(capsys.readouterr().out)["error"]
    assert (code, error["kind"]) == (2, kind)
    assert message in error["message"]
    assert not (tmp_path / "out").exists()
    assert list((tmp_path / "target").iterdir()) == []
    assert list((tmp_path / "target2").iterdir()) == []


@pytest.mark.parametrize(
    ("scenario", "params", "message"),
    [
        pytest.param(
            "agent.tools",
            {"harness": "home", "transcript_writer": "held"},
            "invalid params for agent.tools: transcript_writer: Extra inputs are not "
            "permitted",
            id="tools-transcript-writer",
        ),
        pytest.param(
            "swarm.publish",
            {"race": True, "primitive": "link"},
            "invalid params for swarm.publish: race: Extra inputs are not permitted; "
            "primitive: Extra inputs are not permitted",
            id="publish-race",
        ),
        pytest.param(
            "agent.session",
            {"arrival_window_ms": 500},
            "invalid params for agent.session: arrival_window_ms: Extra inputs are not "
            "permitted",
            id="session-arrival-window",
        ),
    ],
)
def test_removed_mode_fails_validation(
    scenario: str,
    params: dict[str, Any],
    message: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job file that sets a removed mode exits 2 with kind `validation`, as for
    any unknown param. The job asks for 2 ranks, so params that validated would
    exit with kind `context_conflict` in this world of one before any run."""
    monkeypatch.chdir(tmp_path)
    job = {
        "job_id": "0123456789ab",
        "scenario": scenario,
        "params": params,
        "target": "target",
        "ranks": 2,
        "repeat_index": 0,
    }
    (tmp_path / "job.json").write_text(json.dumps(job))
    (tmp_path / "target").mkdir()
    code = main(["run", scenario, "--job", "job.json", "--out", "out", "--json"])
    error = json.loads(capsys.readouterr().out)["error"]
    assert (code, error["kind"], error["message"]) == (2, "validation", message)
    assert list((tmp_path / "target").iterdir()) == []


@pytest.mark.parametrize("value", ["abc", "0", "inf"])
def test_a_bad_rdzv_timeout_fails_a_one_rank_run_before_setup(
    value: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A one-rank run, which joins no hub, refuses a `PRISM_RDZV_TIMEOUT_S` that is
    not a finite positive number before setup, with the words of a larger world's
    join, and leaves no record and no workdir."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", value)
    (tmp_path / "target").mkdir()
    args = ["selftest.sleep", "--target", "target", "--set", "ops=3"]
    code = main(["run", *args, "--out", "out", "--json"])
    printed = json.loads(capsys.readouterr().out)
    assert (code, printed) == (
        2,
        {
            "error": {
                "kind": "context_conflict",
                "message": (
                    f"PRISM_RDZV_TIMEOUT_S={value!r} is not a positive number of "
                    "seconds"
                ),
                "rank": None,
                "details": [],
            }
        },
    )
    assert not (tmp_path / "out").exists()
    assert list((tmp_path / "target").iterdir()) == []


def test_a_valid_rdzv_timeout_leaves_a_one_rank_run_passing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_on_fake_clock(monkeypatch)
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "5")
    args = ["selftest.sleep", "--target", str(tmp_path), "--set", "ops=3"]
    code = main(["run", *args, "--out", str(tmp_path / "out"), "--json"])
    record = json.loads(capsys.readouterr().out)
    assert (code, record["status"], record["error"], record["teardown"]) == (
        0,
        "ok",
        None,
        "done",
    )


def test_job_id_in_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_on_fake_clock(monkeypatch)
    job = tmp_path / "job.json"
    job.write_text(
        json.dumps(
            {
                "job_id": "0123456789ab",
                "scenario": "selftest.sleep",
                "params": {"ops": 2, "sleep_ns": 1000},
                "target": str(tmp_path),
                "ranks": 1,
                "repeat_index": 0,
            }
        )
    )
    argv = ["run", "selftest.sleep", "--job", str(job), "--out", str(tmp_path / "out")]
    assert main([*argv, "--json"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["job_id"] == "0123456789ab"
    assert (record["params"]["ops"], record["phases"][-1]["ops"]) == (2, 2)


def test_run_json_prints_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_on_fake_clock(monkeypatch)
    params = tmp_path / "params.json"
    params.write_text(json.dumps({"ops": 9, "sleep_ns": 1000}))
    out = tmp_path / "out"
    argv = ["run", "selftest.sleep", "--target", str(tmp_path), "--params", str(params)]
    argv += [
        "--set",
        "ops=3",
        "--set",
        "bytes_per_op=4KiB",
        "--out",
        str(out),
        "--json",
    ]
    assert main(argv) == 0
    printed = json.loads(capsys.readouterr().out)
    [path] = out.glob("*.json")
    assert printed == json.loads(path.read_text())
    assert path.name == f"{printed['run_id']}.json"
    assert (printed["params"]["ops"], printed["params"]["bytes_per_op"]) == (3, 4096)
    assert (printed["status"], printed["phases"][-1]["ops"]) == ("ok", 3)


def test_run_promise_declares_for_a_run_without_a_job_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The record keeps the `--promise` flags in the order of `Property`, and a
    run without them keeps none."""
    run_on_fake_clock(monkeypatch)
    argv = ["run", "selftest.sleep", "--target", str(tmp_path), "--set", "ops=1"]
    argv += ["--out", str(tmp_path / "out"), "--json"]
    flags = ["--promise", "flock_exclusion", "--promise", "close_to_open"]
    assert main([*argv, *flags]) == 0
    declared = json.loads(capsys.readouterr().out)["declared_promises"]
    assert main(argv) == 0
    plain = json.loads(capsys.readouterr().out)["declared_promises"]
    assert (declared, plain) == (["close_to_open", "flock_exclusion"], None)


@pytest.mark.parametrize("flag", ["--params", "--job"])
@pytest.mark.parametrize(
    ("bad", "message"),
    [
        pytest.param(None, "is not UTF-8", id="not-utf8"),
        pytest.param(
            b'{"ops": 1,',
            "is not valid JSON: Expecting property name enclosed in double quotes: "
            "line 1 column 11 (char 10)",
            id="not-json",
        ),
        pytest.param(
            b'{"ops": 1, "ops": 2}',
            "is not valid JSON: found key 'ops' twice",
            id="key-twice",
        ),
        pytest.param(
            b"[" * 100_000 + b"]" * 100_000,
            "is not valid JSON: nested too deep",
            id="nested-too-deep",
        ),
    ],
)
def test_run_refuses_a_json_file_that_does_not_parse(
    flag: str,
    bad: bytes | None,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_on_fake_clock(monkeypatch)
    out = tmp_path / "out"
    path = tmp_path / f"{flag[2:]}.json"
    argv = ["run", "selftest.sleep", flag, str(path), "--out", str(out), "--json"]
    params = {"ops": 2, "sleep_ns": 1000}
    doc: dict[str, Any] = dict(params)
    job_id = None
    if flag == "--job":
        job_id = "0123456789ab"
        doc = {
            "job_id": job_id,
            "scenario": "selftest.sleep",
            "params": params,
            "target": str(tmp_path),
            "ranks": 1,
            "repeat_index": 0,
        }
    else:
        argv += ["--target", str(tmp_path)]
    good = json.dumps(doc).encode()
    path.write_bytes(good)
    assert main(argv) == 0
    record = json.loads(capsys.readouterr().out)
    assert (record["job_id"], record["status"], record["phases"][-1]["ops"]) == (
        job_id,
        "ok",
        2,
    )
    kept = set(out.iterdir())
    path.write_bytes(
        good.replace(b'"ops": 2', b'"ops": \xe9', 1) if bad is None else bad
    )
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
    assert set(out.iterdir()) == kept


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("[" * 60_000 + "]" * 60_000, id="nested-too-deep"),
        pytest.param('{"a": 1, "a": 2}', id="key-twice"),
    ],
)
def test_run_reads_a_set_value_that_does_not_parse_as_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    value: str,
) -> None:
    """A `--set` value that does not parse, one nested 60,000 deep or one that
    names a key twice, is read as text and fails the param's validation as a
    string, where `ops=2` runs."""
    run_on_fake_clock(monkeypatch)
    out = tmp_path / "out"
    argv = ["run", "selftest.sleep", "--target", str(tmp_path), "--out", str(out)]
    assert main([*argv, "--set", "ops=2", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["phases"][-1]["ops"] == 2
    msg = "Input should be a valid integer, unable to parse string as an integer"
    assert (
        main([*argv, "--set", f"ops={value}", "--json"]),
        json.loads(capsys.readouterr().out),
    ) == (
        2,
        {
            "error": {
                "kind": "validation",
                "message": f"invalid params for selftest.sleep: ops: {msg}",
                "rank": None,
                "details": [{"loc": "ops", "msg": msg}],
            }
        },
    )


@pytest.mark.parametrize(
    ("sets", "duration_s"),
    [
        pytest.param([], 30, id="unset"),
        pytest.param(["--set", "duration_s=5"], 5, id="explicit"),
    ],
)
def test_run_quick_profile(
    sets: list[str],
    duration_s: float,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`prism run --profile quick` sets `duration_s` 30 on `coord.lock`, whose
    `duration_s` defaults to 300, unless `--set` names it."""
    argv = ["run", "coord.lock", "--target", str(tmp_path), "--profile", "quick"]
    argv += ["--set", "ops_per_rank=2", *sets]
    assert main([*argv, "--out", str(tmp_path / "out"), "--json"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["params"]["duration_s"] == duration_s
