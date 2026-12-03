# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The PRISM command line: an argparse parser whose errors raise `UsageError`, and
`main`, which maps every failure to one exit code and, with `--json`, one JSON
error document. If writing to stdout fails, the error document goes to stderr."""

import argparse
import dataclasses
import errno
import gc
import json
import logging
import os
import platform
import re
import shlex
import socket
import sys
import tempfile
import traceback
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, NoReturn, TypeVar, get_args

import prism_bench
from prism_bench import output, pathcheck
from prism_bench.clock import MonotonicClock
from prism_bench.dist.calibrate import calibrate
from prism_bench.dist.comm import connect
from prism_bench.dist.context import RankContext, clock_domain
from prism_bench.errors import (
    ErrorKind,
    PrismError,
    StdoutClosed,
    StdoutError,
    Terminated,
    UsageError,
    error_notes,
    load_json,
    load_model,
    model_error,
    validation_details,
)
from prism_bench.properties import Property
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.source import read_shipped

# Handlers import pydantic and the launcher inside themselves, so `prism --version`
# loads neither.
if TYPE_CHECKING:
    from _typeshed import SupportsWrite
    from pydantic import BaseModel

    from prism_bench.plan.evaluate import CriterionResult, PlanVerdict
    from prism_bench.plan.expand import PlannedJob, RunProfile
    from prism_bench.plan.model import QualificationPlan
    from prism_bench.record import RunRecord, SideFile
    from prism_bench.remote.campaign import Campaign
    from prism_bench.remote.exec import Access
    from prism_bench.remote.policy import PolicyReading
    from prism_bench.replication import NoiseDoc
    from prism_bench.sites.profile import SiteProfile
    from prism_bench.summary import (
        AnchorRow,
        AttemptRow,
        CampaignJobs,
        CampaignRow,
        ReplicationRow,
        SurvivorshipRow,
    )

log = logging.getLogger(__name__)

ENV_EPILOG = (
    "Variables: PRISM_RANK and PRISM_WORLD_SIZE (default: unset) set this rank "
    "and the world size under any launcher. PRISM_RDZV (default: unset) is where "
    "rank 0 listens, as host:port or [addr]:port. PRISM_PORT (default: 29555) is "
    "rank 0's port when its host comes from MASTER_ADDR under torchrun or from the "
    "SLURM node list. PRISM_RDZV_TIMEOUT_S (default: 300) is how many seconds every "
    "rank has to join rank 0 and a rank's worker processes have to set up, and, "
    "capped at 20, it bounds the wait at the end of a run. It also bounds the "
    "torch group starts of the checkpoint.dcp_* scenarios and the probe of "
    "collectives before their setup saves. Otherwise ranks wait "
    "for each other as long as every connection is alive. PRISM_JOB_TOKEN "
    "(default: from the launcher's job id) names this run of the job, and rank 0 "
    "refuses a rank whose token differs. prism run and prism env --target need "
    "Linux, and elsewhere exit 3 with kind missing_dependency before any rank "
    "connects."
)
LAUNCH_EPILOG = (
    "Each rank gets PRISM_RANK, PRISM_WORLD_SIZE, PRISM_LOCAL_RANK, "
    "PRISM_LOCAL_WORLD_SIZE, PRISM_RDZV, and PRISM_JOB_TOKEN, which win over "
    "Slurm, MPI, and torchrun variables the shell inherited, and the torch contract RANK, "
    "WORLD_SIZE, LOCAL_RANK, LOCAL_WORLD_SIZE, MASTER_ADDR, and MASTER_PORT. Each "
    "launch draws a new random PRISM_JOB_TOKEN, so rank 0 refuses the ranks of "
    "another launch that drew the same port. The "
    "exit code is rank 0's when nonzero, else the largest rank code, a rank killed "
    "by signal S counting as 128 + S. SIGINT, SIGTERM, and SIGHUP stop every rank "
    "and exit 128 + the signal, unless the launcher started with them ignored, as "
    "under nohup, in which case the ranks ignore them too. On Linux, ranks get "
    "SIGTERM when the launcher dies, as by a SIGKILL to it alone, or SIGKILL when "
    "it started with SIGTERM ignored. A rank that handles that SIGTERM without "
    "exiting keeps running, so bound the whole job with the scheduler or timeout. "
    "A process still live "
    "10 s after its SIGKILL, as one stuck in the kernel, is named on stderr and "
    "left behind, so the launcher always exits."
)


class JsonArgumentParser(argparse.ArgumentParser):
    """An `ArgumentParser` that rejects abbreviated flags and raises `UsageError`
    (kind `usage`) instead of printing usage and exiting."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["allow_abbrev"] = False
        super().__init__(*args, **kwargs)

    def error(self, message: str) -> NoReturn:
        raise UsageError(ErrorKind.USAGE, message)

    def _print_message(
        self, message: str, file: "SupportsWrite[str] | None" = None
    ) -> None:
        if file is sys.stdout:
            if message:
                output.out(message, end="")
        else:
            super()._print_message(message, file)


if TYPE_CHECKING:
    # typeshed's argparse.pyi makes the subparsers action generic; the runtime class
    # is not, so this alias exists only for mypy.
    Commands = argparse._SubParsersAction[JsonArgumentParser]


def build_parser() -> JsonArgumentParser:
    """Return the root parser with the global flags and the `list`, `describe`,
    `schema`, `env`, `run`, `launch`, `selfcheck`, `plan validate`, `plan expand`,
    `site init`, `report`, `remote probe`, `remote site`, `remote deploy`,
    `remote submit`, `remote status`, `remote follow`, `remote fetch`,
    `remote cancel`, and `remote campaigns` subcommands. Each sets `handler`, the
    function `main` calls with the parsed namespace. A handler that returns an int sets
    the exit code."""
    parser = JsonArgumentParser(prog="prism")
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {prism_bench.__version__}"
    )
    parser.add_argument(
        "--log-level",
        choices=["debug", "info", "warning"],
        default="warning",
        help="stderr log level (default: warning)",
    )
    commands = _subcommands(parser, "command")
    for add in (
        _add_list,
        _add_describe,
        _add_schema,
        _add_env,
        _add_run,
        _add_launch,
        _add_selfcheck,
        _add_plan,
        _add_site,
        _add_report,
        _add_remote,
    ):
        add(commands)
    return parser


def _subcommands(parser: JsonArgumentParser, dest: str) -> "Commands":
    return parser.add_subparsers(
        dest=dest, required=True, parser_class=JsonArgumentParser
    )


def _add_json(parser: JsonArgumentParser, shown: str) -> None:
    """Add the `--json` flag of a command that prints `shown` or an error."""
    parser.add_argument(
        "--json", action="store_true", help=f"print {shown}, or an error, as JSON"
    )


def _add_profile(parser: JsonArgumentParser, where: str) -> None:
    """Add the `--profile` flag of a command that runs, plans, or judges jobs, whose
    help says `where` the profile sets its params."""
    parser.add_argument(
        "--profile",
        type=_run_profile,
        metavar="NAME",
        help="a run profile; quick sets duration_s to 30 unless it defaults to null, "
        "and events to 1, each only " + where,
    )


def _add_campaign(parser: JsonArgumentParser) -> None:
    parser.add_argument(
        "--campaign", metavar="DIR", required=True, help="the local campaign dir"
    )


def _add_list(commands: "Commands") -> None:
    list_parser = commands.add_parser("list", help="list registered scenarios")
    list_parser.add_argument("--json", action="store_true", help="print JSON")
    list_parser.set_defaults(handler=_list)


def _add_describe(commands: "Commands") -> None:
    describe = commands.add_parser("describe", help="describe one scenario")
    describe.add_argument("scenario", help="scenario name, as `list` prints it")
    shape = describe.add_mutually_exclusive_group()
    shape.add_argument("--json", action="store_true", help="print JSON")
    shape.add_argument(
        "--doc", action="store_true", help="print the benchmark page, in Markdown"
    )
    describe.set_defaults(handler=_describe)


def _add_schema(commands: "Commands") -> None:
    schema = commands.add_parser("schema", help="print a JSON Schema")
    schema.add_argument(
        "document", choices=get_args(Document), help="document to describe"
    )
    schema.set_defaults(handler=_schema)


def _add_env(commands: "Commands") -> None:
    env = commands.add_parser(
        "env",
        help="print this rank's context, host, build, requirements, tools, and "
        "filesystem client modules as JSON",
        epilog=ENV_EPILOG,
    )
    env.add_argument(
        "--calibrate",
        action="store_true",
        help="join every rank and have rank 0 print the clock calibration",
    )
    env.add_argument(
        "--target",
        type=_directory,
        metavar="PATH",
        help="also describe the filesystem holding the directory PATH and probe it "
        "for O_DIRECT and 14 other capabilities, which creates and deletes files in "
        "it",
    )
    env.add_argument("--json", action="store_true", help="also print errors as JSON")
    env.set_defaults(handler=_env)


def _add_run(commands: "Commands") -> None:
    run = commands.add_parser(
        "run",
        help="run one scenario on every rank; rank 0 writes the record",
        epilog=ENV_EPILOG,
    )
    run.add_argument("scenario", help="scenario name, as `list` prints it")
    run.add_argument(
        "--target",
        metavar="PATH",
        help="the directory to benchmark, required without --job; each rank expands "
        "$VAR and ${VAR} in it from its environment, and the run works in a fresh "
        "subdirectory of it",
    )
    run.add_argument(
        "--set",
        type=parse_param,
        action="append",
        default=[],
        metavar="K=V",
        help="set scenario param K, repeatable; V is read as JSON when it parses, "
        "else as text, such as bytes_per_op=4KiB",
    )
    run.add_argument(
        "--params",
        type=_json_object,
        metavar="FILE",
        help="a JSON object of scenario params, under any --set",
    )
    run.add_argument(
        "--job",
        type=_json_object,
        metavar="FILE",
        help="a job file, which sets the scenario, its params, the target, and the "
        "rank count, so it takes no --target, --set, --params, --profile, or "
        "--promise",
    )
    run.add_argument(
        "--promise",
        action="append",
        default=[],
        choices=get_args(Property),
        metavar="PROPERTY",
        help="declare that the target keeps the POSIX property PROPERTY between "
        "clients, repeatable; the run takes it as promised where the target's mount "
        "is of class other, so a violation fails the run; a job file carries its "
        "site's declaration instead",
    )
    _add_profile(run, "when the scenario has it and neither --set nor --params sets it")
    run.add_argument(
        "--out",
        default="./prism-out",
        metavar="DIR",
        help="where rank 0 writes <run_id>.json (default: ./prism-out)",
    )
    _add_json(run, "the record")
    run.set_defaults(handler=_run)


def _add_launch(commands: "Commands") -> None:
    launch = commands.add_parser(
        "launch",
        usage="%(prog)s [-h] --ranks N|auto|gpu|cpu [--nodes K] [--grace-s S] "
        "[--json] -- COMMAND...",
        help="run N ranks of a command on this host and supervise them as one group",
        epilog=LAUNCH_EPILOG,
    )
    launch.add_argument(
        "--ranks",
        required=True,
        metavar="N|auto|gpu|cpu",
        help="N ranks, one per visible GPU (gpu), one per CPU up to 64 (cpu), or gpu "
        "when a GPU is visible and else cpu (auto)",
    )
    launch.add_argument(
        "--nodes",
        type=_positive_int,
        default=1,
        metavar="K",
        help="split the ranks into K simulated nodes of N / K ranks each; it is a "
        "test aid on one host and measures no cross-node path (default: 1)",
    )
    launch.add_argument(
        "--grace-s",
        type=_nonnegative_float,
        default=30.0,
        metavar="S",
        help="after a rank fails, how many seconds, finite and 0 or more, the others "
        "get to exit before SIGTERM, then SIGKILL 10 s later (default: 30)",
    )
    launch.add_argument(
        "--json",
        action="store_true",
        help="print a launcher error as JSON; each rank's stdout passes through "
        "unchanged, so COMMAND needs its own --json to print JSON",
    )
    launch.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        metavar="COMMAND",
        help="the full argv each rank runs, after --, such as prism run ...",
    )
    launch.set_defaults(handler=_launch)


def _add_selfcheck(commands: "Commands") -> None:
    selfcheck = commands.add_parser(
        "selfcheck",
        help="cross-check data.write and data.read against fio and dd on one target",
        epilog="Exit 0 when both checks pass. Exit 5 with kind selfcheck_out_of_band "
        "when a check's interval lies outside the band, or selfcheck_inconclusive "
        "when its median ratio to fio is outside the band but its interval crosses "
        "it. Off Linux it exits 3 with kind missing_dependency before it writes any "
        "file.",
    )
    selfcheck.add_argument(
        "--target",
        type=_directory,
        required=True,
        metavar="PATH",
        help="the directory to check, where each tool writes and reads one file of "
        "an eighth of its free bytes, at most 1 GiB, in each of 12 rounds, and "
        "removes each round's files",
    )
    _add_json(selfcheck, "the report")
    selfcheck.set_defaults(handler=_selfcheck)


_PLAN_PROFILE = "on a job whose scenario has it and whose plan does not set it"


def _add_plan(commands: "Commands") -> None:
    plan = commands.add_parser(
        "plan", help="check a qualification plan and turn it into jobs"
    )
    plan_commands = _subcommands(plan, "plan_command")
    _add_plan_validate(plan_commands)
    _add_plan_expand(plan_commands)


def _add_plan_validate(commands: "Commands") -> None:
    validate = commands.add_parser(
        "validate", help="check a plan and list every error with its location"
    )
    validate.add_argument("plan", metavar="PLAN", help="a prism.plan/v1 YAML file")
    validate.add_argument(
        "--site",
        metavar="SITE",
        help="a prism.site/v1 YAML file; also check each target's path, each job's "
        "node rules, and the site's node limits, as plan expand --site does",
    )
    _add_profile(validate, _PLAN_PROFILE)
    _add_json(validate, "the summary")
    validate.set_defaults(handler=_plan_validate)


def _add_plan_expand(commands: "Commands") -> None:
    expand = commands.add_parser(
        "expand",
        help="write one job file per matrix cell and repeat of a plan, in run order, "
        "and with --site a launch script per job and a manifest",
    )
    expand.add_argument("plan", metavar="PLAN", help="a prism.plan/v1 YAML file")
    expand.add_argument(
        "--site",
        metavar="SITE",
        help="a prism.site/v1 YAML file; also write each job's launch.sh beside its "
        "job.json, and DIR/manifest.json with the command that submits each",
    )
    expand.add_argument(
        "--out",
        required=True,
        metavar="DIR",
        help="write each job to DIR/jobs/<job_id>/job.json",
    )
    _add_profile(expand, _PLAN_PROFILE)
    _add_json(expand, "the job list")
    expand.set_defaults(handler=_plan_expand)


def _add_report(commands: "Commands") -> None:
    report = commands.add_parser(
        "report",
        help="print the targets, phase rates, and POSIX checks of records, "
        "and a plan's verdict on them",
    )
    report.add_argument(
        "records",
        nargs="*",
        metavar="RECORD",
        help="a record file, a directory whose *.json files are records, or a "
        "campaign dir, which holds campaign.json: the records of its records dir, "
        "with its attempts counted per cell of its own plan; a run that two paths "
        "name counts once",
    )
    report.add_argument(
        "--plan",
        metavar="PLAN",
        help="judge the records against the criteria of this prism.plan/v1 YAML "
        "file; exit 0 on pass and 5 on fail or inconclusive",
    )
    report.add_argument(
        "--site",
        metavar="SITE",
        help="check each CPU policy reading against the cpu_policy collector of "
        "this prism.site/v1 YAML file; a collector reading counts toward an "
        "allocation, for comparisons, criteria, and a capacity frontier, only "
        "with --site; with --plan, also expand the plan on it, so a "
        "mount's qos_cap_bps judges `neighbor below cap` for a job whose plan sets "
        "no cap",
    )
    _add_profile(
        report,
        f"{_PLAN_PROFILE}; needs --plan, and matches the records of the jobs that "
        "plan expand wrote with the same --profile",
    )
    report.add_argument(
        "--out",
        metavar="DIR",
        help="also write the run summary into the directory DIR, creating it: "
        "summary.json and csv/<table>.csv, whose columns docs/summary.md lists, "
        "evidence.html, the verdict and the records, disclosure.json, the "
        "prism.disclosure/v1 document (`prism schema disclosure`), index.html, "
        "which opens the graphs page, and the run explorer, explorer/graphs.html, "
        "explorer/index.html, explorer/run.html, explorer/glossary.html, and "
        "explorer/compare.html; a fail or inconclusive verdict still writes them",
    )
    report.add_argument(
        "--label",
        action="append",
        default=[],
        metavar="TARGET=NAME",
        help="name the target TARGET as NAME in the printed report, the summary, "
        "and the pages that --out writes, where TARGET is a target_label, such as "
        "nfs4:/mnt/a or a plan target name; repeat for each target, each NAME "
        "distinct",
    )
    report.add_argument(
        "--run",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="instead of RECORD paths, with --out, read the records at PATH as the "
        "run NAME, so the run explorer has a page per run and the text report "
        "compares runs, the first as the baseline; repeat NAME to add paths to one "
        "run",
    )
    report.add_argument(
        "--campaign",
        action="append",
        default=[],
        metavar="DIR",
        help="instead of RECORD paths, read the plan, site, records, and attempt "
        "markers of the local campaign dir DIR, judge the plan on its records, and "
        "count its attempts per plan cell; repeat for more campaigns of the same "
        "plan, the first being the one the tables and pages show, and give campaign "
        "dirs of different plans as RECORD paths; the verdict is "
        "the worst campaign's; two or more compare their cells in the replication "
        "table, and with --out write noise.json, their A/A band "
        "(`prism schema noise`)",
    )
    report.add_argument(
        "--noise",
        metavar="FILE",
        help="judge the replication of two or more --campaign dirs against the A/A "
        "band of the prism.noise/v1 file FILE that an earlier report wrote",
    )
    report.add_argument(
        "--policy",
        metavar="DIR",
        help="read the CPU policy readings of the records outside any campaign dir "
        "from DIR, one campaign's policy dir; a record inside a campaign dir reads "
        "only that campaign's policy dir; a collector reading counts toward an "
        "allocation only with --site",
    )
    report.add_argument(
        "--xcheck",
        action="append",
        default=[],
        metavar="FILE",
        help="read the prism.xcheck/v1 document FILE that tools/xcheck/kit.py "
        "wrote; repeat for more; its rows join the text report, the xchecks "
        "table, and the evidence page, and never change a verdict or an exit code",
    )
    report.add_argument(
        "--json",
        action="store_true",
        help="print the report, or an error, as a prism.report/v1 JSON document "
        "(`prism schema report`); its `written` lists the paths --out wrote, "
        "relative to DIR, and is [] without --out",
    )
    report.set_defaults(handler=_report_records)


def _add_site(commands: "Commands") -> None:
    site = commands.add_parser("site", help="write a site profile")
    site_commands = _subcommands(site, "site_command")
    init = site_commands.add_parser(
        "init",
        help="probe the login node read-only, ask for what the probe cannot tell, "
        "and write a commented site profile",
    )
    init.add_argument(
        "--out", metavar="OUT", required=True, help="the site YAML file to write"
    )
    init.add_argument(
        "--via",
        choices=["local", "ssh"],
        default="local",
        help="probe this machine, or the login node over ssh (default: local)",
    )
    init.add_argument(
        "--host", metavar="H", help="with --via ssh, the host or ssh config alias"
    )
    init.add_argument("--user", metavar="U", help="with --via ssh, the login user")
    init.add_argument(
        "--port", metavar="P", type=int, help="with --via ssh, the sshd port"
    )
    init.add_argument("--jump", metavar="J", help="with --via ssh, the jump host")
    init.add_argument(
        "--answers",
        metavar="A",
        help="a prism.answers/v1 YAML or JSON file; answer nothing on the terminal "
        "and take the default of every question it leaves out",
    )
    init.add_argument(
        "--yes",
        action="store_true",
        help="answer nothing on the terminal and take every default",
    )
    init.add_argument("--force", action="store_true", help="replace OUT when it exists")
    init.set_defaults(handler=_site_init)


def _add_remote(commands: "Commands") -> None:
    remote = commands.add_parser(
        "remote", help="reach a cluster's login node through a site's access block"
    )
    remote_commands = _subcommands(remote, "remote_command")
    for add in (
        _add_remote_probe,
        _add_remote_site,
        _add_remote_deploy,
        _add_remote_submit,
        _add_remote_status,
        _add_remote_follow,
        _add_remote_fetch,
        _add_remote_cancel,
        _add_remote_campaigns,
    ):
        add(remote_commands)


def _add_remote_probe(commands: "Commands") -> None:
    probe = commands.add_parser(
        "probe",
        help="run the read-only probe on the login node and print its facts as "
        "prism.facts/v1",
    )
    reach = probe.add_mutually_exclusive_group(required=True)
    reach.add_argument(
        "--site", metavar="S", help="a prism.site/v1 YAML file with an access block"
    )
    reach.add_argument(
        "--exec",
        metavar="ARGV",
        help="an access argv, split as a shell would split it but never run by "
        "one; '' means this machine",
    )
    probe.add_argument(
        "--workdir",
        metavar="W",
        help="an absolute path on the login node; warn when the mount holding it is "
        "not a shared filesystem",
    )
    _add_json(probe, "the facts")
    probe.set_defaults(handler=_remote_probe)


def _add_remote_site(commands: "Commands") -> None:
    site = commands.add_parser(
        "site",
        help="store interview answers, probe the login node once the access answers "
        "allow it, print the open questions, and write the slurm site file only when "
        "complete",
    )
    site.add_argument(
        "--answers",
        metavar="A",
        required=True,
        help="the prism.answers/v1 JSON file that keeps the answers, created by the "
        "first --set; facts.json beside it caches the probe",
    )
    site.add_argument(
        "--out",
        metavar="OUT",
        required=True,
        help="the site YAML file to write once every question has an answer and "
        "sbatch --test-only accepts the drafted site",
    )
    site.add_argument(
        "--set",
        metavar="ID=VALUE",
        dest="sets",
        action="append",
        default=[],
        type=_answer_arg,
        help="store VALUE as the answer to question ID before anything else runs: "
        "raw text for text and choice questions, JSON for the rest; ID= stores the "
        "default",
    )
    site.add_argument(
        "--reprobe",
        action="store_true",
        help="probe again even when facts.json matches the access answers",
    )
    _add_json(site, "the draft")
    site.set_defaults(handler=_remote_site)


def _add_remote_deploy(commands: "Commands") -> None:
    deploy = commands.add_parser(
        "deploy",
        help="install this PRISM and its runtime deps as a bundle named by its digest "
        "under the site workdir, reusing a working copy with the same digest",
    )
    deploy.add_argument(
        "--site",
        metavar="S",
        required=True,
        help="a prism.site/v1 YAML file with access, access.workdir, and "
        "install.platforms",
    )
    deploy.add_argument(
        "--wheelhouse",
        metavar="DIR",
        type=_directory,
        help="read the dependency wheels from DIR instead of PyPI",
    )
    deploy.add_argument(
        "--promote",
        action="store_true",
        help="also point <workdir>/prism/current at this bundle",
    )
    _add_json(deploy, "the deploy")
    deploy.set_defaults(handler=_remote_deploy)


def _add_remote_submit(commands: "Commands") -> None:
    submit = commands.add_parser(
        "submit",
        help="refuse a plan over the node-hour limit before writing anything, then "
        "stage it on the login node and submit the canary jobs, or once they are "
        "fetched, the plan jobs",
    )
    submit.add_argument(
        "--site",
        metavar="S",
        required=True,
        help="a prism.site/v1 YAML file with scheduler slurm, access, and limits",
    )
    submit.add_argument(
        "--plan", metavar="P", required=True, help="a prism.plan/v1 YAML file"
    )
    submit.add_argument(
        "--campaign",
        metavar="DIR",
        required=True,
        help="the local campaign dir, created by the first submit; its name, "
        "[a-z0-9-]{1,40}, names the campaign",
    )
    submit.add_argument(
        "--max-node-hours",
        metavar="H",
        required=True,
        type=_positive_float,
        help="the node-hours the user approved; submit refuses a bound above it",
    )
    submit.add_argument(
        "--only",
        metavar="ID",
        action="append",
        default=[],
        help="submit only this plan job id; repeat for more",
    )
    submit.add_argument(
        "--retry",
        metavar="LIST",
        type=_retry_list,
        default=[],
        help="also submit jobs in these states, a comma list of failed, lost, and "
        "ambiguous, as their next attempt",
    )
    _add_profile(
        submit,
        f"{_PLAN_PROFILE}; the campaign keeps the plan with those values, so later "
        "submits need no --profile",
    )
    _add_json(submit, "the submit")
    submit.set_defaults(handler=_remote_submit)


def _add_remote_status(commands: "Commands") -> None:
    status = commands.add_parser(
        "status",
        help="reconcile the campaign's markers and queue, and print each job's "
        "state, a summary, and the next command to run",
    )
    _add_campaign(status)
    status.add_argument(
        "--site",
        metavar="S",
        help="rebuild a missing local campaign dir from the cluster through this "
        "prism.site/v1 YAML file",
    )
    status.add_argument(
        "--wait-s",
        metavar="N",
        type=_positive_int,
        help="while jobs are in flight, poll for up to N seconds, at most 540, and "
        "return on the first changed state, by N plus 8 s unless the first polls "
        "take longer; a CPU policy collector run still going at N is stopped and "
        "its reading stays due, as does one not started by N or run without "
        "--wait-s, so give N above cpu_policy.timeout_s",
    )
    _add_json(status, "the status")
    status.set_defaults(handler=_remote_status)


def _add_remote_follow(commands: "Commands") -> None:
    follow = commands.add_parser(
        "follow",
        help="poll the campaign, run each status, fetch, and submit within the "
        "approved limit that next names, stop at each decision with the exact "
        "command, and run the report at the end",
    )
    _add_campaign(follow)
    follow.add_argument(
        "--site",
        metavar="S",
        help="rebuild a missing local campaign dir from the cluster through this "
        "prism.site/v1 YAML file",
    )
    follow.add_argument(
        "--wait-s",
        metavar="N",
        type=_positive_int,
        help="the --wait-s of each status poll, at most 540 (default: 540)",
    )
    follow.add_argument(
        "--report-out",
        metavar="DIR",
        help="run the report with --out DIR, which writes the run summary there",
    )
    _add_json(follow, "one line per poll and step, then the stop or the report")
    follow.set_defaults(handler=_remote_follow)


def _add_remote_fetch(commands: "Commands") -> None:
    fetch = commands.add_parser(
        "fetch",
        help="pull the records, exit codes, and log tails this campaign dir lacks "
        "through an allowlist, and quarantine invalid records",
    )
    _add_campaign(fetch)
    _add_json(fetch, "the counts")
    fetch.set_defaults(handler=_remote_fetch)


def _add_remote_cancel(commands: "Commands") -> None:
    cancel = commands.add_parser(
        "cancel",
        help="mark the campaign's queued and running jobs cancelled and cancel the "
        "scheduler jobs it submitted, never another job",
    )
    _add_campaign(cancel)
    cancel.add_argument(
        "--only",
        metavar="ID",
        action="append",
        default=[],
        help="cancel only this job id; repeat for more",
    )
    _add_json(cancel, "the cancel")
    cancel.set_defaults(handler=_remote_cancel)


def _add_remote_campaigns(commands: "Commands") -> None:
    campaigns = commands.add_parser(
        "campaigns",
        help="list the campaigns under the site workdir with their plan digests "
        "and state counts, so another machine can resume one",
    )
    campaigns.add_argument(
        "--site",
        metavar="S",
        required=True,
        help="a prism.site/v1 YAML file with access and access.workdir",
    )
    _add_json(campaigns, "the list")
    campaigns.set_defaults(handler=_remote_campaigns)


def _directory(text: str) -> str:
    try:
        found = pathcheck.is_dir(text, ErrorKind.USAGE)
    except UsageError as err:
        raise argparse.ArgumentTypeError(err.message) from None
    if not found:
        raise argparse.ArgumentTypeError(f"{text} is not a directory")
    return text


def _positive_int(text: str) -> int:
    if not text.isdecimal() or int(text) == 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive integer")
    return int(text)


def _positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = 0.0
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive number")
    return value


def _nonnegative_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = -1.0
    if not 0 <= value < float("inf"):
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a finite number of 0 or more"
        )
    return value


def _run_profile(text: str) -> "RunProfile":
    from prism_bench.plan.expand import RUN_PROFILES

    for profile in RUN_PROFILES:
        if profile == text:
            return profile
    raise argparse.ArgumentTypeError(
        f"{text!r} is not one of {', '.join(RUN_PROFILES)}"
    )


def _retry_list(text: str) -> list[str]:
    from prism_bench.remote.campaign import RETRYABLE

    states = text.split(",")
    for state in states:
        if state not in RETRYABLE:
            choices = ", ".join(RETRYABLE)
            raise argparse.ArgumentTypeError(f"{state!r} is not one of {choices}")
    return states


def parse_param(text: str) -> tuple[str, Any]:
    """Return `K=V` as `(K, V)`, V read as JSON when it parses, else as text."""
    key, eq, value = text.partition("=")
    if not key or not eq:
        raise argparse.ArgumentTypeError(f"{text!r} is not K=V")
    try:
        return key, load_json(value)
    except ValueError:
        return key, value


def _answer_arg(text: str) -> tuple[str, str]:
    id_, eq, value = text.partition("=")
    if not id_ or not eq:
        raise argparse.ArgumentTypeError(f"{text!r} is not ID=VALUE")
    return id_, value


def _json_object(path: str) -> dict[str, Any]:
    try:
        with open(path, "rb") as f:
            doc = load_json(f.read())
    except UnicodeDecodeError:
        raise UsageError(ErrorKind.VALIDATION, f"{path} is not UTF-8") from None
    except OSError as err:
        raise argparse.ArgumentTypeError(f"cannot read {path}: {err}") from None
    except ValueError as err:
        raise UsageError(
            ErrorKind.VALIDATION, f"{path} is not valid JSON: {err}"
        ) from None
    if not isinstance(doc, dict):
        raise argparse.ArgumentTypeError(f"{path} holds no JSON object")
    return doc


Document = Literal[
    "record",
    "plan",
    "summary",
    "site",
    "facts",
    "answers",
    "campaign",
    "report",
    "cpu_policy",
    "xcheck",
    "disclosure",
    "noise",
]


def json_schema(document: Document) -> str:
    """Return the JSON Schema that `prism schema <document>` prints and
    `schemas/<document>.<version>.json` stores (the version from its schema id),
    ending in one newline: of `RunRecord` as written for `record`, and, keyed by
    alias, of `QualificationPlan` as read for `plan`, of `Summary` for `summary`, of
    `SiteProfile` as read for `site`, of `Facts` for `facts`, of `Answers` for
    `answers`, of `Campaign` for `campaign`, of `ReportDocument` for `report`, of
    `PolicyDoc` for `cpu_policy`, of `XcheckDocument` for `xcheck`, of
    `Disclosure` for `disclosure`, and of `NoiseDoc` for `noise`."""
    # Imported here so `--version` never loads pydantic.
    from prism_bench.crosscheck import XcheckDocument
    from prism_bench.disclosure import Disclosure
    from prism_bench.plan.model import QualificationPlan
    from prism_bench.record import RunRecord
    from prism_bench.remote.campaign import Campaign
    from prism_bench.remote.facts import Facts
    from prism_bench.remote.interview import Answers
    from prism_bench.remote.policy import PolicyDoc
    from prism_bench.replication import NoiseDoc
    from prism_bench.report import ReportDocument
    from prism_bench.sites import SiteProfile
    from prism_bench.summary import Summary

    if document == "record":
        schema = RunRecord.model_json_schema(mode="serialization")
    else:
        models: dict[str, type[BaseModel]] = {
            "plan": QualificationPlan,
            "summary": Summary,
            "site": SiteProfile,
            "facts": Facts,
            "answers": Answers,
            "campaign": Campaign,
            "report": ReportDocument,
            "cpu_policy": PolicyDoc,
            "xcheck": XcheckDocument,
            "disclosure": Disclosure,
            "noise": NoiseDoc,
        }
        schema = models[document].model_json_schema(by_alias=True)
    return json.dumps(schema, indent=2, sort_keys=True) + "\n"


def list_scenarios() -> list[dict[str, Any]]:
    """Return one `{"name", "summary", "version", "requires"}` entry per registered
    scenario, sorted by name, as `prism list --json` prints them under `scenarios`.
    The summary is the first line of the scenario class's docstring, and the
    version is the `scenario_version` its records hold."""
    entries = []
    for name in sorted(REGISTRY):
        cls = load_scenario(name)
        summary = (cls.__doc__ or "").strip().partition("\n")[0]
        entries.append(
            {
                "name": name,
                "summary": summary,
                "version": cls.version,
                "requires": sorted(cls.requires),
            }
        )
    return entries


def describe(name: str) -> dict[str, Any]:
    """Return the `prism describe` document of scenario `name`: `version`, the
    `scenario_version` its records hold, `params_schema`, the JSON Schema of its
    params, `defaults`, which holds every param but the required ones, the
    `phases` it runs with the defaults, `metrics`, the field names of each reduced
    phase, `requires`, and `workload`, the `WorkloadInfo` that `workload_for`
    returns for the defaults.

    Raises `UsageError` with kind `unknown_scenario` (exit 2) for a name not in
    `REGISTRY`. Raises `IoError` kind `io_error` (exit 4) if the defaults need a
    shipped file that cannot be read or is not UTF-8.
    """
    from prism_bench.scenarios.base import workload_for
    from prism_bench.stats import PhaseResult

    scenario = load_scenario(name)()
    defaults = scenario.Params.model_construct()
    phases = scenario.phases(defaults)
    return {
        "version": scenario.version,
        "params_schema": scenario.Params.model_json_schema(),
        "defaults": defaults.model_dump(mode="json"),
        "phases": [
            {**dataclasses.asdict(p), "kind": p.kind.value, "cache": p.cache.value}
            for p in phases
        ],
        "metrics": [f.name for f in dataclasses.fields(PhaseResult)],
        "requires": sorted(scenario.requires),
        "workload": workload_for(scenario, defaults, phases).model_dump(),
    }


def benchmark_page(name: str) -> str:
    """Return the Markdown page of scenario `name`, read from the installed package,
    which says what the benchmark tests and how to run it.

    Raises `UsageError` with kind `unknown_scenario` (exit 2) for a name not in
    `REGISTRY`. Raises `IoError` with kind `io_error` (exit 4) naming the page
    if its read raises `OSError` or the page is not UTF-8.
    """
    load_scenario(name)
    page = resources.files("prism_bench.scenarios") / "docs" / f"{name}.md"
    return read_shipped(page)


def _list(args: argparse.Namespace) -> None:
    entries = list_scenarios()
    if args.json:
        output.out(json.dumps({"scenarios": entries}))
        return
    for entry in entries:
        output.out(f"{entry['name']}  {entry['summary']}")


def _describe(args: argparse.Namespace) -> None:
    if args.doc:
        output.out(benchmark_page(args.scenario), end="")
        return
    output.out(json.dumps(describe(args.scenario), indent=None if args.json else 2))


def _schema(args: argparse.Namespace) -> None:
    output.out(json_schema(args.document), end="")


def _env(args: argparse.Namespace) -> None:
    if args.target is not None:
        from prism_bench.storage.posix import require_mountinfo

        require_mountinfo("env --target")
    ctx = RankContext.resolve(os.environ)
    timing = None
    if args.calibrate:
        comm = connect(ctx)
        try:
            cal = calibrate(comm, MonotonicClock(), domain=clock_domain())
        finally:
            comm.close()
        if ctx.rank != 0:
            return
        timing = {
            "clock": "perf_counter_ns",
            "barrier_spread_ns": cal.barrier_spread_ns,
            "rtt_p99_ns": cal.rtt_p99_ns,
            "skew_bound_ns": cal.skew_bound_ns,
        }
    host = {
        "hostname": socket.gethostname(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }
    from prism_bench.record import tool_info
    from prism_bench.runner import requirement_met
    from prism_bench.scenarios.base import Requirement
    from prism_bench.storage.capabilities import probe_capabilities
    from prism_bench.storage.clientstats import read_modules
    from prism_bench.storage.posix import free_bytes, target_info
    from prism_bench.toolchain import ENV_TOOLS, node_tools

    target = None
    if args.target is not None:
        info = target_info(args.target)
        caps = probe_capabilities(
            args.target, info.fs_type, info.mount_options, MonotonicClock()
        )
        target = {
            **info.model_dump(),
            "free_bytes": free_bytes(args.target),
            "capabilities": caps.model_dump(),
        }
    requirements = {
        name: requirement_met(name, args.target) for name in get_args(Requirement)
    }
    toolchain = node_tools(ENV_TOOLS)
    doc = {
        "tool": tool_info().model_dump(),
        "context": dataclasses.asdict(ctx),
        "host": host,
        "timing": timing,
        "target": target,
        "requirements": requirements,
        "client": {
            "kernel": platform.release(),
            "modules": {k: v.model_dump() for k, v in read_modules().items()},
        },
        "toolchain": {
            **toolchain._asdict(),
            "tools": [t.model_dump() for t in toolchain.tools],
        },
    }
    output.out(json.dumps(doc))


def _run(args: argparse.Namespace) -> int:
    from prism_bench.plan.expand import profile_params
    from prism_bench.plan.model import JobSpec
    from prism_bench.runner import run_job, validate_model

    out = Path(args.out)
    if args.job is None:
        if args.target is None:
            raise UsageError(ErrorKind.USAGE, "run needs --target or --job")
        params = {**(args.params or {}), **dict(args.set)}
        if args.profile is not None:
            model = load_scenario(args.scenario).Params
            params |= profile_params(model, params, args.profile)
        return run_job(
            args.scenario,
            args.target,
            params,
            out,
            as_json=args.json,
            declared=args.promise,
        )
    if (
        args.target is not None
        or args.set
        or args.params is not None
        or args.profile is not None
        or args.promise
    ):
        raise UsageError(
            ErrorKind.USAGE,
            "--job takes no --target, --set, --params, --profile, or --promise",
        )
    job = validate_model(JobSpec, args.job, "job")
    if job.scenario != args.scenario:
        raise UsageError(
            ErrorKind.USAGE,
            f"job {job.job_id} runs {job.scenario}, not {args.scenario}",
        )
    return run_job(
        job.scenario, job.target, job.params, out, as_json=args.json, job=job
    )


def _launch(args: argparse.Namespace) -> int:
    from prism_bench.dist.launch import launch, resolve_ranks, usable_cpus, visible_gpus

    # REMAINDER keeps the `--` that ends the launcher's flags (measured, Python 3.12).
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise UsageError(ErrorKind.USAGE, "launch needs a command after --")
    count = resolve_ranks(args.ranks, visible_gpus(os.environ), usable_cpus())
    if count.ranks % args.nodes:
        raise UsageError(
            ErrorKind.USAGE,
            f"--ranks {count.ranks} is not a multiple of --nodes {args.nodes}",
        )
    return launch(command, count, args.nodes, args.grace_s)


def _selfcheck(args: argparse.Namespace) -> None:
    from prism_bench.selfcheck import ROUNDS, run_selfcheck
    from prism_bench.units import format_rate

    report = run_selfcheck(Path(args.target))
    if not args.json:
        verdict = report.verdict
        code = 0 if verdict == "pass" else ErrorKind(f"selfcheck_{verdict}").exit_code
        header = (
            f"{report.target}: 1 file of {report.file_size} bytes per tool in each "
            f"of {ROUNDS} rounds, rates are medians, rel_diff is from the median "
            "per-round ratio, interval is the 3rd to 10th smallest ratio to fio"
        )
        rows = [header]
        for c in report.checks:
            prism, fio, dd = (
                format_rate(bps)[0] for bps in (c.prism_bps, c.fio_bps, c.dd_bps)
            )
            lo, hi = c.interval
            rows.append(
                f"{c.name}  prism {prism}  fio {fio}  dd {dd}  "
                f"rel_diff_fio {float(c.rel_diff_fio):.4f}  "
                f"rel_diff_dd {float(c.rel_diff_dd):.4f}  "
                f"interval {float(lo):.4f} to {float(hi):.4f}  {c.verdict}"
            )
            for tool, i, e in c.writeback:
                rows.append(
                    f"{c.name}  {tool} round {i}: syncfs of {e.path} raised "
                    f"{e.errno} in stage {e.stage}"
                )
        text = "\n".join(rows)
        with output.keep_code(code):
            output.out(text)
    report.require_pass()
    if args.json:
        output.out(json.dumps(report.to_json()))
    else:
        output.out("verdict: pass")


def _expand_plan(
    path: str,
    as_json: bool,
    *,
    profile: "RunProfile | None" = None,
    require_paths: bool = True,
    site: "SiteProfile | None" = None,
) -> tuple["QualificationPlan", list["PlannedJob"]]:
    """Return the plan at `path`, with run profile `profile` applied when set, and
    its `expand(plan, site, require_paths=...)` list. Without `--json`, an invalid
    plan first prints its details on stderr."""
    from prism_bench.plan.expand import expand

    with _details_on_stderr(as_json):
        plan = _load_plan(path, profile)
        jobs = expand(plan, site, require_paths=require_paths)
    return plan, jobs


def _load_plan(path: str, profile: "RunProfile | None") -> "QualificationPlan":
    """Return the plan at `path`, with run profile `profile` applied when set.
    Raises what `load_plan` raises."""
    from prism_bench.plan.expand import apply_profile, load_plan

    plan = load_plan(path)
    return plan if profile is None else apply_profile(plan, profile)


def _print_details(err: PrismError) -> None:
    """Print one `<loc>: <msg>` line per entry of `err.details` on stderr, or `<msg>`
    alone for an error at the document's root, since the error message only counts
    them."""
    for d in err.details:
        print(f"{d['loc']}: {d['msg']}" if d["loc"] else d["msg"], file=sys.stderr)


@contextmanager
def _details_on_stderr(
    as_json: bool, caught: type[PrismError] = UsageError
) -> Iterator[None]:
    """Print the details of a `caught` error the block raises, as `_print_details`
    does, unless `as_json`, and let it propagate."""
    try:
        yield
    except caught as err:
        if not as_json:
            _print_details(err)
        raise


def _plan_validate(args: argparse.Namespace) -> None:
    from prism_bench.plan.expand import expand, plan_warnings
    from prism_bench.sites import check_node_counts, load_site

    with _details_on_stderr(args.json):
        site = None if args.site is None else load_site(args.site)
        plan = _load_plan(args.plan, args.profile)
        # Without a site, a null target needs a path only in a job.json, and job ids
        # hash target names.
        jobs = expand(plan, site, require_paths=site is not None)
        if site is not None:
            check_node_counts(site, plan, jobs)
    warnings = plan_warnings(plan)
    if args.json:
        doc: dict[str, Any] = {
            "valid": True,
            "plan": plan.name,
            "jobs": len(jobs),
            "criteria": len(plan.criteria),
        }
        if warnings:
            doc["warnings"] = warnings
        output.out(json.dumps(doc))
        return
    for w in warnings:
        print(f"warning: {w['loc']}: {w['msg']}", file=sys.stderr)
    output.out(f"{plan.name}: valid, {len(jobs)} jobs, {len(plan.criteria)} criteria")


def _plan_expand(args: argparse.Namespace) -> None:
    if args.site is not None:
        _plan_expand_site(args)
        return
    from prism_bench.plan.expand import distinct_jobs

    plan, specs = _expand_plan(args.plan, args.json, profile=args.profile)
    jobs = []
    for name, _, spec in distinct_jobs(specs):
        path = Path(args.out, "jobs", spec.job_id, "job.json")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(spec.model_dump_json(indent=2) + "\n", encoding="utf-8")
        except OSError as err:
            raise UsageError(
                ErrorKind.USAGE, f"cannot write {path}: {err.strerror}"
            ) from None
        jobs.append({"job_id": spec.job_id, "job": name, "path": str(path)})
    if args.json:
        output.out(json.dumps({"plan": plan.name, "jobs": jobs}))
        return
    for job in jobs:
        output.out(f"{job['job_id']}  {job['job']}  {job['path']}")


def _plan_expand_site(args: argparse.Namespace) -> None:
    from prism_bench.plan.expand import expand, plan_warnings
    from prism_bench.sites import load_site, write_expansion

    with _details_on_stderr(args.json):
        profile = load_site(args.site)
        plan = _load_plan(args.plan, args.profile)
        specs = expand(plan, profile)
        manifest, warnings = write_expansion(profile, plan, specs, args.out)
    warnings += [f"{w['loc']}: {w['msg']}" for w in plan_warnings(plan)]
    jobs = [
        {
            "job_id": row["job_id"],
            "job": row["job"],
            "path": row["job_file"],
            "launch": row["launch"],
            "submit": row["submit"],
        }
        for row in manifest["jobs"]
    ]
    if args.json:
        doc = {
            "plan": plan.name,
            "site": profile.name,
            "manifest": str(Path(args.out).resolve() / "manifest.json"),
            "jobs": jobs,
            "warnings": warnings,
        }
        output.out(json.dumps(doc))
        return
    for warning in warnings:
        print(warning, file=sys.stderr)
    for job in jobs:
        output.out(f"{job['job_id']}  {job['job']}  {job['submit']}")


_Doc = TypeVar("_Doc", bound="BaseModel")


def _read_report_model(
    model: type[_Doc], path: Path | str, what: str, kind: ErrorKind = ErrorKind.USAGE
) -> _Doc:
    """Return the report input at `path` as `model`. Raises `kind` for a file
    that cannot be read, worded as `pathcheck.failed` words it. Raises kind
    `validation` as `<path> is not UTF-8`, as `<path> is not valid JSON` for any
    other input that `load_json` refuses, and as `invalid <what> <path>` for a
    lone surrogate escape or a document that `model` refuses."""
    from pydantic import ValidationError

    try:
        return load_model(model, Path(path).read_bytes())
    except OSError as err:
        raise pathcheck.failed(kind, "read", path, err) from None
    except UnicodeDecodeError:
        raise UsageError(ErrorKind.VALIDATION, f"{path} is not UTF-8") from None
    except ValidationError as err:
        raise model_error(f"{what} {path}", err) from None
    except ValueError as err:
        raise UsageError(
            ErrorKind.VALIDATION, f"{path} is not valid JSON: {err}"
        ) from None


def _is_campaign_dir(path: Path, kind: ErrorKind) -> bool:
    """Return whether `path` is a dir whose listing holds `campaign.json`, raising
    what `pathcheck.is_dir` and `pathcheck.entries` raise."""
    return pathcheck.is_dir(path, kind) and path / "campaign.json" in pathcheck.entries(
        path, kind, ".json"
    )


def _load_records(
    paths: Sequence[str],
    kind: ErrorKind = ErrorKind.USAGE,
    campaigns: Collection[Path] = (),
) -> tuple[dict[Path, "RunRecord"], dict[Path, dict[Path, "RunRecord"]]]:
    """Return the records at `paths`, each keyed by its file, in order, a directory's
    `*.json` files sorted by name, each `run_id` once from the first file that holds
    it, so a run that overlapping paths name twice is one repeat. Raises a
    `PrismError` of `kind` for a path whose stat, or a directory whose listing,
    fails with an errno other than ENOENT or ENOTDIR, and for a file that cannot
    be read, and `UsageError` with kind `validation` for one that is not UTF-8 or
    not valid JSON, is not a RunRecord, or differs from an earlier record with its
    `run_id`. A path in `campaigns`, a campaign dir that the caller found, reads
    its `records` dir. Also return, keyed by each such path, the records of its
    `records` dir, each `run_id` once from the first file there that holds it, as
    `--campaign` reads them, whichever path names that run first."""
    from prism_bench.record import RunRecord

    files: list[tuple[Path, Path | None]] = []
    listed: dict[Path, dict[str, tuple[Path, RunRecord]]] = {}
    for path in map(Path, paths):
        if path in campaigns:
            listed[path] = {}
            files.extend(
                (file, path)
                for file in pathcheck.entries(path / "records", kind, ".json")
            )
        elif pathcheck.is_dir(path, kind):
            files.extend(
                (file, None) for file in pathcheck.entries(path, kind, ".json")
            )
        else:
            files.append((path, None))
    seen: dict[str, tuple[Path, RunRecord]] = {}
    for file, campaign in files:
        record = _read_report_model(RunRecord, file, "record", kind)
        first, earlier = seen.setdefault(record.run_id, (file, record))
        if earlier != record:
            msg = f"records {first} and {file} have run_id {record.run_id} but differ"
            raise UsageError(ErrorKind.VALIDATION, msg)
        if campaign is not None:
            listed[campaign].setdefault(record.run_id, (file, record))
    return dict(seen.values()), {
        path: dict(own.values()) for path, own in listed.items()
    }


def _load_documents(
    model: type[_Doc], paths: Sequence[str], what: str
) -> dict[str, _Doc]:
    """Return the documents at `paths` as `model`, each keyed by its path as
    given. Raises `UsageError` with kind `usage` for a file that cannot be read,
    and kind `validation` for one that is not UTF-8 or not valid JSON, and,
    naming the file as `invalid <what> <path>`, for one that `model` refuses."""
    return {path: _read_report_model(model, path, what) for path in paths}


def _print_side_file_mismatch(file: Path, side: "SideFile") -> None:
    msg = f"{file.parent / side.path} does not match the sha256 {file} lists"
    print(f"prism report: {msg}; the report leaves it out", file=sys.stderr)


def _print_side_file_unreadable(file: Path, side: "SideFile", error: OSError) -> None:
    reason = error.strerror if error.strerror is not None else str(error)
    msg = f"cannot read {file.parent / side.path}: {reason}"
    print(f"prism report: {msg}; the report leaves it out", file=sys.stderr)


def _raw_phases(r: "RunRecord") -> dict[str, None] | None:
    """Return the phases whose raw docs `_side_files` parses for `r`, the
    `RAW_PHASES` of its scenario and then each phase it ran, or None when
    neither `RAW_PHASES` nor `CELL_RAW_PHASES` names its scenario. Raises nothing."""
    from prism_bench.evidence import CELL_RAW_PHASES, RAW_PHASES

    if r.scenario not in RAW_PHASES and r.scenario not in CELL_RAW_PHASES:
        return None
    return dict.fromkeys([*RAW_PHASES.get(r.scenario, ()), *(p.name for p in r.phases)])


def _side_files(
    loaded: Mapping[Path, "RunRecord"],
) -> tuple[
    dict[Path, "RunRecord"],
    dict[str, dict[str, list[Any]]],
    dict[Path, list["SideFile"]],
]:
    """Read and parse each listed raw side file whose name `_raw_slot` maps to
    an entry below, and no other side file. Return the records without each such
    file whose bytes do not match its listed sha256, and name each of those on
    stderr in record order. A file that cannot be read stays listed.
    Return those files too, by record file, in side-file order.

    Also return the raw docs by `run_id` for scenarios `RAW_PHASES` or
    `CELL_RAW_PHASES` names. For a scenario either names, return each of the
    record's phases and each kind of `RAW_PHASES` that it did not run, mapped
    to one entry per rank.
    Each entry is the parsed JSON object of its listed raw side file
    `r<rank>-<phase>.json`, or None when the file is unlisted, unreadable,
    mismatches its sha256, or holds no object that `load_json` accepts.
    `build_summary` reports a None as `missing raw rank <ranks>`, or as `no raw
    side file` when no rank of a raw phase has a doc. A record written before
    `side_files` lists no file, so none of its ranks has a doc.
    `evidence.with_cpu_policy` reads every phase's docs and keeps those of
    the phases that `raw_phase` names with `RAW_PHASES`, `CAVEAT_RAW_PHASES`,
    or `CELL_RAW_PHASES`."""
    from prism_bench.record import read_side_file

    raws: dict[str, dict[str, list[Any]]] = {}
    mismatched: dict[Path, set[int]] = {}
    for file, r in loaded.items():
        phases = _raw_phases(r)
        if phases is None:
            continue
        directory = file.parent
        world_size = r.ranks.world_size
        docs = raws[r.run_id] = {phase: [None] * world_size for phase in phases}
        for index, f in enumerate(r.side_files or []):
            slot = _raw_slot(f.path, phases, world_size) if f.kind == "raw" else None
            if slot is None:
                continue
            try:
                data = read_side_file(directory, f)
            except OSError:
                continue
            if data is None:
                mismatched.setdefault(file, set()).add(index)
                continue
            phase, rank = slot
            try:
                doc = load_json(data)
            except ValueError:
                doc = None
            if isinstance(doc, dict):
                docs[phase][rank] = doc
            del data, doc

    records = dict(loaded)
    dropped: dict[Path, list[SideFile]] = {}
    for file, r in loaded.items():
        mismatches = mismatched.get(file)
        if mismatches is None:
            continue
        kept = []
        omitted = []
        for index, f in enumerate(r.side_files or []):
            if index in mismatches:
                omitted.append(f)
                _print_side_file_mismatch(file, f)
            else:
                kept.append(f)
        dropped[file] = omitted
        records[file] = r.model_copy(update={"side_files": kept})
    return records, raws, dropped


def _raw_slot(
    path: str, phases: Collection[str], world_size: int
) -> tuple[str, int] | None:
    """Return the phase and rank of the slot that a raw side file's name
    identifies, or None, as for a rank of more than `RANK_DIGITS` digits."""
    from prism_bench.record import RANK_DIGITS

    name = re.fullmatch(r"r(\d+)-(.+)\.json", Path(path).name)
    if name is None or len(name[1]) > RANK_DIGITS or name[2] not in phases:
        return None
    rank = int(name[1])
    return (name[2], rank) if rank < world_size else None


def _policy_readings(
    loaded: Mapping[Path, "RunRecord"], given: str | None
) -> dict[str, list["PolicyReading"]]:
    """Return, by run id, the CPU policy readings that `prism report` may join to
    each record of `loaded`: those in the `policy` dir of the record file's
    campaign dir, its nearest parent that holds `campaign.json`, or for a file
    outside any campaign dir, those in the `--policy` dir `given`, else none.
    Each record reads one dir, so no reading of another campaign joins it.
    Raises `IoError` naming a `campaign.json` of a parent, which the user did not
    name, whose stat fails with an errno other than ENOENT or ENOTDIR."""
    from prism_bench.remote.policy import load_readings

    found: dict[Path, list[PolicyReading]] = {}
    out = {}
    for file, record in loaded.items():
        parents = file.resolve().parents
        home = next(
            (
                d
                for d in parents
                if pathcheck.is_file(d / "campaign.json", ErrorKind.IO_ERROR)
            ),
            None,
        )
        if home is not None:
            directory: Path | None = home / "policy"
        else:
            directory = None if given is None else Path(given).resolve()
        if directory is None:
            continue
        if directory not in found:
            found[directory] = load_readings([directory])
        out[record.run_id] = found[directory]
    return out


def _site_collector(site: "SiteProfile | None") -> str | None:
    """Return the `argv_digest` of the `cpu_policy.collector` of `site`, the
    empty string, which no reading's digest equals, for a site without one, or
    None without a site, which leaves each reading's collector unverified.
    Raises nothing."""
    from prism_bench.remote.policy import argv_digest

    if site is None:
        return None
    return "" if site.cpu_policy is None else argv_digest(site.cpu_policy.collector)


@contextmanager
def _pause_cyclic_gc() -> Iterator[None]:
    """Disable cyclic garbage collection for a report. A report holds every loaded
    record at once, and each full collection walks all of them. Restore the collector's
    enabled state when the block ends, even if it raises an exception."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


@_pause_cyclic_gc()
def _report_records(args: argparse.Namespace) -> int:
    """Print the report and return 0, or with a plan the verdict's exit code: 0
    on `pass` and 5 on `fail` or `inconclusive`. `--plan` is judged on the
    `--site` profile when given, and with the `--profile` run profile applied
    when given. With `--campaign`, `_campaign_reports` judges each campaign dir,
    and the report shows the first with the worst campaign's verdict. The CPU
    policy readings that `_policy_readings` gives join the raw docs through
    `evidence.with_cpu_policy`, against the site profile's collector when there is
    one (`_site_collector`). The text report opens with the run summary's answers
    and side-by-side tables, each target named by its `--label` and each record in its
    `--run`, then the table of the `--xcheck` documents of
    `render_xchecks`, then the campaign tables of `render_campaigns`, and ends
    with the disclosure of `disclosure.build_disclosure` of the records, of
    every campaign with `--campaign`. With
    `--out`, first write the summary, the disclosure, and with two or more
    `--campaign` dirs their noise document there. `--json` prints the summary's
    `agent_scaling`, `campaigns`, `survivorship`, `replication`, and
    `xchecks` rows, not the whole summary, the disclosure, and the
    noise document, and names the targets of its criteria and missing jobs as
    the summary does. Raises `UsageError` with kind `usage` when `--out` names an
    existing non-directory, `--campaign` comes with RECORD paths, `--run`,
    `--plan`, `--site`, `--profile`, or `--policy`, `--profile` comes without
    `--plan`, a `--label` comes without `--out` or is malformed, a `--run` is
    malformed, RECORD paths and `--run` come both, or neither without
    `--campaign`, `--run` comes with `--plan` or without `--out`, or `--noise`
    comes without two or more `--campaign` dirs, before any record loads, kind
    `validation` when a `--label` names no target of the records or gives two
    targets of one run one name, a `--run` holds no record, two runs hold one
    `run_id`, or the campaign dirs repeat a campaign or `--campaign` names
    different plans (`_campaign_dirs`), what `_load_documents` raises for an
    `--xcheck` or `--noise` file, also before any record loads, and `IoError`
    (kind `io_error`, exit 4) when a write fails, a campaign's attempt marker
    cannot be read, or a shipped file cannot be read or is not UTF-8.
    A campaign dir among RECORD or `--run` paths adds its campaign tables and
    keeps its plan's target names on its plan cells. Without `--plan`, the
    summary counts each campaign job once per run, target label, target paths,
    and neighbor paths for `missing_jobs` and the plan jobs gate. The summary
    labels each attempt by its campaign job. `--plan` also counts the campaign's
    lost and unknown attempts.
    The report runs with cyclic garbage collection disabled and restores the
    collector's prior state, even on error."""
    # Imported here so `--version` never loads pydantic.
    from prism_bench.crosscheck import XcheckDocument
    from prism_bench.disclosure import build_disclosure
    from prism_bench.plan.evaluate import evaluate
    from prism_bench.replication import NoiseDoc
    from prism_bench.report import (
        render_answers,
        render_campaigns,
        render_json,
        render_text,
        render_xchecks,
    )
    from prism_bench.summary import CampaignJobs, build_summary, job_scenarios
    from prism_bench.survivorship import lost_by_job

    out = None if args.out is None else Path(args.out)
    # os.path, unlike Path in Python 3.10 to 3.12, returns False on PermissionError,
    # so an unsearchable parent reaches export and fails as `io_error`.
    if out is not None and os.path.exists(out) and not os.path.isdir(out):
        raise UsageError(ErrorKind.USAGE, "--out must be a directory")
    if args.campaign and (args.records or args.run):
        msg = (
            "--campaign reads the records of the campaign dir; drop the RECORD paths "
            "and --run"
        )
        raise UsageError(ErrorKind.USAGE, msg)
    if args.campaign and (args.plan or args.site or args.profile or args.policy):
        msg = (
            "--campaign reads the plan, site, and CPU policy readings of the "
            "campaign dir; drop --plan, --site, --profile, and --policy"
        )
        raise UsageError(ErrorKind.USAGE, msg)
    if args.profile is not None and args.plan is None:
        raise UsageError(ErrorKind.USAGE, "--profile needs --plan")
    if args.label and args.out is None:
        raise UsageError(ErrorKind.USAGE, "--label needs --out")
    labels = _labels(args.label)
    runs = _runs(args.run)
    if not args.campaign and bool(runs) == bool(args.records):
        msg = "give RECORD paths, --run NAME=PATH, or --campaign DIR"
        raise UsageError(ErrorKind.USAGE, msg)
    if runs and args.plan is not None:
        raise UsageError(ErrorKind.USAGE, "--run does not take --plan")
    if runs and args.out is None:
        raise UsageError(ErrorKind.USAGE, "--run needs --out")
    noise = None
    if args.noise is not None:
        if len(args.campaign) < 2:
            msg = "--noise needs two or more --campaign dirs"
            raise UsageError(ErrorKind.USAGE, msg)
        docs = _load_documents(NoiseDoc, [args.noise], "noise document")
        noise = (args.noise, docs[args.noise])
    xchecks = _load_documents(XcheckDocument, args.xcheck, "cross-check")
    run_of: dict[str, str] = {}
    attempts: list[AttemptRow] = []
    cells: list[SurvivorshipRow] = []
    campaigns: list[CampaignRow] = []
    campaign_jobs: list[CampaignJobs] = []
    anchors: list[AnchorRow] = []
    replication: list[ReplicationRow] = []
    campaign_noise: NoiseDoc | None = None
    site: SiteProfile | None
    plan: QualificationPlan | None
    verdict: PlanVerdict | None
    disclosed: list[RunRecord] = []
    if args.campaign:
        (
            first,
            disclosed,
            attempts,
            cells,
            campaigns,
            campaign_jobs,
            anchors,
            replication,
            campaign_noise,
        ) = _campaign_reports(args.campaign, labels, args.json, noise)
        loaded, raws, site, plan, verdict, dropped = first
    else:
        paths = [p for group in runs.values() for p in group] if runs else args.records
        given = [p for p in paths if _is_campaign_dir(Path(p), ErrorKind.USAGE)]
        found = []
        if given:
            with _details_on_stderr(args.json):
                found = _campaign_dirs(given, same_plan=False)
        campaign_paths = {directory for directory, _, _ in found}
        path_runs = {Path(p): name for name, paths in runs.items() for p in paths}
        if runs:
            loaded, run_of, listed = _run_records(runs, campaign_paths)
        else:
            loaded, listed = _load_records(args.records, campaigns=campaign_paths)
        site = None if args.site is None else _load_site(args.site, args.json)
        side_records, raw_docs, dropped = _side_files(loaded)
        loaded, raws = _with_policy(side_records, raw_docs, site, args.policy)
        for directory, campaign, name in found:
            campaign_site = _load_site(str(directory / "site.yaml"), args.json)
            mine = listed[directory]
            _, local_docs, _ = _side_files(
                {file: r for file, r in mine.items() if file not in loaded}
            )
            own, own_raws = _with_policy(
                mine, raw_docs | local_docs, campaign_site, None
            )
            _, specs, tried, survived, row, anchor_runs = _judge_campaign(
                directory,
                campaign,
                name,
                campaign_site,
                own,
                own_raws,
                labels={},
                as_json=args.json,
            )
            attempts += tried
            cells += survived
            campaigns.append(row)
            campaign_jobs.append(
                CampaignJobs(
                    name,
                    campaign_site,
                    specs,
                    path_runs.get(directory),
                    {r.run_id for r in own.values()},
                )
            )
            anchors += anchor_runs
        plan, verdict = None, None
        if args.plan is not None:
            plan, _ = _expand_plan(
                args.plan,
                args.json,
                profile=args.profile,
                require_paths=False,
                site=site,
            )
            verdict = evaluate(
                plan,
                list(loaded.values()),
                site,
                raws,
                lost_by_job(attempts, unknown=True),
            )
    records = list(loaded.values())
    if not args.campaign:
        disclosed = records
    summary = build_summary(
        records,
        plan,
        verdict,
        site,
        labels,
        run_of,
        raws,
        attempts,
        cells,
        campaigns,
        anchors,
        xchecks,
        replication=replication,
        campaign_jobs=campaign_jobs,
    )
    disclosure = build_disclosure(disclosed)
    # The summary's criteria and missing jobs carry the --label names of their
    # targets.
    labelled = (
        None
        if verdict is None
        else verdict.model_copy(update={"results": summary.criteria})
    )
    missing = summary.missing_jobs
    written: list[str] = []
    if out is not None:
        from prism_bench.export import export

        paths, left_out = export(
            summary, loaded, out, disclosure, campaign_noise, dropped=dropped
        )
        for file, side, error in left_out:
            if error is None:
                _print_side_file_mismatch(file, side)
            else:
                _print_side_file_unreadable(file, side, error)
        written = [path.relative_to(out).as_posix() for path in paths]
    if args.json:
        doc = render_json(
            records,
            labelled,
            missing,
            written,
            summary,
            raws,
            disclosure,
            campaign_noise,
        )
        text = json.dumps(doc) + "\n"
    else:
        paths_of = {file.as_posix(): r for file, r in loaded.items()}
        text = (
            render_answers(summary, paths_of)
            + render_xchecks(summary)
            + render_campaigns(summary)
            + render_text(
                records,
                labelled,
                {row.run_id: row.target_label for row in summary.runs},
                {row.run_id for row in summary.runs if not row.selected},
                raws,
                disclosure,
                {row.run_id for row in summary.runs if row.wrong_work},
                job_scenarios(summary),
                nodes_csv=out / "csv/nodes.csv"
                if out is not None and "csv/nodes.csv" in written
                else None,
                node_runs={row.run_id for row in summary.nodes},
            )
        )
    code = (
        0
        if verdict is None or verdict.verdict == "pass"
        else ErrorKind(f"verdict_{verdict.verdict}").exit_code
    )
    with output.keep_code(code):
        output.out(text, end="")
    return code


class _Judged(NamedTuple):
    """The campaign a report shows: its records keyed by file, their raw docs, its site,
    its plan, the plan's verdict, and the side files that `_side_files` dropped from its
    records, by record file, which `_campaign_reports` sets."""

    loaded: dict[Path, "RunRecord"]
    raws: dict[str, dict[str, list[Any]]]
    site: "SiteProfile"
    plan: "QualificationPlan"
    verdict: "PlanVerdict"
    dropped: Mapping[Path, Sequence["SideFile"]] = {}


def _campaign_reports(
    given: Sequence[str],
    labels: Mapping[str, str],
    as_json: bool,
    noise: tuple[str, "NoiseDoc"] | None,
) -> tuple[
    _Judged,
    list["RunRecord"],
    list["AttemptRow"],
    list["SurvivorshipRow"],
    list["CampaignRow"],
    list["CampaignJobs"],
    list["AnchorRow"],
    list["ReplicationRow"],
    "NoiseDoc | None",
]:
    """Judge each campaign dir of `given`, as `_campaign_dirs` names them, on the
    `plan.yaml` and `site.yaml` it holds, and return the first one judged, with
    the worst verdict of all, `fail` before `inconclusive` before `pass`, then the
    records, attempts, plan cells, `campaigns` row, expanded jobs, and anchor
    runs of every one. The expanded jobs let the summary label the attempts.
    The first campaign's results gain the `_campaign_result` of each later one
    whose verdict is worse, so every sentence and gate that reads the results
    agrees with the worst verdict. The verdict of each
    reads its records under `records`, canary and quarantined records left out,
    and its lost attempts and those whose outcome is unknown, as
    `survivorship.lost_by_job` gives them with `unknown`. `labels`
    renames the targets of the plan cells. Two or more campaigns also return
    the `replication_rows` of their summaries, of the `retained_reasons` of
    their verdicts, and of their plans' planned jobs, judged against `noise`,
    the `--noise` file and its document, and their `noise_doc`, and one returns
    no row and None. Raises
    what `_campaign_dirs`, `_load_records`, `_load_site`, and `_expand_plan`
    raise, and `IoError` (kind `io_error`, exit 4) naming an attempt marker,
    or a dir of attempts, that cannot be read."""
    from prism_bench.plan.evaluate import retained_reasons, worst_verdict
    from prism_bench.replication import CampaignSummary, noise_doc, replication_rows
    from prism_bench.summary import CampaignJobs, build_summary

    disclosed: list[RunRecord] = []
    judged: list[_Judged] = []
    planned: list[tuple[dict[str, list[str]], list[PlannedJob]]] = []
    campaign_jobs: list[CampaignJobs] = []
    attempts, cells, rows, anchors = [], [], [], []
    with _details_on_stderr(as_json):
        campaigns = _campaign_dirs(given, same_plan=True)
    for directory, campaign, name in campaigns:
        site = _load_site(str(directory / "site.yaml"), as_json)
        found = directory / "records"
        io = ErrorKind.IO_ERROR
        loaded, raws, dropped = _with_raws(
            _load_records([str(found)] if pathcheck.is_dir(found, io) else [], io)[0],
            site,
            None,
        )
        judgment, specs, tried, survived, row, runs = _judge_campaign(
            directory, campaign, name, site, loaded, raws, labels, as_json
        )
        judged.append(judgment._replace(dropped=dropped))
        campaign_jobs.append(
            CampaignJobs(name, site, specs, None, {r.run_id for r in loaded.values()})
        )
        jobs = [p for p in specs if p.spec.anchor is None]
        planned.append((retained_reasons(judgment.plan, specs, judgment.verdict), jobs))
        disclosed.extend(loaded.values())
        attempts += tried
        cells += survived
        rows.append(row)
        anchors += runs
    worst = worst_verdict(r.verdict for r in rows)
    first = judged[0].verdict
    worse = [
        result
        for row, j in zip(rows[1:], judged[1:])
        if (result := _campaign_result(row.name, first, j.verdict)) is not None
    ]
    verdict = first.model_copy(
        update={"verdict": worst, "results": [*first.results, *worse]}
    )
    shown = judged[0]._replace(verdict=verdict)
    if len(rows) == 1:
        return shown, disclosed, attempts, cells, rows, campaign_jobs, anchors, [], None
    measured = [
        CampaignSummary(
            row.name,
            row.nonce,
            list(j.loaded.values()),
            build_summary(
                list(j.loaded.values()), j.plan, None, j.site, labels, None, j.raws
            ),
            j.raws,
            reasons,
            jobs,
        )
        for row, j, (reasons, jobs) in zip(rows, judged, planned)
    ]
    replication = replication_rows(measured, noise)
    doc = noise_doc(shown.plan.name, measured, replication)
    return (
        shown,
        disclosed,
        attempts,
        cells,
        rows,
        campaign_jobs,
        anchors,
        replication,
        doc,
    )


def _judge_campaign(
    directory: Path,
    campaign: "Campaign",
    name: str,
    site: "SiteProfile",
    loaded: dict[Path, "RunRecord"],
    raws: dict[str, dict[str, list[Any]]],
    labels: Mapping[str, str],
    as_json: bool,
) -> tuple[
    _Judged,
    list["PlannedJob"],
    list["AttemptRow"],
    list["SurvivorshipRow"],
    "CampaignRow",
    list["AnchorRow"],
]:
    """Judge the plan in `directory` on its loaded records, raws and attempts.
    Return the judgment, expanded jobs, attempts, labelled plan cells, campaign
    row and anchor runs. Raises what `_expand_plan` raises and `IoError` naming
    an attempt marker or dir that cannot be read."""
    from prism_bench.plan.evaluate import evaluate
    from prism_bench.storage.posix import IoError
    from prism_bench.summary import (
        ENDED,
        CampaignRow,
        anchor_drift,
        anchor_rows,
        campaign_sbatch,
        outside_window,
    )
    from prism_bench.survivorship import attempt_rows, lost_by_job, survivorship

    plan, specs = _expand_plan(
        str(directory / "plan.yaml"), as_json, require_paths=False, site=site
    )
    records = list(loaded.values())
    try:
        tried = attempt_rows(directory, campaign, name, records)
    except OSError as err:
        raise IoError(f"cannot read {err.filename}: {err.strerror}") from None
    verdict = evaluate(plan, records, site, raws, lost_by_job(tried, unknown=True))
    cells = survivorship(name, plan, specs, tried, labels)
    outcomes = Counter(a.outcome for a in tried)
    runs = anchor_rows(name, site, specs, records)
    drift, state, bound = anchor_drift(runs)
    row = CampaignRow(
        name=name,
        nonce=campaign.nonce,
        records=len(loaded),
        attempts=sum(outcomes[o] for o in ENDED),
        lost=outcomes["lost"],
        not_started=outcomes["not_started"],
        max_job_minutes=campaign.max_job_minutes,
        sbatch=campaign_sbatch(site.launch),
        verdict=verdict.verdict,
        anchor_drift=drift,
        anchor_drift_lower_bound=bound,
        anchor_state=state,
        outside_window=outside_window(runs, specs, records),
    )
    return _Judged(loaded, raws, site, plan, verdict), specs, tried, cells, row, runs


def _campaign_result(
    name: str, first: "PlanVerdict", other: "PlanVerdict"
) -> "CriterionResult | None":
    """Return the result that campaign `name`, whose verdict `other` is worse than
    the first campaign's `first`, adds to the first one's: its first result that
    did not pass, with metric `campaign` and reason `campaign <name>: <its
    criterion_line>` without the cell, which the result keeps, else None when
    `other` is not worse. Raises nothing."""
    from prism_bench.plan.evaluate import worst_verdict
    from prism_bench.summary import criterion_line

    if (
        other.verdict == first.verdict
        or worst_verdict([first.verdict, other.verdict]) == first.verdict
    ):
        return None
    r = next(r for r in other.results if r.verdict == other.verdict)
    cellless = r.model_copy(update={"cell": {}})
    return r.model_copy(
        update={
            "metric": "campaign",
            "reason": f"campaign {name}: {criterion_line(cellless, False)}",
            "phase": None,
            "aggregate": None,
            "observed": None,
            "op": None,
            "value": None,
            "unit": None,
            "baseline_target": None,
        }
    )


def _campaign_dirs(
    given: Sequence[str], *, same_plan: bool
) -> list[tuple[Path, "Campaign", str]]:
    """Return each campaign dir of `given` with its campaign and its name in the
    report: the campaign's name, or `<name>@<k>` for the `k`th dir of `given`,
    from 1, when another dir's campaign has the same name. Raises `UsageError`
    with kind `validation` for a dir without a valid `campaign.json`, as
    `load_campaign` does, for a dir whose plan differs from the first one's with
    `same_plan` (`--campaign`), and for two dirs of one campaign: one path, or one
    nonce. Raises `IoError` (kind `io_error`, exit 4) naming a `campaign.json`
    that this host cannot read, as `load_campaign` does."""
    from prism_bench.remote.campaign import load_campaign

    found = [(Path(d), load_campaign(Path(d))) for d in given]
    first_dir, first = found[0]
    prefix = "--campaign " if same_plan else ""
    for i, (directory, campaign) in enumerate(found):
        if same_plan and campaign.plan_sha256 != first.plan_sha256:
            msg = (
                f"--campaign {directory} runs plan {campaign.plan_sha256[:12]}, but "
                f"--campaign {first_dir} runs {first.plan_sha256[:12]}; give "
                "campaigns of one plan; name campaign dirs of different plans as "
                "RECORD paths"
            )
            raise UsageError(ErrorKind.VALIDATION, msg)
        for other, seen in found[:i]:
            if other.resolve() == directory.resolve() or (
                campaign.nonce is not None and campaign.nonce == seen.nonce
            ):
                msg = f"{prefix}{other} and {directory} are one campaign"
                raise UsageError(ErrorKind.VALIDATION, msg)
    names = Counter(c.name for _, c in found)
    return [
        (d, c, c.name if names[c.name] == 1 else f"{c.name}@{k}")
        for k, (d, c) in enumerate(found, 1)
    ]


def _load_site(path: str, as_json: bool) -> "SiteProfile":
    """Return the site profile at `path`. Without `--json`, an invalid profile
    first prints one line per error on stderr, as `_print_details` does."""
    from prism_bench.sites.profile import load_site

    with _details_on_stderr(as_json):
        return load_site(path)


def _with_raws(
    loaded: Mapping[Path, "RunRecord"], site: "SiteProfile | None", policy: str | None
) -> tuple[
    dict[Path, "RunRecord"],
    dict[str, dict[str, list[Any]]],
    dict[Path, list["SideFile"]],
]:
    """Return `loaded` with `_side_files` and `_filled` applied, and the
    raw docs that `_side_files` parses joined with the CPU policy readings of
    `_policy_readings` from the `--policy` dir `policy`, against the collector
    of `site`. Also return the files that `_side_files` drops, by record file.
    Raises `IoError` as `_policy_readings` does."""
    records, raw_docs, dropped = _side_files(loaded)
    records, raws = _with_policy(records, raw_docs, site, policy)
    return records, raws, dropped


def _with_policy(
    records: Mapping[Path, "RunRecord"],
    raw_docs: Mapping[str, Mapping[str, list[Any]]],
    site: "SiteProfile | None",
    policy: str | None,
) -> tuple[dict[Path, "RunRecord"], dict[str, dict[str, list[Any]]]]:
    """Join CPU policy readings to `raw_docs` for `records`, against the
    collector of `site`, then apply `_filled` to the records. Raises `IoError`
    as `_policy_readings` does."""
    from prism_bench.evidence import with_cpu_policy

    raws = with_cpu_policy(
        list(records.values()),
        raw_docs,
        _policy_readings(records, policy),
        _site_collector(site),
    )
    return {file: _filled(r, raws) for file, r in records.items()}, raws


def _filled(r: "RunRecord", raws: Mapping[str, Mapping[str, list[Any]]]) -> "RunRecord":
    """Return `r`, or for a `swarm.board` record, `r` with the per-call counts of
    its race check filled from the raw docs in `raws`, as `fill_calls` does."""
    if r.scenario != "swarm.board":
        return r
    from prism_bench.scenarios.swarm_board import fill_calls

    return fill_calls(r, raws.get(r.run_id, {}).get("race") or [])


def _labels(given: Sequence[str]) -> dict[str, str]:
    """Return the `--label TARGET=NAME` values as a map from target to name,
    split at the last `=`. Raises `UsageError` with kind `usage` for a value
    without `=`, with an empty side, or naming one target twice, and for a NAME
    with a comma, which separates the entries of a target list's label."""
    labels: dict[str, str] = {}
    for value in given:
        target, _, name = value.rpartition("=")
        if not target or not name or target in labels:
            msg = f"--label {value!r}: give TARGET=NAME once per target"
            raise UsageError(ErrorKind.USAGE, msg)
        if "," in name:
            msg = f"--label {value!r}: a NAME has no comma"
            raise UsageError(ErrorKind.USAGE, msg)
        labels[target] = name
    return labels


def _runs(given: Sequence[str]) -> dict[str, list[str]]:
    """Return the `--run NAME=PATH` values as a map from run name to its paths, in
    first-seen order, split at the first `=`. Raises `UsageError` with kind
    `usage` for a value without `=` or with an empty side."""
    runs: dict[str, list[str]] = {}
    for value in given:
        name, _, path = value.partition("=")
        if not name or not path:
            raise UsageError(ErrorKind.USAGE, f"--run {value!r}: give NAME=PATH")
        runs.setdefault(name, []).append(path)
    return runs


def _run_records(
    runs: Mapping[str, Sequence[str]], campaigns: Collection[Path] = ()
) -> tuple[
    dict[Path, "RunRecord"],
    dict[str, str],
    dict[Path, dict[Path, "RunRecord"]],
]:
    """Return the records of each run of `runs`, keyed by file as `_load_records`
    loads its paths, and the run name of each `run_id`. Paths in `campaigns`
    supply records from their `records` dirs, and the third map holds each one's
    records as `_load_records` returns them. Raises
    `UsageError` with kind `validation` for a run whose paths hold no record,
    since the next run would silently become the baseline, and for a `run_id`
    that two runs hold, since one record cannot be both sides of a comparison."""
    records: dict[Path, RunRecord] = {}
    run_of: dict[str, str] = {}
    listed: dict[Path, dict[Path, RunRecord]] = {}
    for name, paths in runs.items():
        loaded, own = _load_records(paths, campaigns=campaigns)
        if not loaded:
            msg = f"--run {name}: no records in {', '.join(paths)}"
            raise UsageError(ErrorKind.VALIDATION, msg)
        for file, r in loaded.items():
            if run_of.setdefault(r.run_id, name) != name:
                msg = f"run_id {r.run_id} is in --run {run_of[r.run_id]} and {name}"
                raise UsageError(ErrorKind.VALIDATION, msg)
            records[file] = r
        listed.update(own)
    return records, run_of, listed


def _remote_probe(args: argparse.Namespace) -> None:
    from prism_bench.remote.facts import probe

    workdir = args.workdir
    if workdir is not None:
        if not workdir.startswith("/"):
            raise UsageError(ErrorKind.USAGE, "--workdir must be an absolute path")
        try:
            workdir.encode()
        except UnicodeEncodeError:
            path = os.fsencode(workdir).decode(errors="replace")
            raise UsageError(
                ErrorKind.VALIDATION, f"--workdir {path} is not UTF-8"
            ) from None
    facts = probe(_probe_access(args), workdir)
    output.out(facts.model_dump_json(by_alias=True, indent=None if args.json else 2))


def _remote_site(args: argparse.Namespace) -> None:
    from prism_bench.remote.interview import interview

    with _details_on_stderr(args.json):
        draft = interview(Path(args.answers), Path(args.out), args.sets, args.reprobe)
    output.out(draft.model_dump_json(by_alias=True, indent=None if args.json else 2))


def _site_init(args: argparse.Namespace) -> None:
    """Write the profile that `init_site` drafts, refusing an existing `--out`
    without `--force` before the probe runs, then print the validation result of
    the written file, the warnings, and the next commands. An error before the
    write also prints one `<loc>: <msg>` line per detail on stderr."""
    from prism_bench.remote.facts import probe
    from prism_bench.sites import init
    from prism_bench.sites.profile import load_site

    out = Path(args.out)
    if pathcheck.exists(out, ErrorKind.USAGE) and not args.force:
        raise _exists_error(out)
    try:
        answers = {} if args.answers is None else init.load_answers(args.answers)
        access = _init_access(args)
        facts = probe(access, None)
        batch = args.yes or args.answers is not None
        ask = init.default_answer if batch else init.terminal(sys.stdin, sys.stderr)
        profile, warnings = init.init_site(facts, access, answers, ask)
    except PrismError as err:
        _print_details(err)
        raise
    try:
        out.write_text(init.render_site(profile, facts), encoding="utf-8")
    except OSError as err:
        raise UsageError(
            ErrorKind.USAGE, f"cannot write {out}: {err.strerror}"
        ) from None
    site = load_site(out)
    quoted = shlex.quote(str(out))
    output.out(
        f"{out}: valid prism.site/v1, scheduler {site.scheduler}, mounts "
        f"{', '.join(site.mounts)}"
    )
    for warning in warnings:
        output.out(f"warning: {warning}")
    output.out("next:")
    output.out(f"  prism plan expand PLAN --site {quoted} --out DIR")
    if site.install.platforms:
        output.out(f"  prism remote deploy --site {quoted}")
    assert site.limits is not None
    output.out(
        f"  prism remote submit --site {quoted} --plan PLAN --campaign DIR "
        f"--max-node-hours {site.limits.max_node_hours:g}"
    )


def _exists_error(out: Path) -> UsageError:
    return UsageError(ErrorKind.USAGE, f"{out} exists; pass --force to replace it")


def _init_access(args: argparse.Namespace) -> "Access":
    """Return the access that `--via`, `--host`, `--user`, `--port`, and `--jump`
    name. Raises `UsageError` kind `usage` for `--via ssh` without `--host` or an
    ssh flag without `--via ssh`, and kind `validation` for a value the access
    rules reject."""
    from pydantic import ValidationError

    from prism_bench.sites.profile import LocalAccess, SshAccess

    ssh = {"host": args.host, "user": args.user, "port": args.port, "jump": args.jump}
    if args.via == "local":
        if given := [f"--{k}" for k, v in ssh.items() if v is not None]:
            msg = f"{', '.join(given)} needs --via ssh"
            raise UsageError(ErrorKind.USAGE, msg)
        return LocalAccess(via="local")
    if args.host is None:
        raise UsageError(ErrorKind.USAGE, "--via ssh needs --host")
    try:
        return SshAccess(via="ssh", **ssh)
    except ValidationError as err:
        details = validation_details(err, loc=lambda p: f"--{p[0]}")
        raise UsageError(
            ErrorKind.VALIDATION, "the ssh flags are invalid", details=details
        ) from None


def _remote_deploy(args: argparse.Namespace) -> None:
    from prism_bench.remote.bundle import deploy
    from prism_bench.sites.profile import load_site

    wheelhouse = None if args.wheelhouse is None else Path(args.wheelhouse)
    # A failed step's message only names the step, and its details say why.
    with _details_on_stderr(args.json, PrismError):
        doc = deploy(load_site(args.site), wheelhouse, args.promote)
    output.out(json.dumps(doc, indent=None if args.json else 2))


def _remote_submit(args: argparse.Namespace) -> None:
    from prism_bench.remote.campaign import submit

    with tempfile.TemporaryDirectory() as tmp:
        _print_remote(
            args,
            lambda: submit(
                args.site,
                _submitted_plan(args.plan, args.profile, Path(tmp)),
                args.campaign,
                args.max_node_hours,
                args.only,
                args.retry,
            ),
        )


def _submitted_plan(path: str, profile: "RunProfile | None", tmp: Path) -> str:
    """Return `path` without `profile`, else the path of a copy of that plan, with
    the profile applied, written into the directory `tmp`. Submit stores the plan
    it gets as the campaign's plan, so later submits, status, and the report read
    the profile's params from it. Raises what `load_plan` raises."""
    if profile is None:
        return path
    import yaml

    plan = _load_plan(path, profile)
    # Unset fields stay unset, as `expand` reads a job's unset `repeat` as the
    # plan's default.
    doc = plan.model_dump(mode="json", by_alias=True, exclude_unset=True)
    copy = tmp / Path(path).name
    copy.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return str(copy)


def _remote_status(args: argparse.Namespace) -> None:
    from prism_bench.remote.campaign import status

    _print_remote(args, lambda: status(args.campaign, args.site, args.wait_s))


def _remote_follow(args: argparse.Namespace) -> int:
    """Run `follow`, then the report it reaches, with `--out` for `--report-out`
    and `--json` only for `--json`, and return the report's exit code, or 0 after
    a stop for a decision. A stop, an error, and Ctrl-C print the follow command
    that resumes, with every flag given here."""
    from prism_bench.remote.follow import follow

    resume = ["prism", "remote", "follow", "--campaign", args.campaign]
    resume += ["--site", args.site] if args.site else []
    resume += ["--wait-s", str(args.wait_s)] if args.wait_s else []
    resume += ["--report-out", args.report_out] if args.report_out else []
    resume += ["--json"] if args.json else []
    try:
        report = follow(
            args.campaign,
            args.site,
            args.wait_s,
            resume=resume,
            as_json=args.json,
            clock=MonotonicClock(),
        )
    except PrismError as err:
        if not args.json:
            _print_details(err)
            print(f"resume after the fix: {shlex.join(resume)}", file=sys.stderr)
        raise
    except KeyboardInterrupt:
        sys.stderr.write(
            f"prism: the campaign is intact; resume with: {shlex.join(resume)}\n"
        )
        raise
    if report is None:
        return 0
    argv = [a for a in report[1:] if a != "--json"]
    argv += ["--out", args.report_out] if args.report_out else []
    argv += ["--json"] if args.json else []
    parsed = build_parser().parse_args(argv)
    code: int = parsed.handler(parsed)
    return code


def _remote_fetch(args: argparse.Namespace) -> None:
    from prism_bench.remote.fetch import fetch

    _print_remote(args, lambda: fetch(args.campaign))


def _remote_cancel(args: argparse.Namespace) -> None:
    from prism_bench.remote.campaign import cancel

    _print_remote(args, lambda: cancel(args.campaign, args.only))


def _remote_campaigns(args: argparse.Namespace) -> None:
    from prism_bench.remote.campaign import list_campaigns

    _print_remote(args, lambda: list_campaigns(args.site))


def _print_remote(args: argparse.Namespace, run: Callable[[], dict[str, Any]]) -> None:
    """Print the document a campaign command returns. Without `--json`, an error
    also prints its details to stderr, where a failed remote step says why it
    failed."""
    with _details_on_stderr(args.json, PrismError):
        doc = run()
    output.out(json.dumps(doc, indent=None if args.json else 2))


def _probe_access(args: argparse.Namespace) -> "Access":
    """Return the access model of `--site`, or the one `--exec` names: none for
    `''`, else `via: command`. Raises `UsageError` with kind `validation` for a site
    without `access` or an `--exec` the access rules reject."""
    from pydantic import ValidationError

    from prism_bench.sites.profile import CommandAccess, LocalAccess, load_site

    if args.site is not None:
        with _details_on_stderr(args.json):
            profile = load_site(args.site)
        if profile.access is None:
            msg = "remote probe needs an access block"
            raise UsageError(
                ErrorKind.VALIDATION,
                f"site {profile.name} has no access block",
                details=[{"loc": "access", "msg": msg}],
            )
        return profile.access
    try:
        argv = shlex.split(args.exec)
    except ValueError as err:
        raise UsageError(ErrorKind.USAGE, f"cannot split --exec: {err}") from None
    if not argv:
        return LocalAccess(via="local")
    try:
        return CommandAccess(via="command", exec=argv)
    except ValidationError as err:
        error = UsageError(
            ErrorKind.VALIDATION,
            "--exec is not a valid access argv",
            details=validation_details(err, loc=lambda _: "--exec"),
        )
        if not args.json:
            _print_details(error)
        raise error from None


def _report(
    as_json: bool,
    kind: ErrorKind,
    message: str,
    rank: int | None = None,
    details: Sequence[Mapping[str, Any]] = (),
    *,
    stdout_failed: bool = False,
) -> int:
    """Print an error and return its exit code.

    The error document goes to stdout with `--json`, and
    `prism: error: <message>` goes to stderr without it. When stdout fails here,
    the stdout notice and then the error go to stderr. `stdout_failed` says the
    error is stdout's own failure, which then goes to stderr with no notice.
    """
    if as_json:
        error = {"kind": kind.value, "message": message, "rank": rank}
        text = json.dumps({"error": {**error, "details": list(details)}})
    else:
        text = f"prism: error: {message}"
    if stdout_failed:
        output.discard_stdout()
    else:
        try:
            if as_json:
                output.out(text, flush=True)
                return kind.exit_code
            output.flush_out()
        except StdoutClosed:
            output.end_stdout()
        except OSError as err:
            output.end_stdout(err)
    sys.stderr.write(text + "\n")
    return kind.exit_code


def _os_error(err: OSError) -> tuple[str, dict[str, str | None]]:
    number = err.errno
    name = errno.errorcode.get(number) if number is not None else None
    details = {"errno": name, "path": None}
    if isinstance(err, StdoutError):
        return output.cannot_write(err), details
    paths = []
    for key, filename in (("path", err.filename), ("path2", err.filename2)):
        if filename is not None:
            path = (
                os.fsdecode(filename) if isinstance(filename, bytes) else str(filename)
            )
            details[key] = path
            paths.append(path)
    if number is None:
        return str(err) or type(err).__name__, details
    message = f"{err.strerror or 'IO error'} ({name or number})"
    return (f"{' -> '.join(paths)}: {message}" if paths else message), details


def _report_os_error(as_json: bool, err: OSError, *, debug: bool) -> int:
    if debug:
        traceback.print_exc()
    message, detail = _os_error(err)
    return _report(
        as_json,
        ErrorKind.IO_ERROR,
        message,
        details=[detail],
        stdout_failed=isinstance(err, StdoutError),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI on `argv`, or on `sys.argv[1:]` when None, and return the exit code.

    A `PrismError` returns `kind.exit_code`, so a bad flag, a missing or unknown
    subcommand, and an unknown scenario return 2 with kind `usage` or
    `unknown_scenario`. An `OSError` returns 4 with kind `io_error`, the path when
    present, strerror, and errno name in its message, and the errno name and path
    in `details`. Its traceback goes to stderr only under `--log-level debug`.
    Any other exception is a bug. It prints its traceback to stderr and returns
    70 with kind `internal`. With `--json` anywhere in `argv`, an error prints as
    one `{"error": {"kind", "message", "rank", "details"}}` document on stdout.
    Without `--json` it prints one `prism: error: <message>` line on stderr.
    A `PrismError`'s message ends with the notes that `errors.error_notes` gives,
    as `; close of <path> raised EIO`.
    `KeyboardInterrupt` returns 130 and prints `prism: interrupted` on stderr,
    with or without `--json`. `Terminated` returns 143 and prints `prism: terminated`.
    `--version` and `--help` print to stdout and raise `SystemExit(0)`.
    A stdout failure is reported once on stderr. If it is the only failure,
    EPIPE prints `prism: stdout closed` and returns 141, and another errno
    returns 4 with kind `io_error`, whose line or document is its only report.
    Otherwise the command keeps the exit code it decided, and the failure
    prints `prism: stdout closed` or
    `prism: cannot write stdout: <strerror> (<errno name>)`, before the error
    when `main` reports one.
    """
    args_list = sys.argv[1:] if argv is None else list(argv)
    as_json = "--json" in args_list
    debug = False
    code: int = 0
    try:
        try:
            args = build_parser().parse_args(args_list)
            debug = args.log_level == "debug"
            logging.basicConfig(
                stream=sys.stderr, level=args.log_level.upper(), force=True
            )
            log.debug("dispatch %s", args.command)
            code = args.handler(args) or 0
        except PrismError as err:
            message = f"{err.message}{error_notes(err)}"
            code = _report(as_json, err.kind, message, err.rank, err.details)
        except OSError as err:
            code = _report_os_error(as_json, err, debug=debug)
        except KeyboardInterrupt:
            # A terminal sends Ctrl-C's SIGINT to its whole foreground process group
            # (termios(3)), which under `prism launch` holds every rank. One write keeps
            # each rank's line whole on the stderr they share; print() splits the newline.
            code = 130
            sys.stderr.write("prism: interrupted\n")
        except Terminated:
            code = 143
            sys.stderr.write("prism: terminated\n")
        except Exception as exc:  # noqa: BLE001, exit 70 reports any bug
            traceback.print_exc()
            code = _report(as_json, ErrorKind.INTERNAL, f"{type(exc).__name__}: {exc}")
        finally:
            output.flush_out()
    except StdoutClosed:
        output.end_stdout()
        return code or 141
    except OSError as err:
        if code:
            output.end_stdout(err)
            return code
        return _report_os_error(as_json, err, debug=debug)
    return code
