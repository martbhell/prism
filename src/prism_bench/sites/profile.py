# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`SiteProfile`, the `prism.site/v1` document that says how one site mounts its
targets, launches ranks, drops caches, is reached, and bounds jobs, and `load_site`,
which reads and checks it."""

from __future__ import annotations

import math
import os
import re
import shlex
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    StringConstraints,
    ValidationError,
    field_validator,
)
from pydantic_core import PydanticCustomError

from prism_bench.errors import (
    ErrorKind,
    UsageError,
    bracket_loc,
    load_yaml,
    validation_details,
)
from prism_bench.properties import Property
from prism_bench.units import PositiveBps

Scheduler = Literal["local", "slurm"]

# The seconds between the SIGTERM and the SIGKILL of the watchdog in
# remote/scripts/local.sh, also Slurm's default KillWait (slurm.conf(5)).
LOCAL_KILL_GRACE_S = 30
# The sbatch options that PRISM sets for each job, by long name, with the short
# alias, which a `launch.sbatch` entry must not override. An array would start
# several runs that share one attempt dir, and `--het-group`, like a `hetjob` or
# `packjob` line, makes a heterogeneous job whose other components get their own
# nodes (sbatch(1), HETEROGENEOUS JOB SUPPORT), which the node count misses.
_ALLOCATION_OPTIONS = {
    "nodes": "N",
    "ntasks": "n",
    "ntasks-per-node": "",
    "array": "a",
    "het-group": "",
}
# Slurm 20.11 and older start a new component at `hetjob` or `packjob` anywhere
# in an `#SBATCH` line, in any case (strcasestr in get_argument, src/sbatch/opt.c),
# and later releases at such a word that starts the line. `directive_errors` also
# searches the decoded words, so `het\job` fails validation, not sbatch.
_HET_SEPARATOR = re.compile("hetjob|packjob", re.IGNORECASE)
_TIME_OPTIONS = {"time": "t", "time-min": ""}
# The sbatch short options that take no argument (sbatch(1)): --hold, --help,
# --overcommit, --quiet, --oversubscribe, --usage, --version, --verbose, --wait.
# getopt(3) reads a cluster such as `-vN2` letter by letter until an option that
# takes one, and the rest of the cluster is that option's argument.
_SBATCH_FLAGS = frozenset("HhOQsuVvW")

# The keys a `launch.command` or `launch.sbatch` entry may name, as `{key}`.
TEMPLATE_KEYS = frozenset(
    {"job_file", "ranks", "nodes", "ranks_per_node", "prism", "bin"}
)
# `${VAR}` is shell, not a template key, so the lookbehind lets it through.
TEMPLATE_KEY = re.compile(r"(?<!\$)\{([a-z_]+)\}")
# A shell variable name (POSIX.1-2017, 3.235 Name), which `export` accepts.
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_LINE_BREAK = re.compile(r"[\r\n]")


def _one_line(text: str) -> str:
    if _LINE_BREAK.search(text):
        raise PydanticCustomError("one_line", "must be one line")
    return text


# A value rendered into one `#SBATCH` line, where a line break would start a
# directive that the allocation check never saw.
_OneLine = Annotated[str, AfterValidator(_one_line)]


class MountSpec(BaseModel):
    """A mount at `path`, with the facts the site declares about it.
    `server_cache_bytes` is the server cache size from the vendor's spec, which
    PRISM never measures because a tenant cannot read the filer's counters, and
    `qos_cap_bps` is the throughput cap the storage enforces, in bytes per second,
    finite and above 0. `promises` names the POSIX properties that the site declares
    this mount keeps between clients. A run takes them as promised only where the
    mount's filesystem type is of class `other`, whose promise table is empty
    (`coord.PROMISES`), so a declared property that the storage breaks fails the
    run. Unknown fields fail validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    server_cache_bytes: NonNegativeInt | None = None
    qos_cap_bps: PositiveBps | None = None
    promises: Annotated[list[Property], Field(min_length=1)] | None = None


class LaunchSpec(BaseModel):
    """How a job's ranks start. `command` is a template over `TEMPLATE_KEYS`.
    `ranks_per_node` None puts every rank on one node. `cpus_per_rank` gives each
    Slurm task that many CPUs, so the processes one rank forks do not share the
    CPUs of one task; the local scheduler ignores it. `sbatch` entries, also
    templates, and `partition` and `account` are Slurm directives, valid only for
    scheduler `slurm`. Unknown fields fail validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    command: str
    ranks_per_node: PositiveInt | None = None
    cpus_per_rank: PositiveInt | None = None
    sbatch: list[_OneLine] = []
    partition: _OneLine | None = None
    account: _OneLine | None = None


# `cp<XY>-<arch>-<libc>`, the dependency dir the bundle wrapper derives from a
# Python's version, machine, and libc.
Platform = Annotated[
    str, StringConstraints(pattern=r"^cp3\d{1,2}-(x86_64|aarch64)-(glibc|musl)$")
]


class InstallSpec(BaseModel):
    """How a job finds PRISM. `setup` holds shell lines that run in bash in every
    job's `launch.sh`, before the rendered command, so under slurm they run on the
    batch host before `srun`. They are not a one-time install step, so they never
    run `pip install`. `bin` is the command that starts PRISM. `python` is the
    absolute path of the cluster interpreter, or None for `python3`. `platforms`
    lists the tags a remote deploy bundles dependencies for, and an empty list means
    PRISM is preinstalled at `bin`. Unknown fields fail validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    setup: list[str] = []
    bin: str = "prism"
    python: Annotated[str, StringConstraints(pattern=r"^/")] | None = None
    platforms: list[Platform] = []


_WORKDIR = re.compile(r"^/[A-Za-z0-9._/+-]{1,200}$")
# `sshpass` as a word, so `/usr/bin/sshpass` and `ProxyCommand=sshpass` match and
# `sshpassive` does not.
_SSHPASS = re.compile(r"(?<![\w-])sshpass(?![\w-])", re.IGNORECASE)
_SSH_OPTION = re.compile(r"^[A-Za-z]+=\S+$")
# `argv()` sets BatchMode, `master_command()` sets ControlMaster, and a tty would
# let a remote prompt hang the step.
_RESERVED_OPTIONS = frozenset({"batchmode", "requesttty", "controlmaster"})


def _invalid(msg: str) -> PydanticCustomError:
    """Return a validation error whose `msg` is `msg` with no prefix."""
    return PydanticCustomError("access", msg)


def _credential_free(value: object, where: str) -> object:
    """Return `value`, a string or a list, when no string in it holds `sshpass` or
    `password`, because PRISM never handles credentials. Raise a validation error
    that names `where` otherwise."""
    texts = value if isinstance(value, list) else [value]
    for text in texts:
        if isinstance(text, str) and (
            _SSHPASS.search(text) or "password" in text.lower()
        ):
            raise _invalid(f"credentials do not belong in {where}")
    return value


class _Access(BaseModel):
    """The fields every access model shares. `workdir` is the absolute cluster path,
    visible from compute nodes, that PRISM writes under. `setup` holds POSIX sh
    lines run on the login node before every remote step. `timeout_s` bounds one
    remote step. No string field may hold `sshpass` or `password`, because PRISM
    never handles credentials, or a lone surrogate, such as a non-UTF-8 argv byte,
    which no remote step or facts document can encode."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    workdir: str | None = None
    setup: list[str] = []
    timeout_s: PositiveInt = 60

    @field_validator("*")
    @classmethod
    def _no_credentials(cls, value: object) -> object:
        return _credential_free(value, "the access block")

    @field_validator("*")
    @classmethod
    def _utf8(cls, value: object) -> object:
        texts = value if isinstance(value, list) else [value]
        for text in texts:
            if isinstance(text, str):
                try:
                    text.encode()
                except UnicodeEncodeError:
                    raise _invalid("must be UTF-8 text") from None
        return value

    @field_validator("workdir")
    @classmethod
    def _absolute(cls, workdir: str | None) -> str | None:
        if workdir is None or _WORKDIR.match(workdir):
            return workdir
        if workdir.startswith("~/"):
            # `LocalAccess` accepts it before this check, so this is another host.
            raise _invalid(
                "must be an absolute path; ~/ expands only under via: local, where "
                "it names your home on this host"
            )
        if not workdir.startswith("/"):
            raise _invalid("must be an absolute path")
        raise _invalid(f"must match {_WORKDIR.pattern}")

    def workdir_path(self) -> str | None:
        """Return `workdir` with a leading `~/`, which only `LocalAccess` accepts,
        expanded to this user's home on this host. A `prism remote` command calls it
        where it uses the workdir, so loading a site never reads the home. Raises
        `UsageError` kind `validation` at `access.workdir` when the expanded path
        does not match the workdir pattern."""
        workdir = self.workdir
        if workdir is None or not workdir.startswith("~/"):
            return workdir
        expanded = os.path.expanduser(workdir)
        if _WORKDIR.match(expanded):
            return expanded
        msg = f"{workdir} expands to {expanded}, which must match {_WORKDIR.pattern}"
        raise UsageError(
            ErrorKind.VALIDATION,
            "access.workdir names no valid path on this host",
            details=[{"loc": "access.workdir", "msg": msg}],
        )

    @field_validator("setup")
    @classmethod
    def _sh_lines(cls, setup: list[str]) -> list[str]:
        for line in setup:
            if "\n" in line:
                raise _invalid("each setup entry is one line")
            try:
                shlex.split(line, comments=True)
            except ValueError as err:
                raise _invalid(f"cannot split {line!r}: {err}") from None
        return setup


class SshAccess(_Access):
    """Reach the login node over OpenSSH as `user` at `host`, a host name or an ssh
    config alias. `port`, `user`, `jump`, and `config` override the ssh config only
    when set, and each `options` entry is one `Key=Value` passed as `-o`."""

    via: Literal["ssh"]
    host: str
    user: str | None = None
    port: Annotated[int, Field(ge=1, le=65535)] | None = None
    jump: str | None = None
    config: str | None = None
    options: list[str] = []

    @field_validator("options")
    @classmethod
    def _key_values(cls, options: list[str]) -> list[str]:
        for option in options:
            if not _SSH_OPTION.match(option):
                raise _invalid(f"{option!r} is not Key=Value")
            if option.split("=", 1)[0].lower() in _RESERVED_OPTIONS:
                raise _invalid("prism sets BatchMode and never requests a tty")
        return options

    def _overrides(self) -> list[str]:
        """Return the `-F`, `-p`, `-l`, `-J`, and `-o` arguments of the set fields."""
        args = []
        # OpenSSH does not expand `~` in `-F`.
        for flag, value in [
            ("-F", None if self.config is None else os.path.expanduser(self.config)),
            ("-p", self.port),
            ("-l", self.user),
            ("-J", self.jump),
        ]:
            # `-p 22` would override a `Port` line of a config alias, so an unset
            # field adds nothing.
            if value is not None:
                args += [flag, str(value)]
        for option in self.options:
            args += ["-o", option]
        return args

    def argv(self) -> list[str]:
        """Return the ssh argv a remote step runs `sh -s` under. ssh keeps the first
        value it reads for each option, so the leading `-T` and `BatchMode=yes` win
        over the user's ssh config, and a prompt fails at once instead of
        waiting."""
        fixed = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
        return [*fixed, *self._overrides(), self.host]

    def master_command(self) -> str:
        """Return the shell command the user runs once in their own terminal to open
        an 8 hour ControlMaster, through which a host with 2FA takes later steps."""
        master = ["-o", "ControlMaster=auto", "-o", "ControlPersist=8h", "-fN"]
        return shlex.join(["ssh", *self._overrides(), *master, self.host])

    def host_key_command(self) -> str:
        """Return the shell command the user runs once in their own terminal to check
        and accept the host key, which `BatchMode=yes` refuses to do."""
        return shlex.join(["ssh", *self._overrides(), self.host, "true"])


class LocalAccess(_Access):
    """Run remote steps on this host, which already reaches the scheduler, such as a
    login node or a submit host. `workdir` may start with `~/`, which names this
    user's home on this host, and which `workdir_path` expands."""

    via: Literal["local"]

    @field_validator("workdir")
    @classmethod
    def _absolute(cls, workdir: str | None) -> str | None:
        # It replaces the check of `_Access`, so a `~/` workdir loads as written.
        if workdir is not None and workdir.startswith("~/"):
            if _WORKDIR.match(workdir[1:]):
                return workdir
            raise _invalid(f"the part after ~ must match {_WORKDIR.pattern}")
        return super()._absolute(workdir)

    def argv(self) -> list[str]:
        """Return the empty prefix: a step runs `sh -s` directly."""
        return []


class CommandAccess(_Access):
    """Reach the login node through `exec`, an argv such as `kubectl exec -i` or
    `tsh ssh` that runs its trailing arguments there with stdin attached."""

    via: Literal["command"]
    exec: list[str] = Field(min_length=1)

    @field_validator("exec")
    @classmethod
    def _no_tty(cls, exec_: list[str]) -> list[str]:
        if any(token in ("-t", "-tt", "-it") for token in exec_):
            raise _invalid("-t gives the remote side a tty; remove it")
        return exec_

    def argv(self) -> list[str]:
        """Return `exec` as written."""
        return list(self.exec)


class Limits(BaseModel):
    """What the site lets one job or campaign use. `plan expand --site` refuses a
    job of more than `max_nodes` nodes, `max_job_minutes` is each job's time
    limit, `kill_grace_s` is how long the scheduler lets a run go on past it
    before SIGKILL, and `max_node_hours`, a finite number, is the largest
    `--max-node-hours` that submit accepts, which caps the node-hour bound of a
    campaign. Unknown fields fail validation."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    max_nodes: PositiveInt
    max_job_minutes: PositiveInt
    max_node_hours: PositiveFloat
    kill_grace_s: NonNegativeInt = LOCAL_KILL_GRACE_S


MAX_COLLECTOR_S = 60
"""The most seconds a site's `cpu_policy.timeout_s` may give one collector run,
since a status poll waits for the runs it started."""


LEAD_MARGIN_S = 10
"""The seconds a derived CPU policy lead adds for the status poll that sees a
job's `nodes` marker, its ssh step and `squeue`, before it starts the collector."""

MAX_LEAD_S = 600
"""The most seconds a site's `cpu_policy.lead_s` may hold each job."""


class CpuPolicy(BaseModel):
    """How `prism remote status` reads the CPU policy above the cgroup namespace
    root of a job's nodes, which a rank cannot see. `collector` is an argv that
    runs on the host that runs `prism remote`, with `{node}` in its entries
    replaced by one node name of the job, and prints one `prism.cpu_policy/v1`
    document on stdout. It inherits that host's environment, and no entry may hold
    `sshpass` or `password`. `timeout_s`, at most `MAX_COLLECTOR_S`, bounds one
    run, and a status poll starts no run once it has passed. `fast_poll_s`,
    from 1 to 30 s, is the wait before the next status poll while a job waits
    in the queue or a running job's node has no first reading. `lead_s`, from 0
    to `MAX_LEAD_S`, is how long each job waits before its command, null for
    the lead that `policy_lead_s` derives. Unknown fields fail validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    collector: list[str] = Field(min_length=1)
    timeout_s: float = Field(30, gt=0, le=MAX_COLLECTOR_S)
    fast_poll_s: float = Field(default=2, ge=1, le=30)
    lead_s: float | None = Field(default=None, ge=0, le=MAX_LEAD_S)

    @field_validator("collector")
    @classmethod
    def _no_credentials(cls, collector: list[str]) -> list[str]:
        _credential_free(collector, "the collector argv")
        return collector


def policy_lead_s(policy: CpuPolicy | None) -> int:
    """Return the whole seconds each job of a site with `policy` waits after it
    writes its `nodes` marker and before its command, so the first reading ends
    before the job's first measured phase starts: `lead_s` when set, else
    `fast_poll_s` until a status poll comes, `LEAD_MARGIN_S` for that poll to
    start the collector, and `timeout_s` for the collector run, rounded up. A
    site without `cpu_policy` takes no reading, so its lead is 0."""
    if policy is None:
        return 0
    if policy.lead_s is not None:
        return math.ceil(policy.lead_s)
    # The sum in whole ns keeps seconds given in decimals exact: the float sum
    # 1.12 + 10 + 0.88 lies above 12, which would round up to 13.
    ns = round(policy.fast_poll_s * 10**9) + round(policy.timeout_s * 10**9)
    return LEAD_MARGIN_S - (-ns // 10**9)


class SiteProfile(BaseModel):
    """One site: its `scheduler`, the path of each plan target name in `mounts`,
    how ranks start in `launch`, the `env` every job exports, whose values are
    literal, the `cache_drop` argv that drops the page cache on a node, and how a
    job finds PRISM in `install`. `access`, one model per `via` tag, says how PRISM
    reaches the login node, `limits` bounds each job, and `cpu_policy` reads the
    CPU policy above the jobs' cgroup namespace root. A mount's path replaces the
    plan's path for its target name in every job. Unknown fields fail
    validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_: Literal["prism.site/v1"] = Field(alias="schema")
    name: str
    scheduler: Scheduler
    mounts: dict[str, str | MountSpec]
    launch: LaunchSpec
    env: dict[str, str] = {}
    cache_drop: Annotated[list[str], Field(min_length=1)] | None = None
    install: InstallSpec = InstallSpec()
    access: (
        Annotated[SshAccess | LocalAccess | CommandAccess, Field(discriminator="via")]
        | None
    ) = None
    limits: Limits | None = None
    cpu_policy: CpuPolicy | None = None

    def mount(self, name: str) -> MountSpec | None:
        """Return the mount of the plan target `name`, a bare path as a `MountSpec`
        that declares nothing, or None when `mounts` has no such name."""
        mount = self.mounts.get(name)
        return MountSpec(path=mount) if isinstance(mount, str) else mount


def load_site(path: str | Path) -> SiteProfile:
    """Return the site profile the YAML file at `path` holds.

    Raises `UsageError` with kind `usage` (exit 2) when the file cannot be read, and
    with kind `validation` when it is not UTF-8 YAML or, as `parse_site` raises, not
    a valid profile.
    """
    return parse_site(load_yaml(path, Path.read_bytes))


def parse_site(doc: object) -> SiteProfile:
    """Return the site profile that `doc`, a parsed YAML or JSON document, holds.

    Raises `UsageError` with kind `validation` (exit 2) when it is not a valid
    profile, with the message `site profile has N errors`, or `site profile has 1
    error`, and one `{"loc", "msg"}` entry per error in `details`. Besides the
    schema, a `launch.command` or `launch.sbatch` entry that names a key outside
    `TEMPLATE_KEYS` is an error, and so are `launch.sbatch`, `launch.partition`, or
    `launch.account` under a scheduler other than `slurm`, or that holds a line
    break. So is a `launch.sbatch` entry, `launch.partition`, or `launch.account`
    that sets `--nodes`, `--ntasks`, `--ntasks-per-node`, `--array`, or
    `--het-group`, or, beside `limits`, `--time` or `--time-min`, in the long,
    unambiguous-prefix, or short form, once sbatch's quotes and backslashes are
    read, or holds `hetjob` or `packjob` in any case or an unmatched quote, an
    `env` key that is not a shell variable name, a `limits.kill_grace_s` other
    than 30 under scheduler `local`, and a `cpu_policy.collector` that names no
    `{node}` or a template key other than `node`.
    """
    try:
        profile = SiteProfile.model_validate(doc)
    except ValidationError as err:
        raise site_error(validation_details(err, loc=bracket_loc)) from None
    if errors := _check(profile):
        raise site_error(errors)
    return profile


def _check(profile: SiteProfile) -> list[dict[str, str]]:
    """Return the errors in `profile` that its schema cannot see."""
    launch = profile.launch
    errors = []
    templates = [("launch.command", launch.command)]
    templates += [(f"launch.sbatch[{i}]", e) for i, e in enumerate(launch.sbatch)]
    for loc, text in templates:
        for key in dict.fromkeys(TEMPLATE_KEY.findall(text)):
            if key not in TEMPLATE_KEYS:
                errors.append({"loc": loc, "msg": f"unknown template key {key!r}"})
    if profile.scheduler != "slurm":
        for field in ("sbatch", "partition", "account"):
            if getattr(launch, field):
                msg = f"{field} is only valid for scheduler slurm"
                errors.append({"loc": f"launch.{field}", "msg": msg})
    directives = [(f"launch.sbatch[{i}]", e) for i, e in enumerate(launch.sbatch)]
    for field in ("partition", "account"):
        if (value := getattr(launch, field)) is not None:
            directives.append((f"launch.{field}", value))
    for loc, text in directives:
        for msg in directive_errors(text, timed=profile.limits is not None):
            errors.append({"loc": loc, "msg": msg})
    if profile.cpu_policy is not None:
        collector = profile.cpu_policy.collector
        keys = [k for entry in collector for k in TEMPLATE_KEY.findall(entry)]
        for key in dict.fromkeys(keys):
            if key != "node":
                msg = f"unknown template key {key!r}"
                errors.append({"loc": "cpu_policy.collector", "msg": msg})
        if "node" not in keys:
            msg = "no entry names {node}"
            errors.append({"loc": "cpu_policy.collector", "msg": msg})
    for key in profile.env:
        if not _ENV_NAME.match(key):
            msg = f"must match {_ENV_NAME.pattern}, a shell variable name"
            errors.append({"loc": f"env.{key}", "msg": msg})
    limits = profile.limits
    local = profile.scheduler == "local"
    if local and limits and limits.kill_grace_s != LOCAL_KILL_GRACE_S:
        msg = f"the local watchdog sends SIGKILL {LOCAL_KILL_GRACE_S} s after SIGTERM"
        errors.append({"loc": "limits.kill_grace_s", "msg": msg})
    return errors


def directive_errors(text: str, *, timed: bool) -> list[str]:
    """Return why `text`, the options of one `#SBATCH` line, would change the runs
    or nodes PRISM counts for each job: `must be one line` for a line break, which
    starts a directive that no check read, `has an unmatched quote`, which sbatch
    refuses, else one message per option that `_sbatch_options` finds in the words
    `sbatch_words` reads, reserving `--time` and `--time-min` when `timed`, as for
    a site with `limits`, and one for the first `hetjob` or `packjob`, in any case,
    in `text` or in those words. An empty list means the line is safe."""
    if _LINE_BREAK.search(text):
        return ["must be one line"]
    words = sbatch_words(text)
    if words is None:
        return ["has an unmatched quote"]
    reserved = _ALLOCATION_OPTIONS
    if timed:
        reserved = {**reserved, **_TIME_OPTIONS}
    found = _sbatch_options(words, reserved)
    if het := next(filter(None, map(_HET_SEPARATOR.search, [text, *words])), None):
        found.append(het.group())
    return [
        f"{option} would change the runs PRISM counts for each job" for option in found
    ]


def sbatch_words(entry: str) -> list[str] | None:
    """Return the words sbatch reads from `entry`, text in one `#SBATCH` line, as
    get_argument in src/sbatch/opt.c splits it: a backslash keeps the next
    character, in quotes too, `"` and `'` quote up to the same mark and are
    dropped, and a `#` outside quotes ends the line. Return None for an unmatched
    quote."""
    words: list[str] = []
    word, quote, escaped = "", "", False
    for char in entry:
        if char.isspace() and not quote:
            # Slurm before 24.05 ends the word at an escaped blank too, which
            # only splits a word into more words to check.
            if word:
                words.append(word)
            word, escaped = "", False
        elif escaped:
            word, escaped = word + char, False
        elif char == "\\":
            escaped = True
        elif char == quote:
            quote = ""
        elif quote:
            word += char
        elif char in "\"'":
            quote = char
        elif char == "#":
            break
        else:
            word += char
    if quote:
        return None
    return [*words, word] if word else words


def _sbatch_options(words: list[str], reserved: dict[str, str]) -> list[str]:
    """Return `--<long name>` for each option in `reserved` that `words`, one
    `#SBATCH` line as `sbatch_words` reads it, set. sbatch parses options with
    getopt_long(3) (src/sbatch/opt.c in Slurm), which takes any unambiguous prefix
    of a long option, so a prefix of a reserved name counts. sbatch refuses an
    ambiguous prefix anyway. A short-option cluster counts up to its first letter
    outside `_SBATCH_FLAGS`, so `-va 0-99` sets the array and `-Ja` only the job
    name."""
    by_short = {short: n for n, short in reserved.items() if short}
    found = []
    for word in words:
        if word.startswith("--"):
            given = word[2:].partition("=")[0]
            found += [f"--{n}" for n in reserved if given and n.startswith(given)][:1]
        elif word.startswith("-"):
            for letter in word[1:]:
                if letter in by_short:
                    found.append(f"--{by_short[letter]}")
                if letter not in _SBATCH_FLAGS:
                    break
    return found


def site_error(errors: list[dict[str, str]]) -> UsageError:
    """Return the `validation` error (exit 2) `site profile has N errors`, or `1
    error`, with `errors`, each a `{"loc", "msg"}` entry, as its `details`."""
    n = len(errors)
    message = f"site profile has {n} error{'s' if n > 1 else ''}"
    return UsageError(ErrorKind.VALIDATION, message, details=errors)
