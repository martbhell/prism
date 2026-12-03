# Site profiles

A plan says what to run. A site profile says how one site runs it: which scheduler starts the jobs, where each plan target lives, how ranks start, and how a job finds PRISM. `prism plan expand plan.yaml --site site.yaml --out DIR` turns the two into one `launch.sh` per job and a manifest with the command that submits each. `sites/local.yaml` and `sites/slurm.yaml` are the shipped profiles, and `prism schema site` prints the JSON Schema, which `schemas/site.v1.json` stores.

## Fields

Every object rejects a field it does not define, so a typo fails validation instead of being ignored. A mapping that names one key twice fails with kind `validation`, naming the key and the line of its second entry, since YAML allows each key once and a YAML reader would keep the last of the two. So does an answers file of `prism site init --answers` that names one twice.

| Field | Meaning |
| --- | --- |
| `schema` | Always `prism.site/v1` |
| `name` | The site's name, which `manifest.json` and the `plan expand` output carry as `site` |
| `scheduler` | `local` or `slurm`. It picks the header of each `launch.sh` and the submit command, as the scheduler table below shows |
| `mounts` | Maps each plan target name to its path at this site. The path replaces the plan's path in every `job.json`, and a target that is null in the plan needs one. A value is a path, or an object with `path`, `server_cache_bytes`, `qos_cap_bps`, and `promises`. `server_cache_bytes` is the server cache size from the vendor's spec, 0 or more, which PRISM cannot measure because a tenant cannot read the filer's counters; `plan expand` warns of a cold read whose count of bytes is under twice it ([What `plan expand --site` writes](#what-plan-expand---site-writes)). `qos_cap_bps` is the throughput cap the storage enforces, in bytes per second, which a neighbor job on that one target takes when the plan sets none. A neighbor's rate is divided by it, so a `qos_cap_bps` that is not a finite number above 0 fails validation. `promises` lists the POSIX properties that the site declares the mount keeps between clients, which a run takes as promised where the mount's type is of class `other` ([What each mount class promises](posix-semantics.md#what-each-mount-class-promises)). An empty list or an unknown property fails validation. All three default to null |
| `launch.command` | The last line of each `launch.sh`, a template over the template keys below |
| `launch.ranks_per_node` | Ranks per node, or null to put every rank of a job on one node. The node math below uses it |
| `launch.cpus_per_rank` | CPUs per Slurm task, as `#SBATCH --cpus-per-task`, so the processes one rank forks do not share the CPUs of one task. The `local` scheduler ignores it |
| `launch.sbatch` | Extra `#SBATCH` options, one per entry, such as `--time=01:00:00`. Each entry is a template, so `--qos={nodes}x` works. Only for `slurm`. Each entry is one line. An entry that sets `--nodes`, `--ntasks`, `--ntasks-per-node`, `--array`, or `--het-group`, or holds `hetjob` or `packjob` in any case, which would change the runs or nodes PRISM counts, fails validation, and so does `--time` or `--time-min` beside `limits`. The check reads each entry as sbatch does, so quotes and backslashes do not hide an option: `"--array=0-99"` fails too, a `#` outside quotes starts a comment, and an unmatched quote fails ([Limits](remote.md#limits)). `plan expand` checks each entry again after it fills the keys. When the text of `install.bin` or the `--out` dir adds a line break or one of those options to an entry, `plan expand` fails validation at `launch.sbatch[<i>]` and writes nothing |
| `launch.partition`, `launch.account` | `#SBATCH --partition` and `--account`. Only for `slurm`. Each is one line, and fails validation as a `launch.sbatch` entry does when it sets one of those options or holds one of those words |
| `env` | Variables each `launch.sh` exports, sorted by key. Each key is a shell variable name, `^[A-Za-z_][A-Za-z0-9_]*$`, or validation fails at `env.<key>`. Values are literal: `PATH: /x:$PATH` exports the text `$PATH`, not the old value. Put a line that extends a variable in `install.setup` instead. After them `launch.sh` exports `PRISM_STAGE_DIR`, `/tmp` by default ([The wrapper](remote.md#the-wrapper)). |
| `cache_drop` | The argv that drops the page cache on one node, or null. Each `job.json` copies it, and one rank of each node runs it before each phase that a rank on that node runs `cold`; a nonzero exit, or a hook still running after 600 s, which PRISM then kills, fails the run with exit 3 and kind `cache_not_cold`. `sites/slurm.yaml` uses `sh -c "sync && echo 3 \| sudo -n tee /proc/sys/vm/drop_caches > /dev/null"` |
| `install.setup` | Shell lines that run in bash in every job's `launch.sh`, before the command, so under `slurm` they run on the batch host before `srun`. They are not a one-time install step, so they never run `pip install`. Lead with `export` lines, such as `export LD_LIBRARY_PATH=<dir>:$LD_LIBRARY_PATH` for a module's library path, because whether `module load` works in a batch job's bash depends on the site |
| `install.bin` | The command that starts PRISM, default `prism`, such as `/opt/prism/bin/prism` |
| `install.python` | The absolute path of the interpreter that the bundle's wrapper runs PRISM on, or null for `python3` ([The wrapper](remote.md#the-wrapper)) |
| `install.platforms` | The tags `cp<XY>-<arch>-<glibc\|musl>` of every Python that will run PRISM, which `prism remote deploy` bundles dependencies for. An empty list, the default, means PRISM is preinstalled at `install.bin` ([Deploy](remote.md#deploy)) |
| `cpu_policy` | Optional, for a site whose jobs run inside a cgroup namespace, such as Slurm with slurmd in a container. Bare-metal Slurm needs none. `collector`, an argv with `{node}` that prints the CPU policy above a job's cgroup namespace root for one node, `timeout_s`, 30 by default and at most 60, the longest one run takes, and `fast_poll_s`, 2 by default, from 1 to 30, the wait between status polls while a job waits in the queue or a running job's node has no first reading. Because any queued job keeps them, these fast polls last until the campaign's last queued job runs, nearly the whole campaign when its jobs wait behind each other, at most 1800 polls an hour at 2 s. `lead_s`, from 0 to 600, is how long each job sleeps before its command, so that its first reading ends before its first measured phase starts. Null, the default, gives `fast_poll_s` plus 10 s plus `timeout_s`, rounded up to whole seconds, 42 s with the defaults. `prism remote status` runs it around each job, and `prism report` takes a hidden CPU allocation from its readings ([CPU policy](remote.md#cpu-policy)) |
| `access` | How `prism remote` reaches the login node, one of three shapes that `via` picks, as [Access](remote.md#access) defines |
| `access.workdir` | The absolute path that `prism remote` writes under, which compute nodes see at the same path. Under `via: local` it may start with `~/`, as in `sites/local.yaml`, which a `prism remote` command expands to your home on this host where it uses the workdir. The expanded path must match `^/[A-Za-z0-9._/+-]{1,200}$`, as every workdir must, or that command exits 2 at `access.workdir`. Under `via: ssh` or `via: command`, `~/` fails validation, because `~` there names a home on the login node. `remote deploy` and `remote submit` exit 4 for a workdir that another user owns, that group or others can write, or that the login node cannot reach, list, or enter, as step 1 of [Deploy](remote.md#deploy) says |
| `limits` | Optional. `max_nodes`, the most nodes of one job, `max_job_minutes`, each job's time limit, `max_node_hours`, a finite number, the largest `--max-node-hours` that submit accepts, which caps the node-hour bound of a campaign, and `kill_grace_s`, 30 by default, how long the scheduler lets a run go on past `max_job_minutes` before SIGKILL ([Limits](remote.md#limits)) |

## Template keys

`launch.command` and each `launch.sbatch` entry may name these keys as `{key}`. Any other key fails validation with exit 2, kind `validation`, and a `details` entry such as `{"loc": "launch.command", "msg": "unknown template key 'rank'"}`. Shell `${VAR}` is not a key, so it reaches the shell unchanged.

| Key | Value |
| --- | --- |
| `{job_file}` | The absolute path of the job's `job.json`, quoted for the shell |
| `{ranks}` | The job's rank count |
| `{nodes}` | The job's node count, from the node math |
| `{ranks_per_node}` | The job's ranks per node, from the node math, so a null `launch.ranks_per_node` gives the rank count |
| `{bin}` | `install.bin` |
| `{prism}` | `<install.bin> run <scenario> --job <job_file> --out <DIR>/records` |

## Node math

A job of `ranks` ranks on a profile with `launch.ranks_per_node` set to `p` gets:

| Case | Nodes | Ranks per node |
| --- | --- | --- |
| `p` is null | 1 | `ranks` |
| `ranks <= p` | 1 | `ranks` |
| `ranks` is a multiple of `p` | `ranks / p` | `p` |
| Anything else | error | error |

A job that does not fill whole nodes, such as 12 ranks on nodes of 8, makes `plan expand --site` exit 2 with kind `validation`, write nothing, and report `{"loc": "jobs[0].ranks", "msg": "12 ranks do not fill nodes of 8"}`, located at the plan job.

## Schedulers

| `scheduler` | Header after `#!/usr/bin/env bash` | Submit command |
| --- | --- | --- |
| `local` | `#PRISM_LOCAL --time=<limits.max_job_minutes>` when `limits` is set, else none | `bash <launch.sh>` |
| `slurm` | `#SBATCH --nodes=<nodes>`, `#SBATCH --ntasks-per-node=<ranks per node>`, `#SBATCH --time=<limits.max_job_minutes>` when `limits` is set, then `--cpus-per-task`, `--partition`, and `--account` when set, then each `launch.sbatch` entry | `sbatch --wait <launch.sh>` |

After the header, each `launch.sh` holds `set -euo pipefail`, the attempt-marker preamble that writes `attempts/<n>/started` and, through an `EXIT` trap, `attempts/<n>/exit_code` ([slurm.md](slurm.md#prism-writes-one-batch-script-per-job)), the `env` exports, the `PRISM_STAGE_DIR` export, the `install.setup` lines, and the rendered `launch.command`. Under a site with `cpu_policy` it also writes the attempt's `nodes` marker after the scheduler's preamble, and before the command runs `sleep <lead>` and exports the lead in ns as `PRISM_CPU_POLICY_LEAD_NS`, which each record holds as `cpu_policy_lead_ns`. A lead of 0 adds neither line. `sites/local.yaml` starts the ranks on this host with `prism launch`, from any directory. `sites/slurm.yaml` starts them with `srun`, 8 per node.

## What `plan expand --site` writes

For each job, in the order `plan expand` lists them, `DIR/jobs/<job_id>/job.json` and `DIR/jobs/<job_id>/launch.sh` with mode 0755, then `DIR/manifest.json`. The manifest holds `plan`, `site`, `scheduler`, and `jobs`, and each job row holds `job_id`, `job`, `ranks`, `nodes`, `job_file`, `launch`, and `submit`. Every path is absolute from the resolved `--out`, JSON has sorted keys and a 2-space indent, and nothing records a time, so the same plan and profile always give the same bytes. Job ids do not depend on the site.

With `--json`, the command prints one document with `plan`, `site`, `manifest`, `warnings`, and `jobs`, each job with `job_id`, `job`, `path`, `launch`, and `submit`:

```console
$ prism plan expand examples/plans/local-smoke.yaml --site sites/slurm.yaml --out /tmp/prism-out --json | jq -c '.jobs[0]'
{"job_id":"89ca4e80342c","job":"create","path":"/tmp/prism-out/jobs/89ca4e80342c/job.json","launch":"/tmp/prism-out/jobs/89ca4e80342c/launch.sh","submit":"sbatch --wait /tmp/prism-out/jobs/89ca4e80342c/launch.sh"}
```

`warnings` lists each plan warning of [Warnings](qualification.md#warnings) as `<loc>: <msg>`, and each read that may come from the server's cache instead of the storage: a `cold` phase of `data.read`, or a reading section of a `fio.job` job file, whose count of bytes is under twice the `server_cache_bytes` of its target's mount. The count of a `data.read` phase is the job's ranks times `files_per_rank` times the phase's `file_size`, and that of a fio section the job's ranks times its `numjobs` times its `size` (`_data_read_sets` and `_fio_read_sets` in `src/prism_bench/sites/render.py`). The count of a `data.read` phase does not shrink when the phase reads fewer distinct bytes, as under `read_fraction` below 1, which reads part of each file, or `hot`, where every rank reads file 0, so such a phase can fit in the server cache with no warning. A job with a target list gets no server cache warning (`_cache_warnings` in `src/prism_bench/sites/render.py`). Text mode prints the same lines on stderr. The factor of two is a guess. Grow the working set, with more `files_per_rank` or a larger `size`, until the warning goes:

```text
job read phase read-1073741824 counts 17179869184 bytes, under twice the server cache of mount scratch; cold reads may come from server cache
```

Every file of a `data.read` job is cut from one pool of `pool_bytes`, 64 MiB by default, so the job holds at most that many distinct bytes ([data.write](../src/prism_bench/scenarios/docs/data.write.md#what-it-does)). The count does not shrink for the pool. So a `cold` phase whose count is at least twice the server cache, but whose pool is under twice it, gets a warning that names the pool. A server that deduplicates or caches by content can serve such reads from far fewer bytes than the count. More or larger files do not remove that warning (`test_server_cache_warning` in `tests/unit/test_render.py`):

```text
job read phase read-1073741824 counts 17179869184 bytes, but its files repeat one 67108864-byte pool, under twice the server cache of mount scratch; a server that deduplicates or caches by content can serve cold reads from far fewer bytes
```

`warnings` then gives, for each `fio.job` job at each rank count, the bytes of the files its job file lays out or creates, per node and over all its nodes, so a population larger than the target can hold shows before launch. A file that several sections name counts once. The packaged `fast` job at 32 nodes of 8 ranks gives:

```text
job fio at 256 ranks lays out 2 TiB of files per node, 64 TiB in total
```

A job file whose sizes or file names `prism` cannot read, such as `size=50%`, gives `lays out files of unknown size`. The line does not compare the population with the target's free space, which the site profile does not hold.

Then submit every job in that order:

```bash
jq -r '.jobs[].submit' /tmp/prism-out/manifest.json | sh
```

Each command returns when its job ends: `bash` runs the job on this host, and `sbatch --wait` queues it and waits for it. So the jobs run one after another, and no two jobs of the plan load the storage at once. `--exclusive` keeps other jobs off a job's nodes, not off its storage. Under `slurm` the stream holds the shell until the last job ends, so start it in `tmux` or under `nohup`.

## Generate a profile

`prism site init --out site.yaml` writes a commented profile from what it finds on the login node. Run it on the login node, or run it on your machine with `--via ssh --host H`, plus `--user U`, `--port P`, and `--jump J` when your ssh config does not set them. It runs the read-only probe of `prism remote probe` ([remote.md](remote.md#probe)), which calls `sinfo`, `scontrol show`, `sacctmgr show`, `findmnt`, and each Python on `PATH`, and never writes on the cluster. `tests/unit/test_site_init.py::test_slurm_host_with_defaults` pins the commands it runs.

It then asks only what the probe cannot decide. Each question prints why it is asked, the choices the probe found, numbered, and the default in brackets, written as you would type it. Reply with a number or a value, several of them split by commas for `targets`, or press Enter for the default. A reply that the question cannot take prints why. Such replies include a relative `workdir` or `python`, 0 for `ranks_per_node`, a `partition`, `account`, or `qos` that sets an option such as `--time`, a `qos` with `{` or `}`, which `launch.sbatch` would read as a template, a malformed `platforms` tag, and a target name already given. It then asks the same question again and keeps every earlier answer.

The questions depend on the scheduler. The probe finds Slurm when `sinfo` answers, and the local scheduler when `sinfo` fails. Under the local scheduler it asks only `workdir`, `targets`, `limits`, and `target_names`. With `--answers` or `--yes` it asks nothing.

| Question | Asked | Default |
| --- | --- | --- |
| `workdir` | Under both schedulers | `$SCRATCH/prism` when `SCRATCH` is on a writable shared mount, else `<user>/prism` under the largest writable shared mount |
| `partition` | Under Slurm, when `sinfo` lists more than one available partition | The partition `sinfo` stars |
| `account` | Under Slurm, when `sacctmgr` lists more than one account for you in the chosen partition | Your `DefaultAccount` |
| `qos` | Under Slurm, when the chosen account's association lists more than one QOS | The association's default QOS |
| `ranks_per_node` | Under Slurm | The GPU count per node in the partition's gres when its nodes agree on one, else 8 |
| `targets` | Under both schedulers | Every writable shared mount, largest first. `findmnt` gives each mount's type and source. A login node without `findmnt` gives no default, so you give the targets, and the probe warns that its mounts are unknown |
| `target_confirm_shared` | Under Slurm, when a chosen target is not on a shared filesystem | None |
| `python` | Under Slurm, when the probe found no Python 3.10 or newer | None |
| `platforms` | Under Slurm, when the probe found no Python 3.10 or newer, so the `python` answer has no known tag | None |
| `limits` | Under both schedulers | `max_nodes max_job_minutes max_node_hours` on one line: `4 60 16` under Slurm, with the minutes capped at the partition's time limit, and `1 60 16` under the local scheduler |
| `target_names` | Under both schedulers, once per target | `scratch`, then `scratch2`, `scratch3`, and so on |

When `sinfo` answers, the profile is the slurm profile that `prism remote site` drafts ([remote.md](remote.md#site-interview)). The questions of that interview that the table leaves out take their defaults: no extra `launch.sbatch` entry, the Python the probe prefers as `install.python` with its platform tag, `PRISM_PORT` 29555, and no `cache_drop`. When `sinfo` fails, the profile has `scheduler: local`, the launch command of `sites/local.yaml`, and one node per job. In both, `access` is the route the probe took, with the `workdir` answer.

`--answers A` reads a `prism.answers/v1` YAML or JSON file that holds the question ids of `prism remote site`, plus `target_names`, a list with one name per target. It asks nothing, and each question the file leaves out takes its default. `--yes` takes every default. A question without a default then exits 2 with kind `validation` at `answers.<id>`.

```yaml
schema: prism.answers/v1
answers:
  workdir: /shared/me/prism
  targets: [/shared, /fast]
  target_names: [shared, fast]
  account: proj1
  limits: {max_nodes: 2, max_job_minutes: 30, max_node_hours: 4}
```

It writes the file, reads it back as a `prism.site/v1` profile, and prints the result, the interview's warnings, and the next commands. `prism remote deploy` is printed only when `install.platforms` is set:

```text
site.yaml: valid prism.site/v1, scheduler slurm, mounts shared, fast
next:
  prism plan expand PLAN --site site.yaml --out DIR
  prism remote deploy --site site.yaml
  prism remote submit --site site.yaml --plan PLAN --campaign DIR --max-node-hours 4
```

An existing `--out` exits 2 with kind `usage` before the probe runs, unless `--force` is given. So do `--via ssh` without `--host`, and an ssh flag without `--via ssh`.

## Write a profile

1. Generate a profile with `prism site init`, or copy `sites/slurm.yaml`, or `sites/local.yaml` for one host, and set `name`.
2. Map every target name your plans use to its path under `mounts`.
3. Set `launch.ranks_per_node` to the ranks one node runs, and `launch.partition`, `launch.account`, and `launch.sbatch` to what your site's `sbatch` needs.
4. If `prism` is not on the batch job's `PATH`, set `install.bin` to its absolute path, and put the `export` lines it needs in `install.setup`.
5. Expand a plan with the profile, read one `launch.sh`, and check every script with `bash -n` or `shellcheck`.
6. Submit one job and read its record before submitting the rest.
