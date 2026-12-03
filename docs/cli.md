# PRISM CLI

Generated from the argparse help at 100 columns by `python tools/gen_docs.py`. Do not edit by hand.

## `prism`

```text
usage: prism [-h] [--version] [--log-level {debug,info,warning}]
             {list,describe,schema,env,run,launch,selfcheck,plan,site,report,remote} ...

positional arguments:
  {list,describe,schema,env,run,launch,selfcheck,plan,site,report,remote}
    list                list registered scenarios
    describe            describe one scenario
    schema              print a JSON Schema
    env                 print this rank's context, host, build, requirements, tools, and
                        filesystem client modules as JSON
    run                 run one scenario on every rank; rank 0 writes the record
    launch              run N ranks of a command on this host and supervise them as one group
    selfcheck           cross-check data.write and data.read against fio and dd on one target
    plan                check a qualification plan and turn it into jobs
    site                write a site profile
    report              print the targets, phase rates, and POSIX checks of records, and a plan's
                        verdict on them
    remote              reach a cluster's login node through a site's access block

options:
  -h, --help            show this help message and exit
  --version             show program's version number and exit
  --log-level {debug,info,warning}
                        stderr log level (default: warning)
```

## `prism list`

```text
usage: prism list [-h] [--json]

options:
  -h, --help  show this help message and exit
  --json      print JSON
```

## `prism describe`

```text
usage: prism describe [-h] [--json | --doc] scenario

positional arguments:
  scenario    scenario name, as `list` prints it

options:
  -h, --help  show this help message and exit
  --json      print JSON
  --doc       print the benchmark page, in Markdown
```

## `prism schema`

```text
usage: prism schema [-h]
                    {record,plan,summary,site,facts,answers,campaign,report,cpu_policy,xcheck,disclosure,noise}

positional arguments:
  {record,plan,summary,site,facts,answers,campaign,report,cpu_policy,xcheck,disclosure,noise}
                        document to describe

options:
  -h, --help            show this help message and exit
```

## `prism env`

```text
usage: prism env [-h] [--calibrate] [--target PATH] [--json]

options:
  -h, --help     show this help message and exit
  --calibrate    join every rank and have rank 0 print the clock calibration
  --target PATH  also describe the filesystem holding the directory PATH and probe it for O_DIRECT
                 and 14 other capabilities, which creates and deletes files in it
  --json         also print errors as JSON

Variables: PRISM_RANK and PRISM_WORLD_SIZE (default: unset) set this rank and the world size under
any launcher. PRISM_RDZV (default: unset) is where rank 0 listens, as host:port or [addr]:port.
PRISM_PORT (default: 29555) is rank 0's port when its host comes from MASTER_ADDR under torchrun
or from the SLURM node list. PRISM_RDZV_TIMEOUT_S (default: 300) is how many seconds every rank
has to join rank 0 and a rank's worker processes have to set up, and, capped at 20, it bounds the
wait at the end of a run. It also bounds the torch group starts of the checkpoint.dcp_* scenarios
and the probe of collectives before their setup saves. Otherwise ranks wait for each other as long
as every connection is alive. PRISM_JOB_TOKEN (default: from the launcher's job id) names this run
of the job, and rank 0 refuses a rank whose token differs. prism run and prism env --target need
Linux, and elsewhere exit 3 with kind missing_dependency before any rank connects.
```

## `prism run`

```text
usage: prism run [-h] [--target PATH] [--set K=V] [--params FILE] [--job FILE]
                 [--promise PROPERTY] [--profile NAME] [--out DIR] [--json]
                 scenario

positional arguments:
  scenario            scenario name, as `list` prints it

options:
  -h, --help          show this help message and exit
  --target PATH       the directory to benchmark, required without --job; each rank expands $VAR
                      and ${VAR} in it from its environment, and the run works in a fresh
                      subdirectory of it
  --set K=V           set scenario param K, repeatable; V is read as JSON when it parses, else as
                      text, such as bytes_per_op=4KiB
  --params FILE       a JSON object of scenario params, under any --set
  --job FILE          a job file, which sets the scenario, its params, the target, and the rank
                      count, so it takes no --target, --set, --params, --profile, or --promise
  --promise PROPERTY  declare that the target keeps the POSIX property PROPERTY between clients,
                      repeatable; the run takes it as promised where the target's mount is of
                      class other, so a violation fails the run; a job file carries its site's
                      declaration instead
  --profile NAME      a run profile; quick sets duration_s to 30 unless it defaults to null, and
                      events to 1, each only when the scenario has it and neither --set nor
                      --params sets it
  --out DIR           where rank 0 writes <run_id>.json (default: ./prism-out)
  --json              print the record, or an error, as JSON

Variables: PRISM_RANK and PRISM_WORLD_SIZE (default: unset) set this rank and the world size under
any launcher. PRISM_RDZV (default: unset) is where rank 0 listens, as host:port or [addr]:port.
PRISM_PORT (default: 29555) is rank 0's port when its host comes from MASTER_ADDR under torchrun
or from the SLURM node list. PRISM_RDZV_TIMEOUT_S (default: 300) is how many seconds every rank
has to join rank 0 and a rank's worker processes have to set up, and, capped at 20, it bounds the
wait at the end of a run. It also bounds the torch group starts of the checkpoint.dcp_* scenarios
and the probe of collectives before their setup saves. Otherwise ranks wait for each other as long
as every connection is alive. PRISM_JOB_TOKEN (default: from the launcher's job id) names this run
of the job, and rank 0 refuses a rank whose token differs. prism run and prism env --target need
Linux, and elsewhere exit 3 with kind missing_dependency before any rank connects.
```

## `prism launch`

```text
usage: prism launch [-h] --ranks N|auto|gpu|cpu [--nodes K] [--grace-s S] [--json] -- COMMAND...

positional arguments:
  COMMAND               the full argv each rank runs, after --, such as prism run ...

options:
  -h, --help            show this help message and exit
  --ranks N|auto|gpu|cpu
                        N ranks, one per visible GPU (gpu), one per CPU up to 64 (cpu), or gpu
                        when a GPU is visible and else cpu (auto)
  --nodes K             split the ranks into K simulated nodes of N / K ranks each; it is a test
                        aid on one host and measures no cross-node path (default: 1)
  --grace-s S           after a rank fails, how many seconds, finite and 0 or more, the others get
                        to exit before SIGTERM, then SIGKILL 10 s later (default: 30)
  --json                print a launcher error as JSON; each rank's stdout passes through
                        unchanged, so COMMAND needs its own --json to print JSON

Each rank gets PRISM_RANK, PRISM_WORLD_SIZE, PRISM_LOCAL_RANK, PRISM_LOCAL_WORLD_SIZE, PRISM_RDZV,
and PRISM_JOB_TOKEN, which win over Slurm, MPI, and torchrun variables the shell inherited, and
the torch contract RANK, WORLD_SIZE, LOCAL_RANK, LOCAL_WORLD_SIZE, MASTER_ADDR, and MASTER_PORT.
Each launch draws a new random PRISM_JOB_TOKEN, so rank 0 refuses the ranks of another launch that
drew the same port. The exit code is rank 0's when nonzero, else the largest rank code, a rank
killed by signal S counting as 128 + S. SIGINT, SIGTERM, and SIGHUP stop every rank and exit 128 +
the signal, unless the launcher started with them ignored, as under nohup, in which case the ranks
ignore them too. On Linux, ranks get SIGTERM when the launcher dies, as by a SIGKILL to it alone,
or SIGKILL when it started with SIGTERM ignored. A rank that handles that SIGTERM without exiting
keeps running, so bound the whole job with the scheduler or timeout. A process still live 10 s
after its SIGKILL, as one stuck in the kernel, is named on stderr and left behind, so the launcher
always exits.
```

## `prism selfcheck`

```text
usage: prism selfcheck [-h] --target PATH [--json]

options:
  -h, --help     show this help message and exit
  --target PATH  the directory to check, where each tool writes and reads one file of an eighth of
                 its free bytes, at most 1 GiB, in each of 12 rounds, and removes each round's
                 files
  --json         print the report, or an error, as JSON

Exit 0 when both checks pass. Exit 5 with kind selfcheck_out_of_band when a check's interval lies
outside the band, or selfcheck_inconclusive when its median ratio to fio is outside the band but
its interval crosses it. Off Linux it exits 3 with kind missing_dependency before it writes any
file.
```

## `prism plan`

```text
usage: prism plan [-h] {validate,expand} ...

positional arguments:
  {validate,expand}
    validate         check a plan and list every error with its location
    expand           write one job file per matrix cell and repeat of a plan, in run order, and
                     with --site a launch script per job and a manifest

options:
  -h, --help         show this help message and exit
```

## `prism plan validate`

```text
usage: prism plan validate [-h] [--site SITE] [--profile NAME] [--json] PLAN

positional arguments:
  PLAN            a prism.plan/v1 YAML file

options:
  -h, --help      show this help message and exit
  --site SITE     a prism.site/v1 YAML file; also check each target's path, each job's node rules,
                  and the site's node limits, as plan expand --site does
  --profile NAME  a run profile; quick sets duration_s to 30 unless it defaults to null, and
                  events to 1, each only on a job whose scenario has it and whose plan does not
                  set it
  --json          print the summary, or an error, as JSON
```

## `prism plan expand`

```text
usage: prism plan expand [-h] [--site SITE] --out DIR [--profile NAME] [--json] PLAN

positional arguments:
  PLAN            a prism.plan/v1 YAML file

options:
  -h, --help      show this help message and exit
  --site SITE     a prism.site/v1 YAML file; also write each job's launch.sh beside its job.json,
                  and DIR/manifest.json with the command that submits each
  --out DIR       write each job to DIR/jobs/<job_id>/job.json
  --profile NAME  a run profile; quick sets duration_s to 30 unless it defaults to null, and
                  events to 1, each only on a job whose scenario has it and whose plan does not
                  set it
  --json          print the job list, or an error, as JSON
```

## `prism site`

```text
usage: prism site [-h] {init} ...

positional arguments:
  {init}
    init      probe the login node read-only, ask for what the probe cannot tell, and write a
              commented site profile

options:
  -h, --help  show this help message and exit
```

## `prism site init`

```text
usage: prism site init [-h] --out OUT [--via {local,ssh}] [--host H] [--user U] [--port P]
                       [--jump J] [--answers A] [--yes] [--force]

options:
  -h, --help         show this help message and exit
  --out OUT          the site YAML file to write
  --via {local,ssh}  probe this machine, or the login node over ssh (default: local)
  --host H           with --via ssh, the host or ssh config alias
  --user U           with --via ssh, the login user
  --port P           with --via ssh, the sshd port
  --jump J           with --via ssh, the jump host
  --answers A        a prism.answers/v1 YAML or JSON file; answer nothing on the terminal and take
                     the default of every question it leaves out
  --yes              answer nothing on the terminal and take every default
  --force            replace OUT when it exists
```

## `prism report`

```text
usage: prism report [-h] [--plan PLAN] [--site SITE] [--profile NAME] [--out DIR]
                    [--label TARGET=NAME] [--run NAME=PATH] [--campaign DIR] [--noise FILE]
                    [--policy DIR] [--xcheck FILE] [--json]
                    [RECORD ...]

positional arguments:
  RECORD               a record file, a directory whose *.json files are records, or a campaign
                       dir, which holds campaign.json: the records of its records dir, with its
                       attempts counted per cell of its own plan; a run that two paths name counts
                       once

options:
  -h, --help           show this help message and exit
  --plan PLAN          judge the records against the criteria of this prism.plan/v1 YAML file;
                       exit 0 on pass and 5 on fail or inconclusive
  --site SITE          check each CPU policy reading against the cpu_policy collector of this
                       prism.site/v1 YAML file; a collector reading counts toward an allocation,
                       for comparisons, criteria, and a capacity frontier, only with --site; with
                       --plan, also expand the plan on it, so a mount's qos_cap_bps judges
                       `neighbor below cap` for a job whose plan sets no cap
  --profile NAME       a run profile; quick sets duration_s to 30 unless it defaults to null, and
                       events to 1, each only on a job whose scenario has it and whose plan does
                       not set it; needs --plan, and matches the records of the jobs that plan
                       expand wrote with the same --profile
  --out DIR            also write the run summary into the directory DIR, creating it:
                       summary.json and csv/<table>.csv, whose columns docs/summary.md lists,
                       evidence.html, the verdict and the records, disclosure.json, the
                       prism.disclosure/v1 document (`prism schema disclosure`), index.html, which
                       opens the graphs page, and the run explorer, explorer/graphs.html,
                       explorer/index.html, explorer/run.html, explorer/glossary.html, and
                       explorer/compare.html; a fail or inconclusive verdict still writes them
  --label TARGET=NAME  name the target TARGET as NAME in the printed report, the summary, and the
                       pages that --out writes, where TARGET is a target_label, such as
                       nfs4:/mnt/a or a plan target name; repeat for each target, each NAME
                       distinct
  --run NAME=PATH      instead of RECORD paths, with --out, read the records at PATH as the run
                       NAME, so the run explorer has a page per run and the text report compares
                       runs, the first as the baseline; repeat NAME to add paths to one run
  --campaign DIR       instead of RECORD paths, read the plan, site, records, and attempt markers
                       of the local campaign dir DIR, judge the plan on its records, and count its
                       attempts per plan cell; repeat for more campaigns of the same plan, the
                       first being the one the tables and pages show, and give campaign dirs of
                       different plans as RECORD paths; the verdict is the worst campaign's; two
                       or more compare their cells in the replication table, and with --out write
                       noise.json, their A/A band (`prism schema noise`)
  --noise FILE         judge the replication of two or more --campaign dirs against the A/A band
                       of the prism.noise/v1 file FILE that an earlier report wrote
  --policy DIR         read the CPU policy readings of the records outside any campaign dir from
                       DIR, one campaign's policy dir; a record inside a campaign dir reads only
                       that campaign's policy dir; a collector reading counts toward an allocation
                       only with --site
  --xcheck FILE        read the prism.xcheck/v1 document FILE that tools/xcheck/kit.py wrote;
                       repeat for more; its rows join the text report, the xchecks table, and the
                       evidence page, and never change a verdict or an exit code
  --json               print the report, or an error, as a prism.report/v1 JSON document (`prism
                       schema report`); its `written` lists the paths --out wrote, relative to
                       DIR, and is [] without --out
```

## `prism remote`

```text
usage: prism remote [-h] {probe,site,deploy,submit,status,follow,fetch,cancel,campaigns} ...

positional arguments:
  {probe,site,deploy,submit,status,follow,fetch,cancel,campaigns}
    probe               run the read-only probe on the login node and print its facts as
                        prism.facts/v1
    site                store interview answers, probe the login node once the access answers
                        allow it, print the open questions, and write the slurm site file only
                        when complete
    deploy              install this PRISM and its runtime deps as a bundle named by its digest
                        under the site workdir, reusing a working copy with the same digest
    submit              refuse a plan over the node-hour limit before writing anything, then stage
                        it on the login node and submit the canary jobs, or once they are fetched,
                        the plan jobs
    status              reconcile the campaign's markers and queue, and print each job's state, a
                        summary, and the next command to run
    follow              poll the campaign, run each status, fetch, and submit within the approved
                        limit that next names, stop at each decision with the exact command, and
                        run the report at the end
    fetch               pull the records, exit codes, and log tails this campaign dir lacks
                        through an allowlist, and quarantine invalid records
    cancel              mark the campaign's queued and running jobs cancelled and cancel the
                        scheduler jobs it submitted, never another job
    campaigns           list the campaigns under the site workdir with their plan digests and
                        state counts, so another machine can resume one

options:
  -h, --help            show this help message and exit
```

## `prism remote probe`

```text
usage: prism remote probe [-h] (--site S | --exec ARGV) [--workdir W] [--json]

options:
  -h, --help   show this help message and exit
  --site S     a prism.site/v1 YAML file with an access block
  --exec ARGV  an access argv, split as a shell would split it but never run by one; '' means this
               machine
  --workdir W  an absolute path on the login node; warn when the mount holding it is not a shared
               filesystem
  --json       print the facts, or an error, as JSON
```

## `prism remote site`

```text
usage: prism remote site [-h] --answers A --out OUT [--set ID=VALUE] [--reprobe] [--json]

options:
  -h, --help      show this help message and exit
  --answers A     the prism.answers/v1 JSON file that keeps the answers, created by the first
                  --set; facts.json beside it caches the probe
  --out OUT       the site YAML file to write once every question has an answer and sbatch --test-
                  only accepts the drafted site
  --set ID=VALUE  store VALUE as the answer to question ID before anything else runs: raw text for
                  text and choice questions, JSON for the rest; ID= stores the default
  --reprobe       probe again even when facts.json matches the access answers
  --json          print the draft, or an error, as JSON
```

## `prism remote deploy`

```text
usage: prism remote deploy [-h] --site S [--wheelhouse DIR] [--promote] [--json]

options:
  -h, --help        show this help message and exit
  --site S          a prism.site/v1 YAML file with access, access.workdir, and install.platforms
  --wheelhouse DIR  read the dependency wheels from DIR instead of PyPI
  --promote         also point <workdir>/prism/current at this bundle
  --json            print the deploy, or an error, as JSON
```

## `prism remote submit`

```text
usage: prism remote submit [-h] --site S --plan P --campaign DIR --max-node-hours H [--only ID]
                           [--retry LIST] [--profile NAME] [--json]

options:
  -h, --help          show this help message and exit
  --site S            a prism.site/v1 YAML file with scheduler slurm, access, and limits
  --plan P            a prism.plan/v1 YAML file
  --campaign DIR      the local campaign dir, created by the first submit; its name,
                      [a-z0-9-]{1,40}, names the campaign
  --max-node-hours H  the node-hours the user approved; submit refuses a bound above it
  --only ID           submit only this plan job id; repeat for more
  --retry LIST        also submit jobs in these states, a comma list of failed, lost, and
                      ambiguous, as their next attempt
  --profile NAME      a run profile; quick sets duration_s to 30 unless it defaults to null, and
                      events to 1, each only on a job whose scenario has it and whose plan does
                      not set it; the campaign keeps the plan with those values, so later submits
                      need no --profile
  --json              print the submit, or an error, as JSON
```

## `prism remote status`

```text
usage: prism remote status [-h] --campaign DIR [--site S] [--wait-s N] [--json]

options:
  -h, --help      show this help message and exit
  --campaign DIR  the local campaign dir
  --site S        rebuild a missing local campaign dir from the cluster through this prism.site/v1
                  YAML file
  --wait-s N      while jobs are in flight, poll for up to N seconds, at most 540, and return on
                  the first changed state, by N plus 8 s unless the first polls take longer; a CPU
                  policy collector run still going at N is stopped and its reading stays due, as
                  does one not started by N or run without --wait-s, so give N above
                  cpu_policy.timeout_s
  --json          print the status, or an error, as JSON
```

## `prism remote follow`

```text
usage: prism remote follow [-h] --campaign DIR [--site S] [--wait-s N] [--report-out DIR] [--json]

options:
  -h, --help        show this help message and exit
  --campaign DIR    the local campaign dir
  --site S          rebuild a missing local campaign dir from the cluster through this
                    prism.site/v1 YAML file
  --wait-s N        the --wait-s of each status poll, at most 540 (default: 540)
  --report-out DIR  run the report with --out DIR, which writes the run summary there
  --json            print one line per poll and step, then the stop or the report, or an error, as
                    JSON
```

## `prism remote fetch`

```text
usage: prism remote fetch [-h] --campaign DIR [--json]

options:
  -h, --help      show this help message and exit
  --campaign DIR  the local campaign dir
  --json          print the counts, or an error, as JSON
```

## `prism remote cancel`

```text
usage: prism remote cancel [-h] --campaign DIR [--only ID] [--json]

options:
  -h, --help      show this help message and exit
  --campaign DIR  the local campaign dir
  --only ID       cancel only this job id; repeat for more
  --json          print the cancel, or an error, as JSON
```

## `prism remote campaigns`

```text
usage: prism remote campaigns [-h] --site S [--json]

options:
  -h, --help  show this help message and exit
  --site S    a prism.site/v1 YAML file with access and access.workdir
  --json      print the list, or an error, as JSON
```
