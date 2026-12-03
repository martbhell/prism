# Quickstart

This page runs PRISM on one host, first on one rank and then on several. Install PRISM first, as the [README](../README.md#install) says. The examples pipe JSON through [jq](https://jqlang.org/), and their output leaves out the progress lines that PRISM prints on stderr. [guides.md](guides.md) goes on from here to check a mount and qualify it.

## Run one scenario

Run `selftest.sleep` on one rank against a directory. Each of its 1000 ops sleeps 1 ms and reports 4 KiB without moving any, and the run fails with exit 4 if the median op is more than 100 µs off:

```console
$ mkdir -p /tmp/prism-quickstart
$ prism run selftest.sleep --target /tmp/prism-quickstart --set bytes_per_op=4KiB --out out --json | jq -c '{run_id, status, phase: (.phases[-1] | {kind, ops, bytes, wall_ns, throughput_bps, ops_per_s, p50_ns: .latency.p50_ns, p99_ns: .latency.p99_ns, timing_quality})}'
{"run_id":"selftest.sleep-20261023T185558Z-75a9ff0c","status":"ok","phase":{"kind":"measured","ops":1000,"bytes":4096000,"wall_ns":1005868611,"throughput_bps":4072102.414974355,"ops_per_s":994.1656286558484,"p50_ns":1001072,"p99_ns":1003515,"timing_quality":"good"}}
```

The run writes the same record to `out/<run_id>.json`. `--set K=V` sets one scenario param, and `prism describe selftest.sleep` lists them all. The run works in a fresh `prism-<run_id>` directory under `--target` and removes it at the end. Under `prism launch --ranks N --` or any launcher that [Run several ranks](#run-several-ranks) names, every rank runs the same command and rank 0 writes one record for all of them.

## See what PRISM can run

The other commands describe what PRISM can run and what it writes:

```console
$ prism --version
prism 0.1.0
$ prism list --json | jq -c '.scenarios[:2] | map(.name)'
["agent.session","agent.tools"]
$ prism list --json | jq -c '.scenarios[0] | keys'
["name","requires","summary","version"]
$ prism describe selftest.sleep --json | jq -c '.phases'
[{"name":"sleep","kind":"measured","cache":"as-is","iterations":1000,"stonewall_ns":null,"window":null,"aligned_start":false,"ops_vary":false}]
$ prism schema record | jq -c '.properties | keys'
["cache","client_idle","client_idle_use","cpu_policy_lead_ns","data_pattern","declared_promises","deferred_ns","durability","error","failed_phase","findings_complete","finished_at","io_mode","job_id","neighbor","neighbor_version","node_facts","params","phases","prepare_ns","ranks","run_id","scenario","scenario_version","schema_version","semantics","setup_ns","side_files","started_at","status","target","target_list","targets","teardown","teardown_ns","timing","tool","verify_ns","workload","writeback_errors"]
$ prism list --bogus --json; echo rc=$?
{"error": {"kind": "usage", "message": "unrecognized arguments: --bogus", "rank": null, "details": []}}
rc=2
```

With `--json`, every command but `prism launch` and `prism remote follow` prints one JSON document on stdout, errors included, unless a signal stops it or its stdout is closed. A command that reports an error exits with the code of its kind. `prism remote follow --json` prints one JSON document per line, as [Follow](remote.md#follow) describes. `prism launch --json` prints only a launcher error as JSON and passes each rank's stdout through unchanged, so `prism launch --ranks 2 --json -- prism list --json` prints two JSON documents, one per rank. Give the child command its own `--json` when you want JSON from it. `prism describe <scenario> --json` prints a scenario's version, which its records hold as `scenario_version`, its params as a JSON Schema, their defaults, the phases it runs with those defaults, the metric names of each phase, what it requires, and its `workload`: what one op is, whether ops are synchronized across ranks, and whether each work param is a `total` the ranks split or a `per_rank` amount. [scenarios.md](scenarios.md) lists the same for every scenario, and [AGENTS.md](../AGENTS.md#how-to-add-a-scenario) says how to add one. The [benchmark index](README.md#benchmarks) links one plain-language page per benchmark, which says what it tests, why that matters for AI research workloads, and how to run it, and `prism describe <scenario> --doc` prints that page. `prism schema record` prints the JSON Schema of the record each run writes, and [record.md](record.md) lists its fields. [cli.md](cli.md) holds the help of every command. `python -m prism_bench` runs the same CLI.

## Run several ranks

PRISM reads each rank's place in the job from torchrun, SLURM, OpenMPI, MPICH, PMIx, or plain `RANK` and `WORLD_SIZE` variables, and the ranks talk over TCP to rank 0. `prism launch` starts N ranks on one host. `prism env --calibrate --json` checks that every rank can reach rank 0 and measures how closely their clocks line up:

```console
$ prism launch --ranks 4 -- prism env --calibrate --json 2>/dev/null | jq -c '{context: (.context | del(.job_token)), timing}'
{"context":{"rank":0,"world_size":4,"local_rank":0,"local_world_size":4,"node_rank":0,"num_nodes":1,"launcher":"env","rdzv":["127.0.0.1",51467],"job_id":null},"timing":{"clock":"perf_counter_ns","barrier_spread_ns":150316,"rtt_p99_ns":0,"skew_bound_ns":150316}}
```

Only rank 0 prints. The port and the timings change from run to run. The projection leaves out `job_token`, which `prism launch` draws at random for each launch ([One hub per job](launch-your-own.md#one-hub-per-job)). `skew_bound_ns` bounds how far apart the ranks start a timed phase, and [timing-protocol.md](timing-protocol.md) explains how it is measured. On one host it measures loopback and scheduling overhead, not a cluster network. There `rtt_p99_ns` is 0, since every rank shares rank 0's clock domain. [launch-your-own.md](launch-your-own.md) lists the `PRISM_*` variables that set the rank or the rendezvous address by hand, and shows how to start ranks on several hosts without Slurm.

## Run on one host

`prism launch` starts every rank of a job on this host and supervises them as one group, so when one rank fails the others get `--grace-s` seconds to exit. `--ranks auto` sizes the job to the host:

```console
$ prism launch --ranks auto -- prism run data.write --target <dir> --json
```

Before the first rank starts, the launcher prints one line on stderr with the count and the reason, such as `prism launch: 4 ranks, one per visible GPU (4 GPUs, 184 CPUs)`. When a cgroup CPU quota sets a CPU-based count, a second line names it, such as `prism launch: cgroup CPU quota allows 2 CPUs`.

| `--ranks` | Ranks started |
| --- | --- |
| `N` | `N`, as given, never capped |
| `gpu` | One per visible GPU, counted from `CUDA_VISIBLE_DEVICES` or else `/proc/driver/nvidia/gpus`. No visible GPU exits 3 with kind `missing_dependency` |
| `cpu` | One per usable CPU, up to 64: the affinity mask, lowered to the strictest CPU quota of this process's cgroup and its ancestors, in whole CPUs. It reads the cgroup v2 `cpu.max` or the cgroup v1 `cpu.cfs_quota_us` that an `agent.session` record reads, so the count is the whole CPUs of the record's `effective_cpus` on each cgroup layout |
| `auto` | `gpu` when a GPU is visible, else `cpu` |

`--nodes K` splits the ranks into K simulated nodes of N / K ranks each, so a scenario that needs more than one node runs here too. It is a test aid. Every rank still runs on this host and talks over loopback, so it measures no cross-node path, and a count that K does not divide exits 2. The eight benchmarks that default to `cross_node`, which [Run a scenario](../AGENTS.md#run-a-scenario) lists, run under `--nodes 2` only on a shared mount such as NFS, because a `coord.*` or `swarm.*` job over more than one node exits 2 on a local filesystem. On a local filesystem, set them to `same_node`.

A FUSE target, such as sshfs (`fuse.sshfs`) or EdenFS (`fuse`), is mount class `other`, so it promises no POSIX property, and its numbers measure the path through the FUSE daemon. `cold` there drops only the client kernel's pages, and on a daemon without `keep_cache`, such as sshfs with default options, a `warm` phase exits 3 with kind `cache_not_warm` by design. A file the daemon serves with direct IO counts as uncached, as the FUSE paragraph of [timing-protocol.md](timing-protocol.md#cache-preparation) explains.

A plan with more than a few jobs runs better as a campaign on this host, `prism remote submit --site sites/local.yaml`, which adds the canary, the node-hour budget, one job at a time, and resume after a restart. That site keeps the job files, logs, and records in `~/prism-work`, and submit refuses a workdir that another user owns or can write. [Campaigns on this host](remote.md#campaigns-on-this-host) gives the site and the loop.
