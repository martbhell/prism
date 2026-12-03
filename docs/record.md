# RunRecord v2

Generated from `schemas/record.v2.json` by `python tools/gen_docs.py`. Do not edit by hand. docs/metrics.md defines each numeric field.

| Field | Type | Description |
| --- | --- | --- |
| `cache` | `CacheInfo \| null` | The page-cache state before the first measured phase, set only in a record written before PRISM recorded `phases[].cache`, and null in every newer record. `phases[].cache` describes its fields. |
| `cache.cold_after_ns` | `integer \| null` |  |
| `cache.drop_method` | `"fadvise" \| "hook" \| "none"` |  |
| `cache.first_pass_ns` | `integer \| null` |  |
| `cache.missing` | `integer \| null` |  |
| `cache.missing_first` | `string \| null` |  |
| `cache.policy` | `"cold" \| "warm" \| "as-is"` |  |
| `cache.residency_before_pct` | `number \| null` |  |
| `cache.residency_max_pct` | `number \| null` |  |
| `cache.residency_min_pct` | `number \| null` |  |
| `cache.residency_unknown` | `string \| null` |  |
| `cache.sample_files` | `integer \| null` |  |
| `client_idle` | `boolean \| null` |  |
| `client_idle_use` | `array of ClientIdleUse \| null` |  |
| `client_idle_use[].node` | `integer` |  |
| `client_idle_use[].op_counts` | `object of integer` |  |
| `client_idle_use[].target` | `integer \| null` |  |
| `cpu_policy_lead_ns` | `integer \| null` | The time in ns that the job's `launch.sh` waited before it started PRISM, so that the site's `cpu_policy` collector could read the node before the first measured phase, as docs/metrics.md defines it. 0 when the job waited no lead, as on a site without `cpu_policy`, and null when the variable that gives it holds no whole number, and in a record written before PRISM recorded it. |
| `data_pattern` | `string \| null` | How the run's file bytes were made: `seeded:<seed>` when a seed param sets them, then `; distinct<=<n>` when the scenario recorded a bound on how much of that data repeats, and null when no seed param sets them. `n` bounds the distinct bytes among the bytes that the phases count, up to per-file headers that name a device, as the benchmark page says, so storage that deduplicates or compresses data can store and move that few, as docs/metrics.md says under `bytes`. `seeded:<seed>` alone makes no claim either way: a scenario that records no bound, a run that failed before its scenario learned the bound or could not stat the files that give it, and a record written before PRISM recorded it hold that form. Each benchmark page says whether its files repeat data. |
| `declared_promises` | `array of "close_to_open" \| "rename_exclusive" \| "fcntl_exclusion" \| "flock_exclusion" \| "excl_create" \| "atomic_replace" \| "no_estale" \| "append_atomic" \| "visible_within_timeout" \| "inplace_atomic" \| "link_exclusive" \| "write_visible" \| null` | The properties declared for every target of the run, by the `promises` of the site's mounts through the job file or by `prism run --promise`, which the run took as promised on each mount of class `other`. None when none was declared. |
| `deferred_ns` | `integer \| null` | The most time any rank spent in the deferred stage, in ns, as docs/metrics.md defines it, over the ranks whose stage times rank 0 had collected when it wrote the record. Null when none of them started the stage, and in a record written before PRISM recorded it. |
| `durability` | `"fsync" \| "close" \| "none" \| "fdatasync" \| null` |  |
| `error` | `ErrorInfo \| null` | Why a run failed: the `PrismError` fields, with `rank` None when no single rank failed, and `capability` None for a failure that names no filesystem feature and in a record written before PRISM recorded it. It is the error that `verdict.outcome` picks from every rank's failure and findings, by the rule of docs/timing-protocol.md ("Findings"): the lowest rank's wrong data as `verify_mismatch`, or without any the lowest failed rank's failure that is not a skip (exit 3), or else the lowest failed rank's skip, and its message then names the first three other failures that differ from it and how many more failed otherwise. |
| `error.capability` | `"rename_noreplace" \| "rename_exchange" \| "tmpfile_link" \| "copy_file_range" \| "copy_offload" \| "reflink" \| "ofd_lock" \| "posix_lock" \| "flock" \| "user_xattr" \| "fallocate" \| "punch_hole" \| "seek_hole" \| "statx_btime" \| "direct_io" \| null` |  |
| `error.kind` | `ErrorKind` | Every failure kind PRISM reports. The value is the `kind` string of a JSON error document and of a record's `error` block. |
| `error.message` | `string` |  |
| `error.rank` | `integer \| null` |  |
| `failed_phase` | `FailedPhase \| null` | The client counters, node counters, and mount state that the ranks read before and after the phase that failed, which has no `phases` entry, with the phase's name, or the name of its window's lead when it shares a window. When a rank was lost after the phase started and before rank 0 had gathered it, `failed_phase` holds only rank 0's own readings, none when rank 0 sat the phase out or met the loss before its closing counter readings. Null when no phase failed, when the failure came before the phase started, as in cache preparation, and in a record written before PRISM recorded it. |
| `failed_phase.client` | `array of ClientCounters` | One node's client counters for one target, and for NFS one op class, over one phase. `target` is the index into the job's targets, None for a one-target job. On NFS the counters come from `/proc/self/mountstats`, one entry per op class, and `calls` maps each op of the class whose calls rose to its `NfsCalls`, so their `ops` sum to `rpc_ops`. A target without per-op stats has one entry with `op_class` and every counter None, and so has a node and mount whose per-op counters fell between the readings, as after a remount. On Lustre that entry's `llite` maps each llite stats counter that rose to its `LliteCount`, and is None where the stats are unreadable, as for a user without root on Lustre 2.15, and then `llite_unreadable` says why, as `listdir of /sys/kernel/debug/lustre/llite raised EACCES (needs root)`. `ldlm` maps each lock namespace of the mount's filesystem to its `LdlmNamespace` after the phase, and `mdc_max_rpcs_in_flight` each metadata client of it to its `max_rpcs_in_flight` under `/sys/fs/lustre/mdc`, each None where that directory is unreadable. `calls`, `llite`, and the Lustre fields are None in a record written before PRISM recorded them. `per_call` maps each `ScanOp` in `calls` to its `NfsPerCall` on a phase with `scans`, and is None on every other phase. `interval_ns` is the monotonic time between the two client readings that counted every counter of the entry, read before the phase's agreement and after its closing barrier, so it holds more than the phase window; None in a record written before PRISM recorded it. `rpc_depth_mean` is the summed `execute_sum_ns` of `calls` over `interval_ns`, an estimate of the mean count of the class's RPCs in flight between the readings, None off NFS and in a record written before PRISM recorded it. |
| `failed_phase.client[].calls` | `object of NfsCalls \| null` | One NFS op's calls on one node and mount over one phase, from the op's line in `/proc/self/mountstats`: the calls that completed, the bytes they sent and received, their round trip and execute times summed in ns, and the calls that ended in an error. The kernel counts the times in whole ms (net/sunrpc/stats.c), so each sum is a multiple of 10**6. |
| `failed_phase.client[].calls.<key>.bytes_recv` | `integer` |  |
| `failed_phase.client[].calls.<key>.bytes_sent` | `integer` |  |
| `failed_phase.client[].calls.<key>.errors` | `integer` |  |
| `failed_phase.client[].calls.<key>.execute_sum_ns` | `integer` |  |
| `failed_phase.client[].calls.<key>.ops` | `integer` |  |
| `failed_phase.client[].calls.<key>.rtt_sum_ns` | `integer` |  |
| `failed_phase.client[].exe_mean_ns` | `number \| null` |  |
| `failed_phase.client[].interval_ns` | `integer \| null` |  |
| `failed_phase.client[].ldlm` | `object of LdlmNamespace \| null` | One Lustre client lock namespace after a phase, from its directory under `/sys/fs/lustre/ldlm/namespaces`: `lock_count`, the locks the client held, `lru_size`, the most it keeps unused, 0 when the client sizes its LRU itself, `lock_unused_count`, the unused locks in its LRU, and `lru_max_age_ns`, the age at which the client cancels an unused lock, each None when its file is unreadable and the last two also in a record written before PRISM recorded them (lustre/ldlm/ldlm_resource.c). |
| `failed_phase.client[].ldlm.<key>.lock_count` | `integer \| null` |  |
| `failed_phase.client[].ldlm.<key>.lock_unused_count` | `integer \| null` |  |
| `failed_phase.client[].ldlm.<key>.lru_max_age_ns` | `integer \| null` |  |
| `failed_phase.client[].ldlm.<key>.lru_size` | `integer \| null` |  |
| `failed_phase.client[].llite` | `object of LliteCount \| null` | One counter of a Lustre client's llite stats over one phase: `samples`, the events it counted, and the sum of their sizes as `bytes` for a counter in bytes, or of their times as `time_ns` for a counter in usecs, else None. |
| `failed_phase.client[].llite.<key>.bytes` | `integer \| null` |  |
| `failed_phase.client[].llite.<key>.samples` | `integer` |  |
| `failed_phase.client[].llite.<key>.time_ns` | `integer \| null` |  |
| `failed_phase.client[].llite_unreadable` | `string \| null` |  |
| `failed_phase.client[].mdc_max_rpcs_in_flight` | `object of integer \| null \| null` |  |
| `failed_phase.client[].node` | `integer` |  |
| `failed_phase.client[].op_class` | `"data" \| "metadata" \| null` |  |
| `failed_phase.client[].per_call` | `object of NfsPerCall \| null` | One directory-listing op's `NfsCalls` per call, on one node and mount over one paced scan phase of `metadata.list`: its calls per second of the `interval_ns` of its `ClientCounters`, the two client readings that counted them, which hold more than the phase window, the entries the node's ranks listed over its calls, and its reply bytes, round trip, and execute time over its calls. |
| `failed_phase.client[].per_call.<key>.bytes_recv_per_call` | `number` |  |
| `failed_phase.client[].per_call.<key>.calls_per_s` | `number` |  |
| `failed_phase.client[].per_call.<key>.entries_per_call` | `number` |  |
| `failed_phase.client[].per_call.<key>.execute_per_call_ns` | `number` |  |
| `failed_phase.client[].per_call.<key>.rtt_per_call_ns` | `number` |  |
| `failed_phase.client[].queue_mean_ns` | `number \| null` |  |
| `failed_phase.client[].rpc_depth_mean` | `number \| null` |  |
| `failed_phase.client[].rpc_ops` | `integer \| null` |  |
| `failed_phase.client[].rpc_retrans` | `integer \| null` |  |
| `failed_phase.client[].rtt_mean_ns` | `number \| null` |  |
| `failed_phase.client[].target` | `integer \| null` |  |
| `failed_phase.mount_state` | `array of MountState` | One node's mount of one target over one phase, read with its `ClientCounters`. `statfs_before` and `statfs_after` are the `Statfs` of the reading rank's target just before the first counter reading and just after the second. On NFS, `state_calls` maps each op of `STATE_OPS` whose calls rose to its `NfsCalls`, `events` each counter of the block's `events:` line to its rise, and `transports` holds one `TransportDelta` per `xprt:` line, in print order. Off NFS they are None. On Lustre, `osc` maps each object storage client of the mount's filesystem to its `OscState`, and is None off Lustre. `unread` maps `statfs`, `state_calls`, `events`, `transports`, or `osc` to why it is None on its filesystem, such as `transport count changed from 2 to 1`, or `counter fell between readings` for `state_calls` after a remount. |
| `failed_phase.mount_state[].events` | `object of integer \| null` |  |
| `failed_phase.mount_state[].node` | `integer` |  |
| `failed_phase.mount_state[].osc` | `object of OscState \| null` | One Lustre object storage client of a mount at the readings before and after a phase: `grant_bytes_*`, its `cur_grant_bytes`, the space its object storage target granted it for cached writes, and `avail_bytes_*`, the target's `kbytesavail` in bytes, its free space as the client last saw it, each None when its file is unreadable. |
| `failed_phase.mount_state[].osc.<key>.avail_bytes_after` | `integer \| null` |  |
| `failed_phase.mount_state[].osc.<key>.avail_bytes_before` | `integer \| null` |  |
| `failed_phase.mount_state[].osc.<key>.grant_bytes_after` | `integer \| null` |  |
| `failed_phase.mount_state[].osc.<key>.grant_bytes_before` | `integer \| null` |  |
| `failed_phase.mount_state[].state_calls` | `object of NfsCalls \| null` | One NFS op's calls on one node and mount over one phase, from the op's line in `/proc/self/mountstats`: the calls that completed, the bytes they sent and received, their round trip and execute times summed in ns, and the calls that ended in an error. The kernel counts the times in whole ms (net/sunrpc/stats.c), so each sum is a multiple of 10**6. |
| `failed_phase.mount_state[].state_calls.<key>.bytes_recv` | `integer` |  |
| `failed_phase.mount_state[].state_calls.<key>.bytes_sent` | `integer` |  |
| `failed_phase.mount_state[].state_calls.<key>.errors` | `integer` |  |
| `failed_phase.mount_state[].state_calls.<key>.execute_sum_ns` | `integer` |  |
| `failed_phase.mount_state[].state_calls.<key>.ops` | `integer` |  |
| `failed_phase.mount_state[].state_calls.<key>.rtt_sum_ns` | `integer` |  |
| `failed_phase.mount_state[].statfs_after` | `Statfs \| null` | The statvfs(3) of a target: its inodes, `f_files`, its free inodes, `f_ffree`, the bytes an unprivileged process may still write, `f_bavail` times `f_frsize`, and its size, `f_blocks` times `f_frsize`. |
| `failed_phase.mount_state[].statfs_after.avail_bytes` | `integer` |  |
| `failed_phase.mount_state[].statfs_after.inodes_free` | `integer` |  |
| `failed_phase.mount_state[].statfs_after.inodes_total` | `integer` |  |
| `failed_phase.mount_state[].statfs_after.total_bytes` | `integer` |  |
| `failed_phase.mount_state[].statfs_before` | `Statfs \| null` | The statvfs(3) of a target: its inodes, `f_files`, its free inodes, `f_ffree`, the bytes an unprivileged process may still write, `f_bavail` times `f_frsize`, and its size, `f_blocks` times `f_frsize`. |
| `failed_phase.mount_state[].statfs_before.avail_bytes` | `integer` |  |
| `failed_phase.mount_state[].statfs_before.inodes_free` | `integer` |  |
| `failed_phase.mount_state[].statfs_before.inodes_total` | `integer` |  |
| `failed_phase.mount_state[].statfs_before.total_bytes` | `integer` |  |
| `failed_phase.mount_state[].target` | `integer \| null` |  |
| `failed_phase.mount_state[].transports` | `array of TransportDelta \| null` |  |
| `failed_phase.mount_state[].transports[].backlog_mean` | `number \| null` |  |
| `failed_phase.mount_state[].transports[].bad_xids` | `integer \| null` |  |
| `failed_phase.mount_state[].transports[].connects` | `integer \| null` |  |
| `failed_phase.mount_state[].transports[].max_slots` | `integer \| null` |  |
| `failed_phase.mount_state[].transports[].pending_mean` | `number \| null` |  |
| `failed_phase.mount_state[].transports[].proto` | `string` |  |
| `failed_phase.mount_state[].transports[].recvs` | `integer \| null` |  |
| `failed_phase.mount_state[].transports[].sending_mean` | `number \| null` |  |
| `failed_phase.mount_state[].transports[].sends` | `integer \| null` |  |
| `failed_phase.mount_state[].transports[].slots_mean` | `number \| null` |  |
| `failed_phase.mount_state[].unread` | `object of string` |  |
| `failed_phase.name` | `string` |  |
| `failed_phase.node_counters` | `array of NodeCounters` | One node's CPU, network, memory, and delegation returns over one phase, read by the node's local rank 0. `cpu_busy_pct` is the busy share of all CPUs in percent, from the `cpu` line of `/proc/stat`, with iowait counted as idle. `net` maps each interface of `/proc/net/dev` whose byte counts rose to its `NicBytes`, loopback included. `mem_used_bytes` is `MemTotal` minus `MemAvailable` of `/proc/meminfo` after the phase. `cpu_some_us` is the rise of the `total` of the `some` line of `/proc/pressure/cpu`, the microseconds in which at least one runnable task waited for a CPU, and `interval_ns` the monotonic time between the two readings, the interval that `cpu_busy_pct` and `cpu_some_us` cover. `delegreturns` is the rise of the `DELEGRETURN` op count, summed over the distinct NFS mounts of the job's targets on the node, and counts the delegations that any process on the node returned. A field is None when its file is unreadable, `cpu_busy_pct` also when no tick passed, `cpu_some_us` also on a kernel without pressure stall information, and `delegreturns` also when no target is on an NFS mount or no such mount counts `DELEGRETURN`, as an NFSv3 mount does not. `netns` is the reading process's network namespace, the target of `/proc/self/ns/net` such as `net:[4026531992]`, whose interfaces `net` counts, and `netns_host` says whether it is the namespace of the host's init, None when the rank cannot tell: it cannot read PID 1's link, or it runs in a PID namespace of its own, as in a container, where PID 1 is not the host's init. A rank in a container's own network namespace counts only that namespace's interfaces, which may carry none of the storage traffic (network_namespaces(7)). `dentries_before` and `dentries_after` are the node's `DentryState` at the two readings, and `memory_cgroup` the node reader's `CgroupMemory`. `unread` maps `dentry_state` or `memory_cgroup` to why it is None, such as `memory controller on a cgroup v1 hierarchy`. `interval_ns` is None only in records written before it existed, and `netns`, `netns_host`, the dentries, and `memory_cgroup` are None, and `unread` empty, in records written before PRISM recorded them. |
| `failed_phase.node_counters[].cpu_busy_pct` | `number \| null` |  |
| `failed_phase.node_counters[].cpu_some_us` | `integer \| null` |  |
| `failed_phase.node_counters[].delegreturns` | `integer \| null` |  |
| `failed_phase.node_counters[].dentries_after` | `DentryState \| null` | The node's dentry cache, from `/proc/sys/fs/dentry-state`: the dentries the kernel holds, those that no process uses, and the negative ones, which cache a name that does not exist. |
| `failed_phase.node_counters[].dentries_after.dentries` | `integer` |  |
| `failed_phase.node_counters[].dentries_after.dentries_negative` | `integer` |  |
| `failed_phase.node_counters[].dentries_after.dentries_unused` | `integer` |  |
| `failed_phase.node_counters[].dentries_before` | `DentryState \| null` | The node's dentry cache, from `/proc/sys/fs/dentry-state`: the dentries the kernel holds, those that no process uses, and the negative ones, which cache a name that does not exist. |
| `failed_phase.node_counters[].dentries_before.dentries` | `integer` |  |
| `failed_phase.node_counters[].dentries_before.dentries_negative` | `integer` |  |
| `failed_phase.node_counters[].dentries_before.dentries_unused` | `integer` |  |
| `failed_phase.node_counters[].interval_ns` | `integer \| null` |  |
| `failed_phase.node_counters[].mem_used_bytes` | `integer \| null` |  |
| `failed_phase.node_counters[].memory_cgroup` | `CgroupMemory \| null` | The cgroup v2 memory controller of the node reader over one phase: `cgroup`, its `0::` line of `/proc/self/cgroup`, `cgroup_ns_root`, whether the cgroup mount shows the top of a cgroup namespace, `memory.max` after the phase, None for `max`, `memory.current` before and after, `memory.peak` after, None on a kernel without it, and the rise of each `memory.events` key. |
| `failed_phase.node_counters[].memory_cgroup.cgroup` | `string` |  |
| `failed_phase.node_counters[].memory_cgroup.cgroup_ns_root` | `boolean` |  |
| `failed_phase.node_counters[].memory_cgroup.memory_current_after_bytes` | `integer` |  |
| `failed_phase.node_counters[].memory_cgroup.memory_current_before_bytes` | `integer` |  |
| `failed_phase.node_counters[].memory_cgroup.memory_events` | `object of integer` |  |
| `failed_phase.node_counters[].memory_cgroup.memory_max_bytes` | `integer \| null` |  |
| `failed_phase.node_counters[].memory_cgroup.memory_peak_bytes` | `integer \| null` |  |
| `failed_phase.node_counters[].net` | `object of NicBytes \| null` | The bytes one network interface received and sent, from `/proc/net/dev`. |
| `failed_phase.node_counters[].net.<key>.rx_bytes` | `integer` |  |
| `failed_phase.node_counters[].net.<key>.tx_bytes` | `integer` |  |
| `failed_phase.node_counters[].netns` | `string \| null` |  |
| `failed_phase.node_counters[].netns_host` | `boolean \| null` |  |
| `failed_phase.node_counters[].node` | `integer` |  |
| `failed_phase.node_counters[].unread` | `object of string` |  |
| `findings_complete` | `boolean \| null` | Whether every rank's findings had reached rank 0 when it wrote the record. False in the copy written with `teardown` `pending`, and in the record written after teardown when rank 0 met a lost rank, when a rank's doc of the end of the run did not reach rank 0 within its wait, or when a forked worker of a rank died before it sent its findings. True otherwise, and null in a record written before PRISM recorded it. |
| `finished_at` | `string` |  |
| `io_mode` | `"buffered" \| "direct" \| null` |  |
| `job_id` | `string \| null` |  |
| `neighbor` | `NeighborSpec \| null` | A second load that runs inside the job, on `ranks` of the job's ranks, while the job's own scenario, the victim, runs on the rest. The neighbor runs `scenario` with `params` against `target`, the victim's target when None. `separate_nodes` gives the neighbor its own nodes, and `same_nodes` gives it the same share of every node. The victim starts `lead_s` after the neighbor, and the neighbor runs `tail_s` past the victim's `duration_s`. `qos_cap_bps` is the target's QoS cap, which the record compares with the neighbor's throughput. Every number is finite. Unknown fields fail validation. |
| `neighbor.lead_s` | `number` |  |
| `neighbor.params` | `object` |  |
| `neighbor.placement` | `"separate_nodes" \| "same_nodes"` |  |
| `neighbor.qos_cap_bps` | `number \| null` |  |
| `neighbor.ranks` | `integer` |  |
| `neighbor.scenario` | `string` |  |
| `neighbor.tail_s` | `number` |  |
| `neighbor.target` | `string \| array of string \| null` |  |
| `neighbor_version` | `integer \| null` |  |
| `node_facts` | `array of NodeFacts \| null` |  |
| `node_facts[].cpu_model` | `string \| null` |  |
| `node_facts[].cpus` | `integer \| null` |  |
| `node_facts[].kernel` | `string \| null` |  |
| `node_facts[].libc` | `string \| null` |  |
| `node_facts[].mem_total_bytes` | `integer \| null` |  |
| `node_facts[].modules` | `object of ModuleIdentity \| null` | One kernel module of the filesystem client as `/sys/module/<name>` shows it: the text of its `version` file, which only a module that declares a version has, and of its `srcversion` file, a hash of its source that a built-in module lacks, each None when the file is missing. |
| `node_facts[].modules.<key>.srcversion` | `string \| null` |  |
| `node_facts[].modules.<key>.version` | `string \| null` |  |
| `node_facts[].mounts` | `array of NodeMount \| null` |  |
| `node_facts[].mounts[].capabilities` | `Capabilities \| null` | The capability facts of one mount as one node probed them, once per run in a probe directory under the target: one `CapabilityFact` per `Capability`, the resolution in ns at which the target stored a modification time, None when it matched no step, the monotonic ns the probes took, and `left`, the probe directory when its removal failed. |
| `node_facts[].mounts[].capabilities.facts` | `object of CapabilityFact` | Whether a target offers one `Capability`: `supported` is None when the probe could not tell, `errno` names the error behind a False or None, and `note` is a fixed-form detail, such as `replaced an existing name`. |
| `node_facts[].mounts[].capabilities.facts.<key>.errno` | `string \| null` |  |
| `node_facts[].mounts[].capabilities.facts.<key>.note` | `string \| null` |  |
| `node_facts[].mounts[].capabilities.facts.<key>.supported` | `boolean \| null` |  |
| `node_facts[].mounts[].capabilities.left` | `string \| null` |  |
| `node_facts[].mounts[].capabilities.mtime_granularity_ns` | `integer \| null` |  |
| `node_facts[].mounts[].capabilities.probe_ns` | `integer` |  |
| `node_facts[].mounts[].effective_options` | `object of string \| null` |  |
| `node_facts[].mounts[].lustre_version` | `string \| null` |  |
| `node_facts[].mounts[].options` | `object of string` |  |
| `node_facts[].mounts[].source` | `string` |  |
| `node_facts[].nic_speeds_mbps` | `object of integer \| null` |  |
| `node_facts[].node` | `integer` |  |
| `node_facts[].sources` | `object of "/proc/sys/kernel/osrelease" \| "platform.release" \| "/proc/stat" \| "os.cpu_count" \| "/proc/cpuinfo" \| "sysctl" \| "platform.processor" \| "platform.machine" \| null` |  |
| `node_facts[].tool_path` | `string \| null` |  |
| `node_facts[].tools` | `array of ToolIdentity` | One tool a job names, as one node resolved it. `name` is the tool's key in the params' `tools()`, such as `git`. `path` is where the node's `PATH`, or the absolute command, led, and `real` that path with every symlink resolved. `version` is the first line that `--version`, or `-VV` for python, printed in a clean environment, `sha256` is the hash of the file at `real`, and `fs_type` is the type of the mount holding it. A fact the node could not read is None, and `error` says why, such as `not found on PATH`. |
| `node_facts[].tools[].error` | `string \| null` |  |
| `node_facts[].tools[].fs_type` | `string \| null` |  |
| `node_facts[].tools[].name` | `string` |  |
| `node_facts[].tools[].path` | `string \| null` |  |
| `node_facts[].tools[].real` | `string \| null` |  |
| `node_facts[].tools[].sha256` | `string \| null` |  |
| `node_facts[].tools[].version` | `string \| null` |  |
| `node_facts[].tools_digest` | `string \| null` |  |
| `params` | `object` |  |
| `phases` | `array of PhaseRecord` | `stats.PhaseResult` as a record field, plus the per-rank shares it reduced, the phase's wall-clock start, its stonewall, its start spread, and the NFS client counters around it. `cache` is the page-cache state the first node, in rank order, that measured a file (or the first node when all measured no file) prepared and measured before it, None in a record written before PRISM recorded it. `sweep_nodes` lists the nodes that ran a sub-phase of a `node_sweep` job, and is None for a phase every node ran. In a neighbor job, `role` says which ranks the phase reduced and `pass_`, `pass` in JSON, which pass it belongs to, and `neighbor_effect` is set on the victim's `contended` phase. All three are None outside a neighbor job. `server_observed_bytes` is never written by PRISM. An operator fills it from the storage backend's counters, as docs/timing-protocol.md describes. `throughput_steady_gap` names why `throughput_steady_bps` is None, and is None when it is not and in a record written before PRISM recorded it. `slow_ops`, `errno_counts`, `intervals`, and `ops_steady_per_s` are None for a phase an external tool timed and in a record written before PRISM recorded them. The intervals' `ops`, `bytes`, and `errors` sum to the phase's `ops`, `bytes`, and `errno_counts`, or validation fails. `node_counters` holds one `NodeCounters` per node whose local rank 0 ran the phase, read around it as `client` is, None on a neighbor phase and in a record written before PRISM recorded it. `mount_state` holds one `MountState` per node and mount, read with `client`, None where `client` is and in a record written before PRISM recorded it. `wire_per_op` is the `rpc_ops` of the `client` entries, summed over nodes, over `ops`. It is None when an entry has no `rpc_ops`, as off NFS, at 0 ops, and where `client` is None. It is also None on a lead with co-phases and on a `contended` pass, whose counters hold the RPCs of the co-phases' ops or of the neighbor, and in a record written before PRISM recorded it. `window` names the lead phase whose window a co-phase shares, and is None for a phase with a window of its own. A co-phase's `cache`, `client`, `node_counters`, and `mount_state` are None, since they belong to its lead, and its `exhausted_ranks` is its lead's, since the lead's loop runs its ops. `scans` holds the paced scans of a `metadata.list` phase with `scan_rate`, and is None on every other phase. `revisit` holds the revisit schedule of a phase whose scenario keeps one, and is None on every other phase and in a record written before PRISM recorded it. `child` holds the child processes of a phase whose ops start them, and is None on every other phase and in a record written before PRISM recorded it. `hazards` holds the phase's unpromised outcomes that its scenario counted (docs/metrics.md, "Unpromised hazards"), and is None for a phase whose scenario counts none and in a record written before PRISM counted them. `copy_offload` judges a phase whose copies used `copy_file_range` on NFS, and is None on every other phase and in a record written before PRISM recorded it. `per_rank` holds one entry for each of the phase's `world_size` ranks, no rank twice, and `world_size` is at least 1, or validation fails. `name` has a character other than white space, and every rank's `duration_ns` is above 0, as every phase PRISM times has, or validation fails. When PRISM loads a `fio.job` record from before scenario version 9, it sets each `fio_histogram` percentile equal to the key of fio's open top bin to the bin's lower edge, and from before version 8 it sets each phase's and direction's `ops` to its `latency.n`, with `ops_per_s` counted over it and a stored `wire_per_op` rescaled to it, so a report shows these numbers in place of the stored ones. docs/metrics.md defines each field. |
| `phases[].bytes` | `integer` |  |
| `phases[].bytes_per_s` | `array of integer` |  |
| `phases[].cache` | `CacheInfo \| null` | The page-cache state before one phase: the policy asked for, how the cache was dropped, and the percent of the target's bytes whose pages are resident, estimated over `sample_files` files, a seeded sample of up to 4,096 of the files prepared, drawn in proportion to their bytes, that holds every file of at least 1/4,096 of their bytes. `residency_before_pct` and `sample_files` are None when the residency cannot be observed, and then `residency_unknown` says why. `first_pass_ns` is how long the first fadvise pass of a `cold` preparation took, and `cold_after_ns` how long after its first fadvise its retries ended, both None for other policies. `sample_files` and `first_pass_ns` are None in a record written before PRISM recorded them. Each node measures its own residency. The block comes from the first node, in rank order, that measured a file, or from the first node when all measured no file. A node whose `sample_files` is None counts as one that measured a file. `residency_min_pct` and `residency_max_pct` are the lowest and highest over the nodes that measured a file, or every node when all measured no file, so an `as-is` phase whose files are warm on one node and cold on the others shows it. Both are None when any of those nodes has unknown residency, and in a record written before PRISM recorded them. `missing` counts paths that cache preparation found missing, once per path, node, and role. It is 0 when none are missing and None in a record written before PRISM counted them. When the `cold` sync's `stat` finds a named file's directory missing, preparation counts the directory once and skips its named files. `as-is` and `warm` count each of those files. `missing_first` is the first missing-path fault in node rank order, with each node's walk before its shares in rank order. It is None when no missing path was recorded. |
| `phases[].cache.cold_after_ns` | `integer \| null` |  |
| `phases[].cache.drop_method` | `"fadvise" \| "hook" \| "none"` |  |
| `phases[].cache.first_pass_ns` | `integer \| null` |  |
| `phases[].cache.missing` | `integer \| null` |  |
| `phases[].cache.missing_first` | `string \| null` |  |
| `phases[].cache.policy` | `"cold" \| "warm" \| "as-is"` |  |
| `phases[].cache.residency_before_pct` | `number \| null` |  |
| `phases[].cache.residency_max_pct` | `number \| null` |  |
| `phases[].cache.residency_min_pct` | `number \| null` |  |
| `phases[].cache.residency_unknown` | `string \| null` |  |
| `phases[].cache.sample_files` | `integer \| null` |  |
| `phases[].child` | `ChildRecord \| null` | The child processes that the ops of one phase started, on one rank, which the scenario keeps with `RunContext.keep_child`, or summed over the ranks that ran the phase. `exit_codes` counts the children by exit code, or by `signal <n>` for one a signal ended. `io` is None when a rank could not tell its children's IO, and `io_unknown` then says why. `groups_live` counts the children whose process group was still live when the wait for the group ended. It is None when a child had no such wait, and in a record written before PRISM recorded it. docs/metrics.md defines each field. |
| `phases[].child.children` | `integer` |  |
| `phases[].child.exit_codes` | `object of integer` |  |
| `phases[].child.groups_live` | `integer \| null` |  |
| `phases[].child.involuntary_switches` | `integer` |  |
| `phases[].child.io` | `ChildIo \| null` | The `/proc/self/io` counters of the child processes of one phase: the rise of each counter of a rank's process between its readings around the phase, less the rank's own reads and writes. docs/metrics.md defines each field. |
| `phases[].child.io.cancelled_write_bytes` | `integer` |  |
| `phases[].child.io.rchar` | `integer` |  |
| `phases[].child.io.read_bytes` | `integer` |  |
| `phases[].child.io.syscr` | `integer` |  |
| `phases[].child.io.syscw` | `integer` |  |
| `phases[].child.io.wchar` | `integer` |  |
| `phases[].child.io.write_bytes` | `integer` |  |
| `phases[].child.io_unknown` | `string \| null` |  |
| `phases[].child.system_us` | `integer` |  |
| `phases[].child.user_us` | `integer` |  |
| `phases[].child.voluntary_switches` | `integer` |  |
| `phases[].client` | `array of ClientCounters \| null` |  |
| `phases[].client[].calls` | `object of NfsCalls \| null` | One NFS op's calls on one node and mount over one phase, from the op's line in `/proc/self/mountstats`: the calls that completed, the bytes they sent and received, their round trip and execute times summed in ns, and the calls that ended in an error. The kernel counts the times in whole ms (net/sunrpc/stats.c), so each sum is a multiple of 10**6. |
| `phases[].client[].calls.<key>.bytes_recv` | `integer` |  |
| `phases[].client[].calls.<key>.bytes_sent` | `integer` |  |
| `phases[].client[].calls.<key>.errors` | `integer` |  |
| `phases[].client[].calls.<key>.execute_sum_ns` | `integer` |  |
| `phases[].client[].calls.<key>.ops` | `integer` |  |
| `phases[].client[].calls.<key>.rtt_sum_ns` | `integer` |  |
| `phases[].client[].exe_mean_ns` | `number \| null` |  |
| `phases[].client[].interval_ns` | `integer \| null` |  |
| `phases[].client[].ldlm` | `object of LdlmNamespace \| null` | One Lustre client lock namespace after a phase, from its directory under `/sys/fs/lustre/ldlm/namespaces`: `lock_count`, the locks the client held, `lru_size`, the most it keeps unused, 0 when the client sizes its LRU itself, `lock_unused_count`, the unused locks in its LRU, and `lru_max_age_ns`, the age at which the client cancels an unused lock, each None when its file is unreadable and the last two also in a record written before PRISM recorded them (lustre/ldlm/ldlm_resource.c). |
| `phases[].client[].ldlm.<key>.lock_count` | `integer \| null` |  |
| `phases[].client[].ldlm.<key>.lock_unused_count` | `integer \| null` |  |
| `phases[].client[].ldlm.<key>.lru_max_age_ns` | `integer \| null` |  |
| `phases[].client[].ldlm.<key>.lru_size` | `integer \| null` |  |
| `phases[].client[].llite` | `object of LliteCount \| null` | One counter of a Lustre client's llite stats over one phase: `samples`, the events it counted, and the sum of their sizes as `bytes` for a counter in bytes, or of their times as `time_ns` for a counter in usecs, else None. |
| `phases[].client[].llite.<key>.bytes` | `integer \| null` |  |
| `phases[].client[].llite.<key>.samples` | `integer` |  |
| `phases[].client[].llite.<key>.time_ns` | `integer \| null` |  |
| `phases[].client[].llite_unreadable` | `string \| null` |  |
| `phases[].client[].mdc_max_rpcs_in_flight` | `object of integer \| null \| null` |  |
| `phases[].client[].node` | `integer` |  |
| `phases[].client[].op_class` | `"data" \| "metadata" \| null` |  |
| `phases[].client[].per_call` | `object of NfsPerCall \| null` | One directory-listing op's `NfsCalls` per call, on one node and mount over one paced scan phase of `metadata.list`: its calls per second of the `interval_ns` of its `ClientCounters`, the two client readings that counted them, which hold more than the phase window, the entries the node's ranks listed over its calls, and its reply bytes, round trip, and execute time over its calls. |
| `phases[].client[].per_call.<key>.bytes_recv_per_call` | `number` |  |
| `phases[].client[].per_call.<key>.calls_per_s` | `number` |  |
| `phases[].client[].per_call.<key>.entries_per_call` | `number` |  |
| `phases[].client[].per_call.<key>.execute_per_call_ns` | `number` |  |
| `phases[].client[].per_call.<key>.rtt_per_call_ns` | `number` |  |
| `phases[].client[].queue_mean_ns` | `number \| null` |  |
| `phases[].client[].rpc_depth_mean` | `number \| null` |  |
| `phases[].client[].rpc_ops` | `integer \| null` |  |
| `phases[].client[].rpc_retrans` | `integer \| null` |  |
| `phases[].client[].rtt_mean_ns` | `number \| null` |  |
| `phases[].client[].target` | `integer \| null` |  |
| `phases[].concurrency_ratio` | `number` |  |
| `phases[].copy_offload` | `CopyOffload \| null` | Whether the NFS server did the `copy_file_range` copies of one phase itself, judged from the `client` counters of the phase's nodes on NFS. `copy_calls` counts the `COPY` calls that ended without an error, `copy_errors` the ones that ended in one, and `write_bytes` the bytes the `WRITE` calls sent, each summed over the nodes whose `data` entry holds `calls`. `client_share` is `write_bytes` over the phase's `bytes`, the payload copied, None at 0 bytes and when a node that copied bytes has no such entry: near 0 when the server copied, and about 1 when the client copied the bytes itself. `fallback_nodes` lists, in order, each node that copied bytes with no `COPY` call that ended without an error, or whose `WRITE` bytes passed `OFFLOAD_CLIENT_SHARE` of its ranks' bytes, and `offloaded` is true when it is empty, every node that copied bytes has such an entry, and `copy_calls` is above 0. A node whose per-op counters fell between the readings, as after a remount, has none, and nothing then shows that the server copied its bytes. `WRITE` alone counts, since a copy from a cached source reads nothing and an op may read the files it copied. A phase that was not offloaded gets the caveat `copy not offloaded`. The caveat alone does not fail the run. |
| `phases[].copy_offload.client_share` | `number \| null` |  |
| `phases[].copy_offload.copy_calls` | `integer` |  |
| `phases[].copy_offload.copy_errors` | `integer` |  |
| `phases[].copy_offload.fallback_nodes` | `array of integer` |  |
| `phases[].copy_offload.offloaded` | `boolean` |  |
| `phases[].copy_offload.write_bytes` | `integer` |  |
| `phases[].directions` | `object of DirectionRecord \| null` | `stats.DirectionResult` as a record field: one IO direction of a fio phase. |
| `phases[].directions.<key>.bytes` | `integer` |  |
| `phases[].directions.<key>.latency` | `LatencyRecord` | `stats.LatencySummary` as a record field. `histogram` is None in a record written before PRISM recorded it, and its counts sum to `n`, or validation fails. `open_from_ns` is fio's open top bin edge when it holds samples. Percentiles at or above it are lower bounds. |
| `phases[].directions.<key>.latency.histogram` | `HistogramRecord \| null` | `stats.LatencyHistogram` as a record field: op latencies counted per bucket of `scheme`. `counts` maps each bucket index that holds a latency to its count, in bucket order, as a JSON object with the index as its key. Under `log2-linear-32`, latency v ns falls in bucket v when v < 64. From 64 up, with s = bit_length(v) - 6, it falls in bucket 32 * s + (v >> s), and bucket b holds the integers from m << s to ((m + 1) << s) - 1, where s = b // 32 - 1 and m = b - 32 * s. Histograms of one scheme pool by summing counts. |
| `phases[].directions.<key>.latency.histogram.counts` | `object of integer` |  |
| `phases[].directions.<key>.latency.histogram.scheme` | `"log2-linear-32"` |  |
| `phases[].directions.<key>.latency.max_ns` | `integer \| null` |  |
| `phases[].directions.<key>.latency.mean_ns` | `number \| null` |  |
| `phases[].directions.<key>.latency.method` | `"exact" \| "log_histogram" \| "fio_histogram"` |  |
| `phases[].directions.<key>.latency.min_ns` | `integer \| null` |  |
| `phases[].directions.<key>.latency.n` | `integer` |  |
| `phases[].directions.<key>.latency.open_from_ns` | `integer \| null` |  |
| `phases[].directions.<key>.latency.p50_ns` | `integer \| null` |  |
| `phases[].directions.<key>.latency.p90_ns` | `integer \| null` |  |
| `phases[].directions.<key>.latency.p999_ns` | `integer \| null` |  |
| `phases[].directions.<key>.latency.p99_ns` | `integer \| null` |  |
| `phases[].directions.<key>.latency.relative_error` | `number` |  |
| `phases[].directions.<key>.ops` | `integer` |  |
| `phases[].directions.<key>.ops_per_s` | `number` |  |
| `phases[].directions.<key>.throughput_bps` | `number` |  |
| `phases[].errno_counts` | `object of integer \| null` |  |
| `phases[].exhausted_ranks` | `integer \| null` |  |
| `phases[].first_op_offset_max_ns` | `integer \| null` |  |
| `phases[].hazards` | `PhaseHazards \| null` | The outcomes of one measured phase that its mount does not promise to prevent. Each block is None in a phase that cannot show it. |
| `phases[].hazards.append` | `AppendOutcome \| null` | What rank 0 found when it read back a log that every writer of a phase appended whole records to. `witness` maps each nonzero count among `lost`, `torn`, `duplicated`, `out_of_order`, and `foreign` to its first example. docs/metrics.md defines each field. |
| `phases[].hazards.append.appended` | `integer` |  |
| `phases[].hazards.append.by_node` | `array of AppendNode` | Counts for the writers of one node. The tally excludes foreign chunks. |
| `phases[].hazards.append.by_node[].appended` | `integer` |  |
| `phases[].hazards.append.by_node[].duplicated` | `integer` |  |
| `phases[].hazards.append.by_node[].lost` | `integer` |  |
| `phases[].hazards.append.by_node[].lost_share` | `number \| null` |  |
| `phases[].hazards.append.by_node[].node` | `integer` |  |
| `phases[].hazards.append.by_node[].out_of_order` | `integer` |  |
| `phases[].hazards.append.by_node[].torn` | `integer` |  |
| `phases[].hazards.append.by_node[].writers` | `integer` |  |
| `phases[].hazards.append.duplicated` | `integer` |  |
| `phases[].hazards.append.foreign` | `integer` |  |
| `phases[].hazards.append.lost` | `integer` |  |
| `phases[].hazards.append.lost_share` | `number \| null` |  |
| `phases[].hazards.append.out_of_order` | `integer` |  |
| `phases[].hazards.append.torn` | `integer` |  |
| `phases[].hazards.append.witness` | `object of string` |  |
| `phases[].hazards.append.writers` | `integer` |  |
| `phases[].hazards.leftovers` | `Leftovers \| null` | What the removals of a phase could not remove at once. `witness` names the first leftover, and is None when every count is 0. docs/metrics.md defines each field. |
| `phases[].hazards.leftovers.enotempty` | `integer` |  |
| `phases[].hazards.leftovers.fallbacks` | `integer` |  |
| `phases[].hazards.leftovers.retries` | `integer` |  |
| `phases[].hazards.leftovers.silly_renamed` | `integer` |  |
| `phases[].hazards.leftovers.witness` | `string \| null` |  |
| `phases[].hazards.lock_wait` | `LockWait \| null` | The waits for one lock, or one kind of lock, in a phase, pooled over every contender, and the holds that followed them. `witness` describes the longest wait, and is None with no acquisition. docs/metrics.md defines each field. |
| `phases[].hazards.lock_wait.acquisitions` | `integer` |  |
| `phases[].hazards.lock_wait.contenders` | `integer` |  |
| `phases[].hazards.lock_wait.hold_max_ns` | `integer` |  |
| `phases[].hazards.lock_wait.hold_p50_ns` | `integer \| null` |  |
| `phases[].hazards.lock_wait.hold_p99_ns` | `integer \| null` |  |
| `phases[].hazards.lock_wait.jain_fairness` | `number \| null` |  |
| `phases[].hazards.lock_wait.lock` | `string` |  |
| `phases[].hazards.lock_wait.starved` | `integer` |  |
| `phases[].hazards.lock_wait.wait_max_ns` | `integer` |  |
| `phases[].hazards.lock_wait.wait_p50_ns` | `integer \| null` |  |
| `phases[].hazards.lock_wait.wait_p999_ns` | `integer \| null` |  |
| `phases[].hazards.lock_wait.wait_p99_ns` | `integer \| null` |  |
| `phases[].hazards.lock_wait.wait_share` | `number \| null` |  |
| `phases[].hazards.lock_wait.waits_over_10s` | `integer` |  |
| `phases[].hazards.lock_wait.waits_over_1s` | `integer` |  |
| `phases[].hazards.lock_wait.witness` | `string \| null` |  |
| `phases[].hazards.segments` | `SegmentOutcome \| null` | What the writers and consumers of one `swarm.eventlog` window met: the seals, when consumers first read each seal's manifest line, an upper bound on each seal's delay to that read, and the counts of manifest lines, segment reads, and tail reads that went wrong. `delay_censored` names the delay quantiles whose rank fell among seals first read after the window or never. `unbounded` is None in records of builds that did not count it. docs/metrics.md defines each field. |
| `phases[].hazards.segments.bad_lines` | `integer` |  |
| `phases[].hazards.segments.censored` | `integer` |  |
| `phases[].hazards.segments.clock_err_max_ns` | `integer` |  |
| `phases[].hazards.segments.dangling_lines` | `integer` |  |
| `phases[].hazards.segments.dangling_unresolved` | `integer` |  |
| `phases[].hazards.segments.delay_censored` | `array of string` |  |
| `phases[].hazards.segments.delay_max_ns` | `integer \| null` |  |
| `phases[].hazards.segments.delay_p50_ns` | `integer \| null` |  |
| `phases[].hazards.segments.delay_p99_ns` | `integer \| null` |  |
| `phases[].hazards.segments.duplicated_lines` | `integer` |  |
| `phases[].hazards.segments.estale` | `integer` |  |
| `phases[].hazards.segments.mismatched_reads` | `integer` |  |
| `phases[].hazards.segments.rename_replays` | `integer` |  |
| `phases[].hazards.segments.seals` | `integer` |  |
| `phases[].hazards.segments.seen_in_window` | `integer` |  |
| `phases[].hazards.segments.short_reads` | `integer` |  |
| `phases[].hazards.segments.tail_mismatched_reads` | `integer \| null` |  |
| `phases[].hazards.segments.tail_zero_filled_reads` | `integer \| null` |  |
| `phases[].hazards.segments.torn_tails` | `integer` |  |
| `phases[].hazards.segments.unbounded` | `integer \| null` |  |
| `phases[].hazards.segments.unseen` | `integer` |  |
| `phases[].hazards.segments.writer_defects` | `integer` |  |
| `phases[].hazards.segments.zero_filled_reads` | `integer` |  |
| `phases[].hazards.sqlite` | `SqliteOutcome \| null` | What the sessions and readers of one `swarm.sqlite` phase met on their databases: the transactions that started over after `database is locked`, the readers' read transactions, and the size of the write-ahead log. docs/metrics.md defines each field. |
| `phases[].hazards.sqlite.busy_retries` | `integer` |  |
| `phases[].hazards.sqlite.read_max_ns` | `integer \| null` |  |
| `phases[].hazards.sqlite.read_p50_ns` | `integer \| null` |  |
| `phases[].hazards.sqlite.read_p99_ns` | `integer \| null` |  |
| `phases[].hazards.sqlite.reader_busy_retries` | `integer` |  |
| `phases[].hazards.sqlite.readers` | `integer` |  |
| `phases[].hazards.sqlite.reads` | `integer` |  |
| `phases[].hazards.sqlite.wal_bytes_max` | `integer \| null` |  |
| `phases[].hazards.sqlite.writers` | `integer` |  |
| `phases[].hazards.stale_read` | `StaleRead \| null` | The polls of one phase whose readers wait to see what another rank published, pooled over the readers. `method` names how a reader looks, such as `stat`, `delay_censored` names the delay quantiles that fell among timed-out polls, and `witness` describes the first poll whose first try was stale. docs/metrics.md defines each field. |
| `phases[].hazards.stale_read.delay_censored` | `array of string` |  |
| `phases[].hazards.stale_read.delay_max_ns` | `integer \| null` |  |
| `phases[].hazards.stale_read.delay_p50_ns` | `integer \| null` |  |
| `phases[].hazards.stale_read.delay_p99_ns` | `integer \| null` |  |
| `phases[].hazards.stale_read.first_try_stale` | `integer` |  |
| `phases[].hazards.stale_read.first_try_stale_share` | `number \| null` |  |
| `phases[].hazards.stale_read.lost_wakeups` | `integer \| null` |  |
| `phases[].hazards.stale_read.method` | `string` |  |
| `phases[].hazards.stale_read.missed_by_p99_ns` | `integer \| null` |  |
| `phases[].hazards.stale_read.poller_spread` | `number \| null` |  |
| `phases[].hazards.stale_read.pollers` | `integer` |  |
| `phases[].hazards.stale_read.polls` | `integer` |  |
| `phases[].hazards.stale_read.timeouts` | `integer` |  |
| `phases[].hazards.stale_read.witness` | `string \| null` |  |
| `phases[].herd_ratio` | `number \| null` |  |
| `phases[].intervals` | `IntervalRecord \| null` | `stats.IntervalSeries` as a record field: the phase over time, in intervals of `width_ns` counted from each rank's `t0`, the last one ending at the phase's `wall_ns`. Each list holds one entry per interval, and `errors` holds one such list per errno name that an op raised, or validation fails. docs/metrics.md defines each field. |
| `phases[].intervals.bytes` | `array of integer` |  |
| `phases[].intervals.errors` | `object of array of integer` |  |
| `phases[].intervals.latency_p50_ns` | `array of integer \| null` |  |
| `phases[].intervals.latency_p99_ns` | `array of integer \| null` |  |
| `phases[].intervals.ops` | `array of integer` |  |
| `phases[].intervals.width_ns` | `integer` |  |
| `phases[].kind` | `SpanKind` | Whether a phase warms the target up or is measured. |
| `phases[].latency` | `LatencyRecord` | `stats.LatencySummary` as a record field. `histogram` is None in a record written before PRISM recorded it, and its counts sum to `n`, or validation fails. `open_from_ns` is fio's open top bin edge when it holds samples. Percentiles at or above it are lower bounds. |
| `phases[].latency.histogram` | `HistogramRecord \| null` | `stats.LatencyHistogram` as a record field: op latencies counted per bucket of `scheme`. `counts` maps each bucket index that holds a latency to its count, in bucket order, as a JSON object with the index as its key. Under `log2-linear-32`, latency v ns falls in bucket v when v < 64. From 64 up, with s = bit_length(v) - 6, it falls in bucket 32 * s + (v >> s), and bucket b holds the integers from m << s to ((m + 1) << s) - 1, where s = b // 32 - 1 and m = b - 32 * s. Histograms of one scheme pool by summing counts. |
| `phases[].latency.histogram.counts` | `object of integer` |  |
| `phases[].latency.histogram.scheme` | `"log2-linear-32"` |  |
| `phases[].latency.max_ns` | `integer \| null` |  |
| `phases[].latency.mean_ns` | `number \| null` |  |
| `phases[].latency.method` | `"exact" \| "log_histogram" \| "fio_histogram"` |  |
| `phases[].latency.min_ns` | `integer \| null` |  |
| `phases[].latency.n` | `integer` |  |
| `phases[].latency.open_from_ns` | `integer \| null` |  |
| `phases[].latency.p50_ns` | `integer \| null` |  |
| `phases[].latency.p90_ns` | `integer \| null` |  |
| `phases[].latency.p999_ns` | `integer \| null` |  |
| `phases[].latency.p99_ns` | `integer \| null` |  |
| `phases[].latency.relative_error` | `number` |  |
| `phases[].logical_bytes` | `integer \| null` |  |
| `phases[].mount_state` | `array of MountState \| null` |  |
| `phases[].mount_state[].events` | `object of integer \| null` |  |
| `phases[].mount_state[].node` | `integer` |  |
| `phases[].mount_state[].osc` | `object of OscState \| null` | One Lustre object storage client of a mount at the readings before and after a phase: `grant_bytes_*`, its `cur_grant_bytes`, the space its object storage target granted it for cached writes, and `avail_bytes_*`, the target's `kbytesavail` in bytes, its free space as the client last saw it, each None when its file is unreadable. |
| `phases[].mount_state[].osc.<key>.avail_bytes_after` | `integer \| null` |  |
| `phases[].mount_state[].osc.<key>.avail_bytes_before` | `integer \| null` |  |
| `phases[].mount_state[].osc.<key>.grant_bytes_after` | `integer \| null` |  |
| `phases[].mount_state[].osc.<key>.grant_bytes_before` | `integer \| null` |  |
| `phases[].mount_state[].state_calls` | `object of NfsCalls \| null` | One NFS op's calls on one node and mount over one phase, from the op's line in `/proc/self/mountstats`: the calls that completed, the bytes they sent and received, their round trip and execute times summed in ns, and the calls that ended in an error. The kernel counts the times in whole ms (net/sunrpc/stats.c), so each sum is a multiple of 10**6. |
| `phases[].mount_state[].state_calls.<key>.bytes_recv` | `integer` |  |
| `phases[].mount_state[].state_calls.<key>.bytes_sent` | `integer` |  |
| `phases[].mount_state[].state_calls.<key>.errors` | `integer` |  |
| `phases[].mount_state[].state_calls.<key>.execute_sum_ns` | `integer` |  |
| `phases[].mount_state[].state_calls.<key>.ops` | `integer` |  |
| `phases[].mount_state[].state_calls.<key>.rtt_sum_ns` | `integer` |  |
| `phases[].mount_state[].statfs_after` | `Statfs \| null` | The statvfs(3) of a target: its inodes, `f_files`, its free inodes, `f_ffree`, the bytes an unprivileged process may still write, `f_bavail` times `f_frsize`, and its size, `f_blocks` times `f_frsize`. |
| `phases[].mount_state[].statfs_after.avail_bytes` | `integer` |  |
| `phases[].mount_state[].statfs_after.inodes_free` | `integer` |  |
| `phases[].mount_state[].statfs_after.inodes_total` | `integer` |  |
| `phases[].mount_state[].statfs_after.total_bytes` | `integer` |  |
| `phases[].mount_state[].statfs_before` | `Statfs \| null` | The statvfs(3) of a target: its inodes, `f_files`, its free inodes, `f_ffree`, the bytes an unprivileged process may still write, `f_bavail` times `f_frsize`, and its size, `f_blocks` times `f_frsize`. |
| `phases[].mount_state[].statfs_before.avail_bytes` | `integer` |  |
| `phases[].mount_state[].statfs_before.inodes_free` | `integer` |  |
| `phases[].mount_state[].statfs_before.inodes_total` | `integer` |  |
| `phases[].mount_state[].statfs_before.total_bytes` | `integer` |  |
| `phases[].mount_state[].target` | `integer \| null` |  |
| `phases[].mount_state[].transports` | `array of TransportDelta \| null` |  |
| `phases[].mount_state[].transports[].backlog_mean` | `number \| null` |  |
| `phases[].mount_state[].transports[].bad_xids` | `integer \| null` |  |
| `phases[].mount_state[].transports[].connects` | `integer \| null` |  |
| `phases[].mount_state[].transports[].max_slots` | `integer \| null` |  |
| `phases[].mount_state[].transports[].pending_mean` | `number \| null` |  |
| `phases[].mount_state[].transports[].proto` | `string` |  |
| `phases[].mount_state[].transports[].recvs` | `integer \| null` |  |
| `phases[].mount_state[].transports[].sending_mean` | `number \| null` |  |
| `phases[].mount_state[].transports[].sends` | `integer \| null` |  |
| `phases[].mount_state[].transports[].slots_mean` | `number \| null` |  |
| `phases[].mount_state[].unread` | `object of string` |  |
| `phases[].name` | `string` |  |
| `phases[].neighbor_effect` | `NeighborEffect \| null` | What a neighbor did to the victim, on the victim's `contended` phase. `covered` says the neighbor ran through the victim's whole window. The ratios compare the victim's `contended` and `quiet_post` phases with `quiet_pre`, and `neighbor_bps` is the neighbor phase's throughput. docs/metrics.md defines each field. |
| `phases[].neighbor_effect.baseline_drift` | `number` |  |
| `phases[].neighbor_effect.covered` | `boolean` |  |
| `phases[].neighbor_effect.neighbor_bps` | `number` |  |
| `phases[].neighbor_effect.qos_cap_ratio` | `number \| null` |  |
| `phases[].neighbor_effect.slowdown_p99` | `number \| null` |  |
| `phases[].neighbor_effect.throughput_retained` | `number` |  |
| `phases[].node_counters` | `array of NodeCounters \| null` |  |
| `phases[].node_counters[].cpu_busy_pct` | `number \| null` |  |
| `phases[].node_counters[].cpu_some_us` | `integer \| null` |  |
| `phases[].node_counters[].delegreturns` | `integer \| null` |  |
| `phases[].node_counters[].dentries_after` | `DentryState \| null` | The node's dentry cache, from `/proc/sys/fs/dentry-state`: the dentries the kernel holds, those that no process uses, and the negative ones, which cache a name that does not exist. |
| `phases[].node_counters[].dentries_after.dentries` | `integer` |  |
| `phases[].node_counters[].dentries_after.dentries_negative` | `integer` |  |
| `phases[].node_counters[].dentries_after.dentries_unused` | `integer` |  |
| `phases[].node_counters[].dentries_before` | `DentryState \| null` | The node's dentry cache, from `/proc/sys/fs/dentry-state`: the dentries the kernel holds, those that no process uses, and the negative ones, which cache a name that does not exist. |
| `phases[].node_counters[].dentries_before.dentries` | `integer` |  |
| `phases[].node_counters[].dentries_before.dentries_negative` | `integer` |  |
| `phases[].node_counters[].dentries_before.dentries_unused` | `integer` |  |
| `phases[].node_counters[].interval_ns` | `integer \| null` |  |
| `phases[].node_counters[].mem_used_bytes` | `integer \| null` |  |
| `phases[].node_counters[].memory_cgroup` | `CgroupMemory \| null` | The cgroup v2 memory controller of the node reader over one phase: `cgroup`, its `0::` line of `/proc/self/cgroup`, `cgroup_ns_root`, whether the cgroup mount shows the top of a cgroup namespace, `memory.max` after the phase, None for `max`, `memory.current` before and after, `memory.peak` after, None on a kernel without it, and the rise of each `memory.events` key. |
| `phases[].node_counters[].memory_cgroup.cgroup` | `string` |  |
| `phases[].node_counters[].memory_cgroup.cgroup_ns_root` | `boolean` |  |
| `phases[].node_counters[].memory_cgroup.memory_current_after_bytes` | `integer` |  |
| `phases[].node_counters[].memory_cgroup.memory_current_before_bytes` | `integer` |  |
| `phases[].node_counters[].memory_cgroup.memory_events` | `object of integer` |  |
| `phases[].node_counters[].memory_cgroup.memory_max_bytes` | `integer \| null` |  |
| `phases[].node_counters[].memory_cgroup.memory_peak_bytes` | `integer \| null` |  |
| `phases[].node_counters[].net` | `object of NicBytes \| null` | The bytes one network interface received and sent, from `/proc/net/dev`. |
| `phases[].node_counters[].net.<key>.rx_bytes` | `integer` |  |
| `phases[].node_counters[].net.<key>.tx_bytes` | `integer` |  |
| `phases[].node_counters[].netns` | `string \| null` |  |
| `phases[].node_counters[].netns_host` | `boolean \| null` |  |
| `phases[].node_counters[].node` | `integer` |  |
| `phases[].node_counters[].unread` | `object of string` |  |
| `phases[].onset_latency` | `LatencyRecord` | `stats.LatencySummary` as a record field. `histogram` is None in a record written before PRISM recorded it, and its counts sum to `n`, or validation fails. `open_from_ns` is fio's open top bin edge when it holds samples. Percentiles at or above it are lower bounds. |
| `phases[].onset_latency.histogram` | `HistogramRecord \| null` | `stats.LatencyHistogram` as a record field: op latencies counted per bucket of `scheme`. `counts` maps each bucket index that holds a latency to its count, in bucket order, as a JSON object with the index as its key. Under `log2-linear-32`, latency v ns falls in bucket v when v < 64. From 64 up, with s = bit_length(v) - 6, it falls in bucket 32 * s + (v >> s), and bucket b holds the integers from m << s to ((m + 1) << s) - 1, where s = b // 32 - 1 and m = b - 32 * s. Histograms of one scheme pool by summing counts. |
| `phases[].onset_latency.histogram.counts` | `object of integer` |  |
| `phases[].onset_latency.histogram.scheme` | `"log2-linear-32"` |  |
| `phases[].onset_latency.max_ns` | `integer \| null` |  |
| `phases[].onset_latency.mean_ns` | `number \| null` |  |
| `phases[].onset_latency.method` | `"exact" \| "log_histogram" \| "fio_histogram"` |  |
| `phases[].onset_latency.min_ns` | `integer \| null` |  |
| `phases[].onset_latency.n` | `integer` |  |
| `phases[].onset_latency.open_from_ns` | `integer \| null` |  |
| `phases[].onset_latency.p50_ns` | `integer \| null` |  |
| `phases[].onset_latency.p90_ns` | `integer \| null` |  |
| `phases[].onset_latency.p999_ns` | `integer \| null` |  |
| `phases[].onset_latency.p99_ns` | `integer \| null` |  |
| `phases[].onset_latency.relative_error` | `number` |  |
| `phases[].ops` | `integer` |  |
| `phases[].ops_per_s` | `number` |  |
| `phases[].ops_steady_per_s` | `number \| null` |  |
| `phases[].pass` | `"quiet_pre" \| "contended" \| "quiet_post" \| null` |  |
| `phases[].per_rank` | `array of PerRankRecord` | One rank's share of a phase: its own duration, bytes, and ops, for a fio phase its start and exit lags, its `node_rank` as `node`, and as `target` the index of its target in `RunRecord.targets`, None for a one-target job. |
| `phases[].per_rank[].bytes` | `integer` |  |
| `phases[].per_rank[].duration_ns` | `integer` |  |
| `phases[].per_rank[].exit_lag_ns` | `integer \| null` |  |
| `phases[].per_rank[].node` | `integer` |  |
| `phases[].per_rank[].ops` | `integer` |  |
| `phases[].per_rank[].rank` | `integer` |  |
| `phases[].per_rank[].start_lag_ns` | `integer \| null` |  |
| `phases[].per_rank[].target` | `integer \| null` |  |
| `phases[].revisit` | `RevisitRecord \| null` | The revisit schedule of one phase, reduced over the ranks that ran it. `response` covers the `done` stats only. docs/metrics.md defines each field. |
| `phases[].revisit.bridge_ns` | `integer \| null` |  |
| `phases[].revisit.done` | `integer` |  |
| `phases[].revisit.due` | `integer` |  |
| `phases[].revisit.interval_s` | `number` |  |
| `phases[].revisit.late` | `integer` |  |
| `phases[].revisit.response` | `ScanLatency` | The nearest-rank p50, p90, and p99 of one time of each paced scan or stat that the ranks of a phase started, in ns, each None under the sample floor of `stats.nearest_rank`. A due scan or stat that no rank started has no time and is left out. |
| `phases[].revisit.response.p50_ns` | `integer \| null` |  |
| `phases[].revisit.response.p90_ns` | `integer \| null` |  |
| `phases[].revisit.response.p99_ns` | `integer \| null` |  |
| `phases[].revisit.rounds` | `integer` |  |
| `phases[].role` | `"victim" \| "neighbor" \| null` |  |
| `phases[].scans` | `ScanRecord \| null` | The paced directory scans of one `metadata.list` phase, reduced over the ranks that ran it. `response` and `per_entry` cover the `done` scans only, so when `done` is below `due`, `response` can be lower or higher than it would be over every due scan. docs/metrics.md defines each field. |
| `phases[].scans.done` | `integer` |  |
| `phases[].scans.due` | `integer` |  |
| `phases[].scans.entries` | `integer` |  |
| `phases[].scans.md_ops_per_s` | `number \| null` |  |
| `phases[].scans.per_entry` | `ScanLatency` | The nearest-rank p50, p90, and p99 of one time of each paced scan or stat that the ranks of a phase started, in ns, each None under the sample floor of `stats.nearest_rank`. A due scan or stat that no rank started has no time and is left out. |
| `phases[].scans.per_entry.p50_ns` | `integer \| null` |  |
| `phases[].scans.per_entry.p90_ns` | `integer \| null` |  |
| `phases[].scans.per_entry.p99_ns` | `integer \| null` |  |
| `phases[].scans.response` | `ScanLatency` | The nearest-rank p50, p90, and p99 of one time of each paced scan or stat that the ranks of a phase started, in ns, each None under the sample floor of `stats.nearest_rank`. A due scan or stat that no rank started has no time and is left out. |
| `phases[].scans.response.p50_ns` | `integer \| null` |  |
| `phases[].scans.response.p90_ns` | `integer \| null` |  |
| `phases[].scans.response.p99_ns` | `integer \| null` |  |
| `phases[].scans.scan_rate` | `number` |  |
| `phases[].scans.scans_per_s` | `number` |  |
| `phases[].server_observed_bytes` | `integer \| null` |  |
| `phases[].skew_bound_ns` | `integer` |  |
| `phases[].slow_ops` | `array of SlowOpRecord \| null` |  |
| `phases[].slow_ops[].errno` | `string \| null` |  |
| `phases[].slow_ops[].latency_ns` | `integer` |  |
| `phases[].slow_ops[].op_index` | `integer` |  |
| `phases[].slow_ops[].path` | `string \| null` |  |
| `phases[].slow_ops[].rank` | `integer` |  |
| `phases[].slow_ops[].started_at` | `string` |  |
| `phases[].start_spread_ns` | `integer` |  |
| `phases[].started_at` | `string` |  |
| `phases[].stonewall_ns` | `integer \| null` |  |
| `phases[].straggler_ratio` | `number` |  |
| `phases[].sweep_nodes` | `array of integer \| null` |  |
| `phases[].throughput_bps` | `number` |  |
| `phases[].throughput_bps_lower` | `number` |  |
| `phases[].throughput_peak_1s_bps` | `number \| null` |  |
| `phases[].throughput_steady_bps` | `number \| null` |  |
| `phases[].throughput_steady_gap` | `"the skew bound is over 10 ms" \| "a fio job clone has no placed start" \| "a rank's start is known only to over 10 ms" \| "the section's runtime is under 2 s" \| "the phase is under 2 s" \| "fio logged too few seconds" \| null` |  |
| `phases[].timing_quality` | `"good" \| "degraded"` |  |
| `phases[].wall_ns` | `integer` |  |
| `phases[].window` | `string \| null` |  |
| `phases[].wire_per_op` | `number \| null` |  |
| `phases[].world_size` | `integer` |  |
| `prepare_ns` | `integer \| null` | The most time any rank spent in the prepare stage, in ns, as docs/metrics.md defines it, over the ranks whose stage times rank 0 had collected when it wrote the record. Null when none of them started the stage, and in a record written before PRISM recorded it. |
| `ranks` | `RanksInfo` | How many ranks ran, on how many nodes, and which launcher started them. `nodes` holds the sorted distinct hostnames of the ranks, and `node_hosts[k]` the hostname of node `k`, so nodes that share a host repeat it. `node_hosts` is empty in a record written before PRISM recorded it. `node_names[k]` is the name the scheduler gives node `k`, `SLURMD_NODENAME` under Slurm, which can differ from its hostname, and `node_names` is empty when a node's environment names none, as under the `local` scheduler, or in a record written before PRISM recorded it. |
| `ranks.launcher` | `"local" \| "env" \| "torchrun" \| "slurm" \| "openmpi" \| "mpich" \| "pmix"` |  |
| `ranks.node_hosts` | `array of string` |  |
| `ranks.node_names` | `array of string` |  |
| `ranks.nodes` | `array of string` |  |
| `ranks.num_nodes` | `integer` |  |
| `ranks.ranks_per_node` | `integer` |  |
| `ranks.world_size` | `integer` |  |
| `run_id` | `string` |  |
| `scenario` | `string` |  |
| `scenario_version` | `integer \| null` |  |
| `schema_version` | `"prism.record/v1" \| "prism.record/v2"` |  |
| `semantics` | `array of SemanticsCheck` | One POSIX property judged over a run. `checked` counts the events the check judged, `violations` the ones that broke the property, `timed_out` the ones whose wait passed the scenario's timeout with nothing that broke the property, `faults` the storage errors, by syscall and errno as `stat ESTALE`, that the check's readers met and that it judged as no event, so `checked` leaves them out, and `example` describes the first violation, else the first timeout, or is None. `calls` counts the calls of the check's reads by syscall, and `misses` the calls among them that found no file, by `<syscall> ENOENT`, so `misses["stat ENOENT"]` over `calls["stat"]` is the miss rate of stat. Both are empty for a check that does not count its calls. Each count is at least 0, so counts summed over checks never cancel and a record with a negative count fails to load. When nothing counted the events that a check judged, as for violations that a phase recorded without counting its reads, `checked` holds only its violations and timeouts, so `violations` over `checked` is then no rate. The property held when `violations` and `timed_out` are 0 and `checked` is above 0. A check with all three at 0 judged no event, so it reads not checked. `promised` says whether the run promised the property, by the rule of docs/timing-protocol.md ("Findings"), and only a promised check with violations or timeouts fails the run. |
| `semantics[].calls` | `object of integer` |  |
| `semantics[].checked` | `integer` |  |
| `semantics[].example` | `string \| null` |  |
| `semantics[].faults` | `object of integer` |  |
| `semantics[].misses` | `object of integer` |  |
| `semantics[].promised` | `boolean` |  |
| `semantics[].property` | `"close_to_open" \| "rename_exclusive" \| "fcntl_exclusion" \| "flock_exclusion" \| "excl_create" \| "atomic_replace" \| "no_estale" \| "append_atomic" \| "visible_within_timeout" \| "inplace_atomic" \| "link_exclusive" \| "write_visible"` |  |
| `semantics[].timed_out` | `integer` |  |
| `semantics[].violations` | `integer` |  |
| `setup_ns` | `integer \| null` | The most time any rank spent in the setup stage, in ns, as docs/metrics.md defines it, over the ranks whose stage times rank 0 had collected when it wrote the record. Null when none of them started the stage, and in a record written before PRISM recorded it. |
| `side_files` | `array of SideFile \| null` | Every file rank 0 wrote beside the record, which `prism remote fetch` copies with it, empty when it wrote none, and null in a record written before PRISM recorded it. `path` is relative to the record's directory, and `sha256` is the hex sha256 of the file's bytes. A `path` other than one or two names joined by `/`, each 1 to 120 ASCII letters, digits, `.`, `_`, and `-` starting with a letter, digit, or `_`, fails validation. Kind `ranks` is `<run_id>.ranks.json.gz`, the gzip of the JSON document that "Ranks file" below describes. Kind `raw` is one rank's raw output of one phase, `<run_id>-<family>/r<rank>-<phase>.json`, where `<family>` is the scenario name before its first dot, such as fio's json+ document, or of the verify stage, `r<rank>-verify.json` in the same directory, which only a record whose verify passed holds. A failed record also holds the raw docs that the ranks kept in the phase that failed. If two raw outputs share a path, the record lists no raw side files. |
| `side_files[].kind` | `"ranks" \| "raw"` |  |
| `side_files[].path` | `string` |  |
| `side_files[].sha256` | `string` |  |
| `started_at` | `string` |  |
| `status` | `"ok" \| "failed" \| "skipped"` |  |
| `target` | `TargetInfo` | The filesystem under test. `path_template` is the `--target` text before `${VAR}` expansion and `path` the resolved path. `mount_source` and `mount_options` come from the target's mountinfo entry, with a valueless option mapped to `""`. On FUSE, `direct_io_supported` means the daemon accepted `O_DIRECT`, which bypasses only the client page cache. It is None, unknown, when the probe failed or did not run, as on a target that denies create. |
| `target.block_size` | `integer` |  |
| `target.direct_io_supported` | `boolean \| null` |  |
| `target.fs_type` | `string` |  |
| `target.mount_options` | `object of string` |  |
| `target.mount_source` | `string` |  |
| `target.path` | `string` |  |
| `target.path_template` | `string` |  |
| `target_list` | `array of string \| null` |  |
| `targets` | `array of TargetInfo \| null` |  |
| `targets[].block_size` | `integer` |  |
| `targets[].direct_io_supported` | `boolean \| null` |  |
| `targets[].fs_type` | `string` |  |
| `targets[].mount_options` | `object of string` |  |
| `targets[].mount_source` | `string` |  |
| `targets[].path` | `string` |  |
| `targets[].path_template` | `string` |  |
| `teardown` | `"pending" \| "done" \| "failed" \| null` |  |
| `teardown_ns` | `integer \| null` | The most time any rank spent in the teardown stage, in ns, as docs/metrics.md defines it, over the ranks whose stage times rank 0 had collected when it wrote the record. Null when none of them started the stage, and in a record written before PRISM recorded it. |
| `timing` | `TimingInfo` | The clock calibration of docs/timing-protocol.md, in ns. `drift_err_ns` is the largest change of a rank's clock offset between a run's start and end calibrations, None without an end calibration, as for `prism env`. `node_clock_ns[k]` is the least and the greatest that node k's wall clock minus the record's clock, the one that gives `started_at` and each phase's `started_at`, can have been at either calibration, None without an end calibration and in a record written before PRISM recorded it. |
| `timing.barrier_spread_ns` | `integer` |  |
| `timing.clock` | `"perf_counter_ns"` |  |
| `timing.drift_err_ns` | `integer \| null` |  |
| `timing.node_clock_ns` | `array of [integer, integer] \| null` |  |
| `timing.rtt_p99_ns` | `integer` |  |
| `timing.skew_bound_ns` | `integer` |  |
| `tool` | `ToolInfo` | The PRISM build that ran. `python` is `sys.executable`, so a record names the interpreter that ran, and `platform` is `<sysname>-<release>-<machine>`. `source_digest` is the first 12 hex digits of the sha256 of the installed `prism_bench` tree, as `prism remote deploy` hashes it, so two builds that share `version` but not their source differ in it. `bundle_digest` is the digest of the deployed bundle that ran, null outside one. Both are null in a record written before PRISM recorded them. |
| `tool.bundle_digest` | `string \| null` |  |
| `tool.platform` | `string` |  |
| `tool.python` | `string` |  |
| `tool.source_digest` | `string \| null` |  |
| `tool.torch_version` | `string \| null` |  |
| `tool.version` | `string` |  |
| `verify_ns` | `integer \| null` | The most time any rank spent in the verify stage, in ns, as docs/metrics.md defines it, over the ranks whose stage times rank 0 had collected when it wrote the record. Null when none of them started the stage, and in a record written before PRISM recorded it. |
| `workload` | `WorkloadInfo \| null` | What a scenario's ops mean, as the scenario declares it for the run's params. `op_unit` names one op, the unit of `ops`, `ops_per_s`, and op latency, in each phase that `phase_op_unit` does not name. `phase_op_unit` maps each phase of the run, or in a scenario's declared `workload` each phase it can run, to the op of that phase, empty in a record written before PRISM recorded it. `synchronized` is true when every rank's op ends at a collective with every other rank's, so op latency is a per-rank completion time of one job-wide op and not a sample of a tail. `param_scale` maps each work param, one that sets a count of ops or entries or an amount of bytes that a rank works through, to its `ParamScale`, or to null, no claim, when the scenario claims neither for the run's params, as when a rank's share of a phase grows with the number of other ranks. Params that set rank roles or the size of a shared store, such as `writers`, `boards`, or `keys`, are not work params. |
| `workload.op_unit` | `string` |  |
| `workload.param_scale` | `object of "total" \| "per_rank" \| null` |  |
| `workload.phase_op_unit` | `object of string` |  |
| `workload.synchronized` | `boolean` |  |
| `writeback_errors` | `array of WritebackError \| null` | Each `syncfs` error that a rank met, by rank, then in the order the rank met them. Stage `start` is the `syncfs` that each rank runs on its target before the job writes anything, so its error is one that the mount held from before the job, and it reaches rank 0 with the first gather of the job. The `setup` and `prepare` errors are those of each rank whose errors rank 0 had collected when it wrote the record, rank 0 always among them. A `syncfs` reports the writeback errors of every file of its filesystem, whichever process wrote the file (syncfs(2), fs/sync.c), so an entry tells what the node's mount reported, not that the run lost data. After such an error the rank fsyncs each file it passed to that sync, and the run fails with kind `io_error` naming the first that fails (`storage.cache.sync_filesystems`). Empty when no rank met one, and null in a record written before PRISM recorded it. |
| `writeback_errors[].errno` | `string` |  |
| `writeback_errors[].node` | `integer` |  |
| `writeback_errors[].path` | `string` |  |
| `writeback_errors[].rank` | `integer` |  |
| `writeback_errors[].stage` | `"start" \| "setup" \| "prepare"` |  |

## Ranks file

The per-rank side file of one run, the `ranks` entry of the record's `side_files`, as gzipped JSON. `phases[i]` holds the ranks of the record's `phases[i]`. In Python, `RanksFile.model_validate_json` over the gunzipped bytes loads it.

| Field | Type | Description |
| --- | --- | --- |
| `schema_version` | `"prism.ranks/v1"` |  |
| `run_id` | `string` |  |
| `phases` | `array of RanksPhaseRecord` | The ranks of one phase, one entry per entry of the phase's `per_rank`, in that order. |
| `phases[].name` | `string` |  |
| `phases[].ranks` | `array of RankDetailRecord` | One rank's share of one phase, before rank 0 pooled it: the histogram of the rank's op latencies, and its intervals on the phase's `intervals` grid, null when the phase's are. The histograms of a phase's ranks pool to the phase's `latency.histogram`, and their intervals' `ops`, `bytes`, and `errors` sum to the phase's. |
| `phases[].ranks[].rank` | `integer` |  |
| `phases[].ranks[].histogram` | `HistogramRecord` | `stats.LatencyHistogram` as a record field: op latencies counted per bucket of `scheme`. `counts` maps each bucket index that holds a latency to its count, in bucket order, as a JSON object with the index as its key. Under `log2-linear-32`, latency v ns falls in bucket v when v < 64. From 64 up, with s = bit_length(v) - 6, it falls in bucket 32 * s + (v >> s), and bucket b holds the integers from m << s to ((m + 1) << s) - 1, where s = b // 32 - 1 and m = b - 32 * s. Histograms of one scheme pool by summing counts. |
| `phases[].ranks[].histogram.scheme` | `"log2-linear-32"` |  |
| `phases[].ranks[].histogram.counts` | `object of integer` |  |
| `phases[].ranks[].intervals` | `IntervalRecord \| null` | `stats.IntervalSeries` as a record field: the phase over time, in intervals of `width_ns` counted from each rank's `t0`, the last one ending at the phase's `wall_ns`. Each list holds one entry per interval, and `errors` holds one such list per errno name that an op raised, or validation fails. docs/metrics.md defines each field. |
| `phases[].ranks[].intervals.width_ns` | `integer` |  |
| `phases[].ranks[].intervals.ops` | `array of integer` |  |
| `phases[].ranks[].intervals.bytes` | `array of integer` |  |
| `phases[].ranks[].intervals.errors` | `object of array of integer` |  |
| `phases[].ranks[].intervals.latency_p50_ns` | `array of integer \| null` |  |
| `phases[].ranks[].intervals.latency_p99_ns` | `array of integer \| null` |  |
