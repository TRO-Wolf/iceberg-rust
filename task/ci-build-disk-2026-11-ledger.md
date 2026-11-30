<!--
  ~ Licensed to the Apache Software Foundation (ASF) under one
  ~ or more contributor license agreements.  See the NOTICE file
  ~ distributed with this work for additional information
  ~ regarding copyright ownership.  The ASF licenses this file
  ~ to you under the Apache License, Version 2.0 (the
  ~ "License"); you may not use this file except in compliance
  ~ with the License.  You may obtain a copy of the License at
  ~
  ~   http://www.apache.org/licenses/LICENSE-2.0
  ~
  ~ Unless required by applicable law or agreed to in writing,
  ~ software distributed under the License is distributed on an
  ~ "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
  ~ KIND, either express or implied.  See the License for the
  ~ specific language governing permissions and limitations
  ~ under the License.
-->

# Ledger — CI-BUILD-DISK-2026-11: the CI `build` job builds without debug info

Owner-approved on 2026-11-30.

## 1. Defect

The `build` job in `.github/workflows/ci.yml` runs `make build`, which is
`cargo build --all-targets --all-features --workspace`, with full debug info. On `ubuntu-latest` it
ran out of disk on every run since `980254a4e`:

| Run | Commit | Result |
|---|---|---|
| main push | `980254a4e` (#389) | `ld terminated with signal 7 [Bus error]`, `No space left on device` |
| main push | `b2c8a8155` (#392) | `rustc-LLVM ERROR: IO failure on output stream: No space left on device`, `make: *** [Makefile:21: build] Error 101` |
| PR #393, attempt 1 | `93f2b8713` | runner diagnostics: `No space left on device` |
| PR #393, attempt 2 | `93f2b8713` | `No space left on device (os error 28)` compiling `iceberg-sketches` and `iceberg-cache-moka` |

The failure cancels the other `build` matrix legs (fail-fast), so main's CI is red for a reason that is
not in the code. Every logged run, passing ones included (for example PR #392's job 141579878574),
showed `/dev/root 145G 36G 109G` after the "Free disk space" step. The PR runs for #386 to #392 passed
the same job with that same free space, so the build had been sitting at the edge of the runner's
disk.

## 2. Fix

The `build` job now sets `RUSTFLAGS: "-C debuginfo=0"` in its job-level `env`. The `tests` job's
`Run tests` step already builds the same `--all-targets --all-features --workspace` set with that exact
setting. It passed on the three executions behind the table above; attempt 2 of #393 re-ran only the
failed jobs, so its `Tests (default)` result is attempt 1's. The `tests` job fits on the same runner
with Docker images on the disk as well. `consumer_lock.yml` already sets the same `RUSTFLAGS` at job
level. The `build` job only checks that everything compiles and links, so nothing it proves depends on
debug info. The size of the debug info itself was not measured.

The setting is job-level, not step-level, for two reasons:

- It applies to all three `build` legs (ubuntu, macos, windows), so the job builds the same way on
  every OS.
- `swatinem/rust-cache` runs in an earlier step and hashes the `RUST*` environment variables it can
  see into its cache key. A step-level `RUSTFLAGS` on `Build` would be invisible to it. The restored
  cache would hold dependencies built with debug info, and cargo would rebuild them all beside it.
  At job level, the key changes with the flags, so the cache always matches the build. The first run
  on each OS starts with a cold cache.

## 3. Evidence

Only a CI run can show a workflow change, so the proof is this PR's own CI run. The "before" side is
the table in §1. The "after" side needs all of these:

- All three `build` legs pass: ubuntu, macos and windows. Before this change the macos and windows
  legs never built with this flag.
- The `Run make build` step's env block shows `RUSTFLAGS: -C debuginfo=0`.
- The rust-cache step's "Environment considered" list includes `RUSTFLAGS`, and its environment hash
  differs from the one main uses today (`23e54713`).

Cargo's banner still prints ``Finished `dev` profile [unoptimized + debuginfo]``. The banner reports
the profile, not `RUSTFLAGS`, so it does not show that the flag failed. The `tests` job prints the same
banner with the flag set (job 141837520850).

## 4. Not changed

- `make build` is unchanged, so a local `make build` still has debug info.
- The "Free disk space" step is unchanged.
- No other job changes.
- `nightly_interop.yml` also builds `interop_*` test binaries with full debug info on the same runner
  size. It is much smaller (one crate, default features) and last passed on 2026-11-28 at
  `b6e578dc4`, before #386 to #393 landed. Watch its next scheduled run.
