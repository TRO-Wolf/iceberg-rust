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
ran out of disk on every recent run:

| Run | Commit | Result |
|---|---|---|
| main push | `980254a4e` (#389) | `ld terminated with signal 7 [Bus error]`, `No space left on device` |
| main push | `b2c8a8155` (#392) | `rustc-LLVM ERROR: IO failure on output stream: No space left on device`, `make: *** [Makefile:21: build] Error 101` |
| PR #393, attempt 1 | `93f2b8713` | runner diagnostics: `No space left on device` |
| PR #393, attempt 2 | `93f2b8713` | `/dev/root` had 109G free after the "Free disk space" step; then `No space left on device` compiling `iceberg-sketches` and `iceberg-cache-moka` |

The failure cancels the other `build` matrix legs (fail-fast), so main's CI is red for a reason that is
not in the code. Earlier PR runs (#386 to #392) passed the same job, so the build had been sitting at
the edge of the runner's disk.

## 2. Fix

The `build` job now sets `RUSTFLAGS: "-C debuginfo=0"` in its job-level `env`. The `tests` job's `Run tests` step already
builds the same `--all-targets --all-features --workspace` set with that exact setting, and it passed
on every one of the runs above. Debug info is the largest part of the test and example binaries, and
the `build` job only checks that everything compiles, so nothing it proves depends on debug info.

The setting is job-level, not step-level, for two reasons:

- It applies to all three `build` legs (ubuntu, macos, windows), so the job builds the same way on
  every OS.
- `swatinem/rust-cache` runs in an earlier step and hashes the `RUST*` environment variables it can
  see into its cache key. A step-level `RUSTFLAGS` on `Build` would be invisible to it. The restored
  cache would hold dependencies built with debug info, and cargo would rebuild them all beside it.
  At job level, the key changes with the flags, so the cache always matches the build. The first run
  on each OS starts with a cold cache.

## 3. Evidence

The proof is this PR's own `build (ubuntu-latest)` run. A workflow change can only be shown in CI. The
"before" side is the table in §1.

## 4. Not changed

- `make build` is unchanged, so a local `make build` still has debug info.
- The "Free disk space" step is unchanged.
- No other job changes.
