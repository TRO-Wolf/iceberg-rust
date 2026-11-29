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

# sqlx 0.9 bump 2026-11 ledger: RUSTSEC-2026-0459 cleared, chrono notice ignored

Branch `chore/sqlx-0.9-2026-11`, cut from `1cc3b819f` (the tip of `chore/lock-refresh-2026-11`,
PR #388). The PR stacks on #388 because both change `Cargo.lock`. The reachability analysis this
unit builds on is in [lock-refresh-2026-11-ledger.md](lock-refresh-2026-11-ledger.md), section
"Residual findings: disposition".

## Scope (owner-approved)

1. `sqlx` 0.8.1 -> 0.9.1 in the workspace `Cargo.toml` and in both `sqlx` entries of
   `crates/catalog/sql/Cargo.toml`. `crates/catalog/loader/Cargo.toml` inherits the workspace
   entry and does not change.
2. One `deny.toml` ignore for RUSTSEC-2026-0543 (chrono unmaintained), in table form with a
   `reason`.

No other manifest line changed. No version floor was added. The unused `thrift` workspace entry
stays. No feature list changed: every feature the fork names (`any`, `tls-rustls`,
`runtime-tokio`, `sqlite`, `migrate`) exists in sqlx 0.9.1.

## sqlx 0.9 changes that touched fork code

Authority: the sqlx 0.9.1 sources and `CHANGELOG.md` in `~/.cargo/registry/src`.

| sqlx change | Effect on the fork | Fork change |
|---|---|---|
| [#3723] `query*()` takes `impl SqlSafeStr`. Only `&'static str` and `AssertSqlSafe<T>` implement it. | 4 errors E0277 in `crates/catalog/sql/src/catalog.rs`: the two `CREATE TABLE IF NOT EXISTS` statements in `SqlCatalog::new`, and `fetch_rows` / `execute_mapping_errors`. | Wrap each in `sqlx::AssertSqlSafe(..)`. The owned `String` moves in, so no extra copy. |
| `sqlx::Error` gains `ConfigFile` (`#[doc(hidden)]`, only from `sqlx.toml` loading, feature `sqlx-toml`, not enabled here). | `from_sqlx_commit_error` maps it to the definite-failure arm. That is correct: it never comes from a sent statement. | None. All other variants are unchanged (diffed `sqlx-core` 0.8.6 vs 0.9.1 `src/error.rs`). |
| `sqlite` feature now also enables `sqlite-deserialize`, `sqlite-load-extension`, `sqlite-unlock-notify`. | Dev-dependency only. The fork does not call these APIs. | None. |
| [#4255], [#4359] `Any` type and close handling fixes. | The catalog reads `String` columns through `AnyRow::try_get`. The 81 SQLite-backed tests pass. | None. |

**Injection audit behind `AssertSqlSafe`.** Every SQL text that reaches `fetch_rows` or
`execute_mapping_errors` is a `format!` over the module's `static ...: &str` table and column
names, plus literal `?` placeholders. The multi-row namespace insert appends only the literal
`", (?, ?, ?, ?)"`. `replace_placeholders` only rewrites `?` to `$N`. Every caller value (catalog
name, namespace, table name, property keys and values, metadata locations) goes through
`.bind()`. The other `format!` calls in the non-test part of `catalog.rs` that interpolate
runtime values build error messages or locations, not SQL. This was checked by listing the
interpolated names of every `format!` before `#[cfg(test)]`.

## Public API and downstream effect

**The Rust signatures are unchanged.** `iceberg-catalog-sql` exposes only `pub use catalog::*`.
`mod error` is private, so `from_sqlx_error(sqlx::Error)` and `from_sqlx_commit_error` are not
public. The only sqlx type inside a public struct is the private field
`SqlCatalog::connection: AnyPool`. No builder signature changed. `iceberg-catalog-loader` uses
sqlx only in tests.

**This is still a breaking change for consumers.**
- `crates/catalog/sql/Cargo.toml` turns on only sqlx's `any` feature: no runtime and no driver. A
  consumer supplies those through its own `sqlx` dependency.
- Cargo unifies features only within one sqlx major. So the consumer's `sqlx` must now be 0.9,
  where before it was 0.8.
- A consumer that stays on `sqlx = "0.8"` gets two sqlx majors. That still compiles, with no
  warning, and then fails the first time a catalog loads.

The Critic's probe crate (not committed) had sqlx 0.9.1 with `any` alone,
next to sqlx 0.8.6 with `any`, `sqlite` and `runtime-tokio`:
- As set up, `AnyPoolOptions::connect` on the 0.9 side panicked with "one of the `runtime`
  features of SQLx must be enabled" (`sqlx-core-0.9.1/src/pool/inner.rs:57`).
- With `runtime-tokio` added to the 0.9 side only, the connect returned "no driver found for URL
  scheme \"sqlite\"".

The migration a consumer needs: move its `sqlx` dependency to 0.9, keeping the same runtime and
driver features.

No known consumer is affected, because RePark's lock at `862d7155a` has no sqlx. Giving
`iceberg-catalog-sql` its own runtime and driver features would remove this trap, but that is new
scope and is not done here.

**The advisory fix reaches the fork's own lock only.** sqlx-sqlite 0.9.1 accepts
`libsqlite3-sys >=0.30.1, <0.41.0`, which overlaps sqlx-sqlite 0.8's `^0.30.1`. So a graph that
holds both majors with `sqlite` resolves a single `libsqlite3-sys` 0.30.1 (SQLite 3.46.0). It does
not hit the `links = "sqlite3"` conflict. A second Critic probe crate (not committed) checked this with
`cargo generate-lockfile` (exit 0, resolves 0.30.1).

A consumer is protected from RUSTSEC-2026-0459 only if it moves to sqlx 0.9 and re-resolves to
`libsqlite3-sys` >= 0.39.0. The owner declined manifest version floors, so this PR does not force
that.

## Lock moves

Two targeted updates: `cargo update -p sqlx`, then `cargo update -p libsqlite3-sys --precise
0.39.1`.

`cargo update -p sqlx` does not move `libsqlite3-sys`, because 0.30.1 still satisfies sqlx-sqlite
0.9.1's range `>=0.30.1, <0.41.0`. So the advisory stays until `libsqlite3-sys` moves too.
RUSTSEC-2026-0459 is patched at `>= 0.39.0`. 0.39.1 is the latest patch of the lowest patched
release line, and it bundles SQLite 3.54.1 (`sqlite3/sqlite3.h`). An unconstrained update picks
0.40.0, which is also patched. 0.39.1 is the smaller move. `libsqlite3-sys` 0.39.1 declares Rust
1.88 and adds no new package to the lock.

| Package | Before | After | Why |
|---|---|---|---|
| `sqlx`, `sqlx-core`, `sqlx-macros`, `sqlx-macros-core`, `sqlx-mysql`, `sqlx-postgres`, `sqlx-sqlite` | 0.8.6 | 0.9.1 | the bump |
| `libsqlite3-sys` | 0.30.1 | 0.39.1 | RUSTSEC-2026-0459 (second targeted update) |
| `etcetera` | 0.8.0 | 0.11.0 | sqlx-postgres 0.9 (Windows target) |
| `flume` | 0.11.1 | 0.12.0 | sqlx-sqlite 0.9 |
| `hashlink` | 0.10.0 | 0.11.1 | sqlx-core 0.9 ([#4072]) |
| `hashbrown` | 0.12.3, 0.14.5, 0.15.5, 0.17.1 | adds 0.16.1 | `hashlink` 0.11.1 requires `^0.16` |
| `hkdf` | 0.12.4 | 0.13.0 | sqlx-postgres 0.9. sqlx-mysql 0.9 no longer depends on it. |
| `whoami` | 1.6.1 | 2.1.3 | sqlx-postgres 0.9 ([#4143]) |
| `objc2-core-foundation`, `objc2-system-configuration` | absent | 0.3.2 | `whoami` 2 (Apple targets) |
| `wasite` | 0.1.0 | removed | only `whoami` 1 used it |
| `webpki-roots` | 0.26.11, 1.0.11 | 1.0.11 | sqlx-core 0.8 held 0.26 ([#4042]) |
| `redox_syscall` | 0.5.18, 0.9.5 | 0.5.18 | 0.9.5 came from `libredox` default features, which `whoami` 1 enabled |
| `plain` | 0.2.3 | removed | same `libredox` default-feature path |
| `windows-sys` 0.48.0, `windows-targets` 0.48.5, the seven `windows_*` 0.48.5 | present | removed | `etcetera` 0.8 required `^0.48`. `colored` and `winapi-util` also used 0.48.0, but their ranges allow 0.61.2 (see below). |

Edge-only changes on packages whose version did not move (checked with a per-package dependency
diff of the two locks):

- `bitflags` 2.13.2 drops `serde_core` and `smallvec` 1.16.4 drops `serde`: sqlx-mysql 0.8.6
  enabled `bitflags/serde`, sqlx-postgres 0.8.6 enabled `smallvec/serde`.
- `hashbrown` 0.15.5 drops `allocator-api2` and `equivalent`: `hashlink` 0.10 enabled them.
- `libredox` 0.1.25 drops `bitflags`, `plain`, `redox_syscall 0.9.5` (see above).
- `colored` 3.1.1 and `winapi-util` 0.1.11: `windows-sys` 0.48.0 -> 0.61.2. Their ranges
  (`>=0.48,<=0.61`, `>=0.48.0, <=0.61.*`) allow both. 0.48.0 left the lock.
- `quinn` 0.11.12 and `quinn-udp` 0.5.16: `socket2` 0.5.10 -> 0.6.5 (range `>=0.5, <0.7`).
  `prost-derive` 0.13.5: `itertools` 0.13.0 -> 0.14.0 (range `>=0.10.1, <=0.14`). Both old and
  new versions stay in the lock. The update re-pointed these edges to the highest locked version
  each range allows. The Critic reproduced this byte for byte in a scratch copy, but did not
  confirm a general cargo rule behind it. Both new edges match RePark's lock at `862d7155a`.
  `prost-derive` is built, through orc-rust into `iceberg`. `quinn` is not in the fork's built
  graph.
- `hyper-rustls`, `reqwest`, `parking_lot_core`, `windows-sys` 0.52.0, `windows-targets` 0.52.6:
  only the lock's version suffix on a dependency name went away, because that dependency now has
  one version in the lock. Same package, same version.

No other package moved.

### Consumer-lock alignment (RePark `862d7155a`)

`scripts/align_lock_to_consumer.py --consumer-lock <RePark lock>` in a scratch copy of the
working tree. RePark's lock, fetched through the GitHub contents API, has sha256
`8289f3da22234efbbc29238ef90a9870ae62a5595abf5c44f22d2a850cce76ae`. It has no sqlx,
`libsqlite3-sys`, `etcetera`, `hashlink`, `flume` or `hkdf`.

| Lock | Exit | SUMMARY |
|---|---|---|
| base `1cc3b819f` | 0 | `aligned=0 matched=541 still_refused=15 off_consumer=0 fork_ahead=0 fork_only=6` |
| this branch | 0 | `aligned=0 matched=544 still_refused=4 off_consumer=0 fork_ahead=0 fork_only=5` |

On this branch the script changed nothing (`cmp` of the lock before and after: identical), and
`cargo metadata --locked` passes. The 12 refusals that left are `wasite`, `webpki-roots` 0.26,
`whoami` 1, `windows-sys` 0.48, `windows-targets` 0.48 and the seven `windows_*` 0.48. They were
all sqlx 0.8 leaves. One refusal is new: `hashbrown 0.16.1 (consumer 0.17.1)`, from `hashlink`
0.11's `^0.16`. RePark does not build sqlx, so this version never reaches the consumer graph.
`redox_syscall` 0.9.5 left FORK-ONLY. The remaining refusals are `ordered-float`, `socket2`
0.5.10 and `unicode-width` 0.1.14, unchanged from #388.

## Advisories before -> after

Both tools read advisory-db commit `cbbe53a6` (2026-11-29).

**`cargo deny check advisories`** (what `.github/workflows/audit.yml` runs):

- Before (`1cc3b819f`): exit 1. 2 errors: RUSTSEC-2026-0543 (`chrono` unmaintained) and
  RUSTSEC-2026-0459 (`libsqlite3-sys` 0.30.1).
- After: **exit 0**, `advisories ok`, no warnings. RUSTSEC-2026-0459 is gone from the graph.
  RUSTSEC-2026-0543 is ignored with a `reason`.

**`cargo audit`** (lock-based, does not read `deny.toml`): exit 1 before and after.

| | Before | After |
|---|---|---|
| vulnerabilities | 7: `libsqlite3-sys` RUSTSEC-2026-0459, `quick-xml` RUSTSEC-2026-0194 and -0195 on 0.37.5 / 0.38.4 / 0.39.4 | 6: the six `quick-xml` findings |
| allowed warnings (unmaintained) | 3: `chrono` -0543, `chrono-tz` -0555, `humantime` -0542 | 3: same |

`cargo audit` still exits 1 on the six `quick-xml` findings, which `deny.toml` already ignores.
Clearing them needs `quick-xml` >= 0.41.0, which is out of this unit's scope.

`cargo deny check licenses` (not a CI gate, run as a check on the new packages): exit 0 before
and after, with the same 2 pre-existing warnings.

## Gates

Same machine and worktree `target/`, `taskset -c 16-31`, `CARGO_BUILD_JOBS=8`, `--test-threads 8`.

| Gate | Base `1cc3b819f` | This branch |
|---|---|---|
| `cargo deny check advisories` | exit 1 (2 errors) | **exit 0** |
| `cargo audit` | exit 1 (7 vulnerabilities, 3 allowed warnings) | exit 1 (6 vulnerabilities, 3 allowed warnings) |
| `cargo test -p iceberg-catalog-sql -- --test-threads 8` | exit 0. lib 81 passed, doctest 1 passed | exit 0. lib 81 passed, doctest 1 passed |
| `cargo test -p iceberg-catalog-loader -- --test-threads 8` | exit 0. lib 8 passed | exit 0. lib 8 passed |
| `make check` (fmt, clippy `--all-targets --all-features --workspace -D warnings`, taplo, machete, agent-artifact, matrix-anchor, comment-block, file-size, lock-align script tests) | - | exit 0 |
| `cargo check --workspace --no-default-features` | - | exit 0 |
| `cargo check -p iceberg-catalog-sql` (library features only, no dev-dependency features) | - | exit 0 |
| `make check-msrv` (`cargo +1.94 check --workspace`) | - | exit 0 |
| `typos` | - | exit 0 |
| `cargo test -p iceberg --lib -- --test-threads 8` | 4690 passed / 0 failed / 9 ignored (#388 ledger) | exit 0. 4690 passed / 0 failed / 9 ignored |

No catalog test needs Docker. All of them use SQLite files in temp directories. The per-test
result lines of both crates are identical between base and tip. `cargo tree -p iceberg -i sqlx`
matches no package, so the core crate does not reach sqlx.

## Found, not fixed

- **The `?` to `$N` rewrite is never tested.** SQLite accepts both forms, and no test uses
  Postgres. Critic mutation M1 made `fetch_rows` and `execute_mapping_errors` send the raw query,
  and the suite stayed green (81/81). This predates the PR.
- **The table CAS check has no test.** Critic mutation M2 disabled both `rows_affected() == 0` CAS
  checks. Only `test_view_concurrent_commits_second_conflicts_via_location_cas` failed, so the
  table-commit CAS (`catalog.rs` around line 1166) is not covered. This also predates the PR.
- **`AssertSqlSafe` sits inside the private helpers `fetch_rows` and `execute_mapping_errors`.**
  Those helpers take any `&str`, so sqlx 0.9's SQL-safety check is off for every future caller.
  Every current caller passes a `format!` over `static` names and literal `?`, so there is no
  injection today. Taking `impl SqlSafeStr` in the helpers and wrapping at each call site would
  keep the check visible to reviewers.
- **One commit error can be misclassified (row R157).** In sqlx-mysql 0.9 (#3857,
  `executor.rs:130-160`), a bind-count mismatch returns `Error::Protocol` before the statement is
  sent. `from_sqlx_commit_error` maps `Protocol` to `CommitStateUnknown`, so this definite failure
  would read as unknown. It cannot happen today: the CAS has 6 placeholders and 6 binds. It also
  errs on the safe side, since an unknown outcome is never retried.
- **sqlx now sets the fork's MSRV floor.** sqlx 0.9.1 declares `rust-version = "1.94.0"`, exactly
  the fork's MSRV. sqlx keeps 1.94 for the whole 0.9 cycle, so a higher sqlx MSRV would reach
  the fork only through a later sqlx line or a re-resolve that picks one up.

[#3723]: https://github.com/transact-rs/sqlx/pull/3723
[#4042]: https://github.com/transact-rs/sqlx/pull/4042
[#4072]: https://github.com/transact-rs/sqlx/pull/4072
[#4143]: https://github.com/transact-rs/sqlx/pull/4143
[#4255]: https://github.com/transact-rs/sqlx/pull/4255
[#4359]: https://github.com/transact-rs/sqlx/pull/4359
