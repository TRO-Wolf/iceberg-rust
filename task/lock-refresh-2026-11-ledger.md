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

# Lock refresh 2026-11 ledger: Cargo.lock aligned to RePark, advisories, consumer-lock CI job

Branch `chore/lock-refresh-2026-11`, cut from fork main `b6e578dc4` (2026-11-13), the revision RePark
main `862d7155a` (2026-11-28) pins for all five fork crates. Owner approval covers `Cargo.lock` only.
No `Cargo.toml` changed. Every number below comes from a command run in this unit on this machine.

## Method

1. Measured the current lock with a freshly fetched advisory DB (`cargo audit` and
   `cargo deny check advisories` both read advisory-db commit `3eebb903`, 2026-11-28).
2. Took RePark's lock at `862d7155a` through the GitHub contents API. For every registry package
   in both locks where RePark resolves a newer version, ran `cargo update -p <name>@<old> --precise
   <repark>` and let cargo accept or refuse it. This is the same script the CI job uses
   (`scripts/align_lock_to_consumer.py`). It has three phases:
   - **raise**: leaves-first precise updates. Candidates are RePark's highest version in the
     same semver-compatible bucket. When RePark has no version in the old bucket, the candidate
     is its highest version in another bucket, and cargo decides whether the manifests allow it.
     Passes repeat while any update succeeds, so a refusal is retried once its blockers move.
   - **group**: one joint `cargo update -p a@x -p b@y ...` over the same-bucket refusals that
     are left. These are lockstep families that pin each other with `=` (the wasm-bindgen
     family). A single `--precise` cannot move one member without the others, and cargo forbids
     `--precise` together with `--recursive`.
   - **settle**: when an update dragged a dependency past RePark's version (cargo picks the
     latest compatible version for a dependency it has to move), the dependency is moved back down
     to RePark's exact version. It is never moved below the fork's original version.
3. Advisories left after alignment: took the smallest semver-compatible fix where one exists.
4. Ran the gates at the old lock (baseline) and at the new lock on the same machine and target
   directory, then compared the results target by target.

## Changed packages (old lock -> new lock)

199 package names changed: 196 versions removed and 197 added (lock diff: 613 insertions, 617
deletions). Phases: 138 raise, 7 group, 9 settle. Step 3 added one precise update
(`clipboard-win`). Each row lists every version of the package in the lock before and after, so a
row that only adds a second major line (for example `base64` 0.23.1 next to 0.22.1) is visible.
Every added version is RePark's exact version except the two marked `no`:

- `clipboard-win` 5.4.2: step 3 fix for a yanked 5.4.1. It is Windows-only, reached through
  rustyline from datafusion-cli (`iceberg-playground`), and RePark has no `clipboard-win` at all.
- `redox_syscall` 0.9.5: dragged up by `libredox` 0.1.18 -> 0.1.25 (RePark's version), which
  needs a newer 0.9.x. RePark has no 0.9.x line to settle on (it only has 0.5.18, which the fork
  also keeps). It is Redox-OS-only and not built on any CI target.

The new lock has one package the old lock lacked (`utf_types` 1.0.0, also in RePark's lock).
Three packages left it (`arrayref`, `pin-utils`, `tinyvec_macros`).

| Package | Before (all locked versions) | After (all locked versions) | Added versions are RePark's? |
|---|---|---|---|
| `aho-corasick` | 1.1.4 | 1.1.5 | yes |
| `android_system_properties` | 0.1.5 | 0.1.6 | yes |
| `arc-swap` | 1.9.2 | 1.9.3 | yes |
| `arrayref` | 0.3.9 | (not in lock) | n/a (removal only) |
| `arrow` | 58.4.0 | 58.4.2 | yes |
| `arrow-arith` | 58.4.0 | 58.4.2 | yes |
| `arrow-array` | 58.4.0 | 58.4.2 | yes |
| `arrow-buffer` | 58.4.0 | 58.4.2 | yes |
| `arrow-cast` | 58.4.0 | 58.4.2 | yes |
| `arrow-csv` | 58.4.0 | 58.4.2 | yes |
| `arrow-data` | 58.4.0 | 58.4.2 | yes |
| `arrow-ipc` | 58.4.0 | 58.4.2 | yes |
| `arrow-json` | 58.4.0 | 58.4.2 | yes |
| `arrow-ord` | 58.4.0 | 58.4.2 | yes |
| `arrow-row` | 58.4.0 | 58.4.2 | yes |
| `arrow-schema` | 58.4.0 | 58.4.2 | yes |
| `arrow-select` | 58.4.0 | 58.4.2 | yes |
| `arrow-string` | 58.4.0 | 58.4.2 | yes |
| `async-compression` | 0.4.43 | 0.4.52 | yes |
| `async-trait` | 0.1.91 | 0.1.92 | yes |
| `aws-config` | 1.10.1 | 1.13.0 | yes |
| `aws-credential-types` | 1.3.0 | 1.3.1 | yes |
| `aws-lc-rs` | 1.18.1 | 1.19.0 | yes |
| `aws-lc-sys` | 0.45.0 | 0.47.0 | yes |
| `aws-runtime` | 1.9.1 | 1.10.2 | yes |
| `aws-sdk-glue` | 1.158.0 | 1.182.0 | yes |
| `aws-sdk-s3tables` | 1.62.0 | 1.76.0 | yes |
| `aws-sdk-sso` | 1.105.0 | 1.119.0 | yes |
| `aws-sdk-ssooidc` | 1.107.0 | 1.121.0 | yes |
| `aws-sdk-sts` | 1.110.0 | 1.124.0 | yes |
| `aws-sigv4` | 1.5.1 | 1.6.4 | yes |
| `aws-smithy-async` | 1.3.0 | 1.3.1 | yes |
| `aws-smithy-http` | 0.64.0 | 0.64.3 | yes |
| `aws-smithy-http-client` | 1.2.0 | 1.5.2 | yes |
| `aws-smithy-json` | 0.63.0 | 0.65.1 | yes |
| `aws-smithy-query` | 0.62.0 | 0.64.0 | yes |
| `aws-smithy-runtime` | 1.12.1 | 1.16.2 | yes |
| `aws-smithy-runtime-api` | 1.14.0 | 1.19.2 | yes |
| `aws-smithy-runtime-api-macros` | 1.1.0 | 1.2.0 | yes |
| `aws-smithy-schema` | 0.2.0 | 1.1.2 | yes |
| `aws-smithy-types` | 1.6.1 | 1.9.1 | yes |
| `aws-smithy-xml` | 0.62.0 | 0.64.1 | yes |
| `aws-types` | 1.5.0 | 1.7.0 | yes |
| `base64` | 0.22.1 | 0.22.1, 0.23.1 | yes |
| `bigdecimal` | 0.4.10 | 0.4.11 | yes |
| `bitflags` | 1.3.2, 2.13.1 | 1.3.2, 2.13.2 | yes |
| `blake3` | 1.8.5 | 1.8.7 | yes |
| `bon` | 3.9.3 | 3.10.3 | yes |
| `bon-macros` | 3.9.3 | 3.10.3 | yes |
| `cc` | 1.4.0 | 1.11.0 | yes |
| `cfg-if` | 1.0.4 | 1.0.5 | yes |
| `chacha20` | 0.10.1 | 0.10.2 | yes |
| `clap` | 4.6.5 | 4.6.7 | yes |
| `clap_builder` | 4.6.5 | 4.6.7 | yes |
| `clap_derive` | 4.6.4 | 4.6.7 | yes |
| `clap_lex` | 1.1.0 | 1.1.1 | yes |
| `clipboard-win` | 5.4.1 | 5.4.2 | no |
| `compression-codecs` | 0.4.38 | 0.4.47 | yes |
| `compression-core` | 0.4.32 | 0.4.34 | yes |
| `console` | 0.16.4 | 0.16.6 | yes |
| `cpufeatures` | 0.2.17, 0.3.0 | 0.2.17, 0.3.1 | yes |
| `crc32fast` | 1.5.0 | 1.5.4 | yes |
| `crossbeam-channel` | 0.5.16 | 0.5.17 | yes |
| `crossbeam-epoch` | 0.9.20 | 0.9.21 | yes |
| `crossbeam-utils` | 0.8.22 | 0.8.23 | yes |
| `ctutils` | 0.4.5 | 0.4.7 | yes |
| `darling` | 0.20.11, 0.23.0 | 0.20.11, 0.24.1 | yes |
| `darling_core` | 0.20.11, 0.23.0 | 0.20.11, 0.24.1 | yes |
| `darling_macro` | 0.20.11, 0.23.0 | 0.20.11, 0.24.1 | yes |
| `defmt` | 1.1.1 | 1.2.0 | yes |
| `defmt-macros` | 1.1.1 | 1.2.0 | yes |
| `defmt-parser` | 1.0.0 | 1.1.0 | yes |
| `deranged` | 0.5.8 | 0.5.9 | yes |
| `either` | 1.17.0 | 1.19.0 | yes |
| `equivalent` | 1.0.2 | 1.0.3 | yes |
| `erased-serde` | 0.4.10 | 0.4.11 | yes |
| `find-msvc-tools` | 0.1.9 | 0.1.15 | yes |
| `flate2` | 1.1.9 | 1.1.10 | yes |
| `form_urlencoded` | 1.2.2 | 1.2.3 | yes |
| `futures` | 0.3.33 | 0.3.34 | yes |
| `futures-channel` | 0.3.33 | 0.3.34 | yes |
| `futures-core` | 0.3.33 | 0.3.34 | yes |
| `futures-executor` | 0.3.33 | 0.3.34 | yes |
| `futures-io` | 0.3.33 | 0.3.34 | yes |
| `futures-macro` | 0.3.33 | 0.3.34 | yes |
| `futures-sink` | 0.3.33 | 0.3.34 | yes |
| `futures-task` | 0.3.33 | 0.3.34 | yes |
| `futures-util` | 0.3.33 | 0.3.34 | yes |
| `h2` | 0.4.18 | 0.4.20 | yes |
| `http` | 0.2.12, 1.5.0 | 1.5.0 | n/a (removal only) |
| `http-body` | 0.4.6, 1.1.0 | 1.1.0 | n/a (removal only) |
| `http-body-util` | 0.1.4 | 0.1.5 | yes |
| `hybrid-array` | 0.4.14 | 0.4.15 | yes |
| `hyper` | 1.11.0 | 1.12.0 | yes |
| `hyper-rustls` | 0.27.9 | 0.27.10 | yes |
| `hyper-util` | 0.1.20 | 0.1.21 | yes |
| `icu_collections` | 2.2.0 | 2.4.0 | yes |
| `icu_locale_core` | 2.2.0 | 2.4.0 | yes |
| `icu_normalizer` | 2.2.0 | 2.4.0 | yes |
| `icu_normalizer_data` | 2.2.0 | 2.4.0 | yes |
| `icu_properties` | 2.2.0 | 2.4.0 | yes |
| `icu_properties_data` | 2.2.0 | 2.4.0 | yes |
| `icu_provider` | 2.2.0 | 2.4.0 | yes |
| `indexmap` | 1.9.3, 2.14.0 | 1.9.3, 2.14.2 | yes |
| `inventory` | 0.3.24 | 0.3.25 | yes |
| `ipnet` | 2.12.0 | 2.12.2 | yes |
| `jiff` | 0.2.35 | 0.2.38 | yes |
| `jiff-core` | 0.1.0 | 0.1.1 | yes |
| `jiff-static` | 0.2.35 | 0.2.38 | yes |
| `jiff-tzdb` | 0.1.8 | 0.1.9 | yes |
| `js-sys` | 0.3.103 | 0.3.107 | yes |
| `lazy_static` | 1.5.0 | 1.5.1 | yes |
| `libbz2-rs-sys` | 0.2.5 | 0.2.6 | yes |
| `libc` | 0.2.189 | 0.2.191 | yes |
| `liblzma` | 0.4.7 | 0.4.9 | yes |
| `liblzma-sys` | 0.4.7 | 0.4.9 | yes |
| `libredox` | 0.1.18 | 0.1.25 | yes |
| `litemap` | 0.8.2 | 0.8.3 | yes |
| `log` | 0.4.33 | 0.4.35 | yes |
| `lru-slab` | 0.1.2 | 0.1.3 | yes |
| `miniz_oxide` | 0.8.9 | 0.8.9, 0.9.1 | yes |
| `mio` | 1.2.2 | 1.2.4 | yes |
| `moka` | 0.12.15 | 0.12.16 | yes |
| `num-integer` | 0.1.46 | 0.1.47 | yes |
| `openssl-probe` | 0.2.1 | 0.2.2 | yes |
| `ordered-float` | 2.10.1, 4.6.0 | 2.10.1, 3.9.2, 4.6.0 | yes |
| `parquet` | 58.4.0 | 58.4.2 | yes |
| `parquet-variant` | 58.4.0 | 58.4.2 | yes |
| `parquet-variant-compute` | 58.4.0 | 58.4.2 | yes |
| `parquet-variant-json` | 58.4.0 | 58.4.2 | yes |
| `pin-utils` | 0.1.0 | (not in lock) | n/a (removal only) |
| `pkg-config` | 0.3.33 | 0.3.34 | yes |
| `portable-atomic` | 1.14.0 | 1.15.0 | yes |
| `portable-atomic-util` | 0.2.7 | 0.2.8 | yes |
| `potential_utf` | 0.1.5 | 0.1.6 | yes |
| `powerfmt` | 0.2.0 | 0.2.1 | yes |
| `prettyplease` | 0.2.37 | 0.3.0 | yes |
| `psm` | 0.1.31 | 0.1.32 | yes |
| `quinn` | 0.11.11 | 0.11.12 | yes |
| `quinn-proto` | 0.11.18 | 0.11.19 | yes |
| `quinn-udp` | 0.5.15 | 0.5.16 | yes |
| `rand` | 0.8.7, 0.9.5, 0.10.2 | 0.8.8, 0.9.5, 0.10.3 | yes |
| `redox_syscall` | 0.5.18, 0.9.1 | 0.5.18, 0.9.5 | no |
| `ref-cast` | 1.0.26 | 1.0.27 | yes |
| `ref-cast-impl` | 1.0.26 | 1.0.27 | yes |
| `regex-automata` | 0.4.16 | 0.4.18 | yes |
| `roaring` | 0.11.4 | 0.11.5 | yes |
| `rustix` | 1.1.4 | 1.1.6 | yes |
| `rustls-native-certs` | 0.8.4 | 0.8.5 | yes |
| `schannel` | 0.1.29 | 0.1.30 | yes |
| `schemars` | 0.9.0, 1.2.2 | 0.9.0, 1.2.3 | yes |
| `serde_json` | 1.0.151 | 1.0.154 | yes |
| `serde_with` | 3.21.0 | 3.24.0 | yes |
| `serde_with_macros` | 3.21.0 | 3.24.0 | yes |
| `sha2` | 0.10.9, 0.11.0 | 0.10.9, 0.11.1 | yes |
| `siphasher` | 1.0.3 | 1.0.4 | yes |
| `smallvec` | 1.15.2 | 1.16.4 | yes |
| `stacker` | 0.1.24 | 0.1.25 | yes |
| `syn` | 2.0.119, 3.0.3 | 2.0.119, 3.0.9 | yes |
| `synstructure` | 0.13.2 | 0.14.0 | yes |
| `thiserror` | 1.0.69, 2.0.19 | 1.0.69, 2.0.21 | yes |
| `thiserror-impl` | 1.0.69, 2.0.19 | 1.0.69, 2.0.21 | yes |
| `thrift` | 0.17.0 | 0.23.0 | yes |
| `tinystr` | 0.8.3 | 0.8.5 | yes |
| `tinyvec` | 1.12.0 | 1.13.3 | yes |
| `tinyvec_macros` | 0.1.1 | (not in lock) | n/a (removal only) |
| `tokio-rustls` | 0.26.4 | 0.26.6 | yes |
| `tokio-util` | 0.7.19 | 0.7.20 | yes |
| `twox-hash` | 2.1.3 | 2.1.5 | yes |
| `unicode-ident` | 1.0.24 | 1.0.27 | yes |
| `unicode-normalization` | 0.1.25 | 0.1.26 | yes |
| `unicode-properties` | 0.1.4 | 0.1.5 | yes |
| `unicode-width` | 0.1.14, 0.2.2 | 0.1.14, 0.2.3 | yes |
| `url` | 2.5.8 | 2.5.9 | yes |
| `utf8_iter` | 1.0.4 | 1.1.0 | yes |
| `utf_types` | (not in lock) | 1.0.0 | yes |
| `uuid` | 1.24.0 | 1.29.0 | yes |
| `want` | 0.3.1 | 0.3.2 | yes |
| `wasm-bindgen` | 0.2.126 | 0.2.130 | yes |
| `wasm-bindgen-futures` | 0.4.76 | 0.4.80 | yes |
| `wasm-bindgen-macro` | 0.2.126 | 0.2.130 | yes |
| `wasm-bindgen-macro-support` | 0.2.126 | 0.2.130 | yes |
| `wasm-bindgen-shared` | 0.2.126 | 0.2.130 | yes |
| `web-sys` | 0.3.103 | 0.3.107 | yes |
| `webpki-roots` | 0.26.11, 1.0.10 | 0.26.11, 1.0.11 | yes |
| `writeable` | 0.6.3 | 0.6.4 | yes |
| `yoke` | 0.8.3 | 0.8.4 | yes |
| `yoke-derive` | 0.8.2 | 0.8.4 | yes |
| `zerocopy` | 0.8.55 | 0.8.63 | yes |
| `zerocopy-derive` | 0.8.55 | 0.8.63 | yes |
| `zerofrom-derive` | 0.1.7 | 0.1.8 | yes |
| `zeroize` | 1.9.0 | 1.9.1 | yes |
| `zerotrie` | 0.2.4 | 0.2.5 | yes |
| `zerovec` | 0.11.6 | 0.11.9 | yes |
| `zerovec-derive` | 0.11.3 | 0.11.7 | yes |
| `zlib-rs` | 0.6.6 | 0.6.8 | yes |
| `zstd` | 0.13.3 | 0.13.4, 0.14.3 | yes |
| `zstd-safe` | 7.2.4 | 7.4.0, 8.2.0 | yes |
| `zstd-sys` | 2.0.16+zstd.1.5.7 | 2.1.2+zstd.1.5.7 | yes |

## Alignments cargo refused (fork stays on its version)

Every refusal crosses a semver bucket. RePark has moved to a newer major line and a fork
manifest, or a dependency of one, still requires the old line. None of these packages carries an
advisory. The fork lock keeps the old line next to RePark's line, and in most rows the fork
already had RePark's version as well.

| Package | Fork keeps | RePark | Requirement that blocks it |
|---|---|---|---|
| `ordered-float` | 2.10.1 | 3.9.2, 4.6.0 | `crates/integration_tests/Cargo.toml` `ordered-float = "2.10.1"` (4.6.0 was already locked; 3.9.2 came in with this refresh) |
| `socket2` | 0.5.10 | 0.6.5 | `volo` 0.10.7 `socket2 = "^0.5"` (HMS catalog through `volo-thrift`) |
| `unicode-width` | 0.1.14 | 0.2.3 | `subst` 0.3.8 `^0.1.9` |
| `wasite` | 0.1.0 | 1.0.2 | `whoami` 1.6.1 `^0.1` (sqlx 0.8 MySQL/Postgres) |
| `webpki-roots` | 0.26.11 | 1.0.11 | `sqlx-core` 0.8.6 `^0.26` |
| `whoami` | 1.6.1 | 2.1.3 | `sqlx-mysql` 0.8.6 `^1.2.1` |
| `windows-sys` | 0.48.0 | 0.52.0, 0.61.2 | `etcetera` 0.8.0 `^0.48` (sqlx 0.8) |
| `windows-targets` and the seven `windows_*` target crates | 0.48.5 | 0.52.6 | `windows-sys` 0.48.0 |

Some refusals were only transient. `darling`/`darling_core`/`darling_macro` 0.23.0 -> 0.24.1 and
`synstructure` 0.13 -> 0.14 were refused at first (`serde_with_macros` 3.21.0 requires darling
`^0.23`). When `serde_with`/`serde_with_macros` moved to RePark's 3.24.0, they took darling 0.24.1
with them, and the 0.23.0 line left the lock. The `icu_*` family was refused one crate at a time
(`~2.2.0` pins) and then moved together through its parent `icu_normalizer` 2.2.0 -> 2.4.0. The
wasm-bindgen family (`=` pins) moved in the group phase.

## Audit before -> after

Both tools read the same advisory DB (`3eebb903`, 2026-11-28). "Before" is the lock at
`b6e578dc4`, "after" is this branch.

**`cargo audit`** (lock-based; it counts every package in the lock, including ones that no feature
set builds). Exit 1 before, exit 1 after.

| Before | ID(s) | After |
|---|---|---|
| `thrift` 0.17.0 vuln | RUSTSEC-2026-0435 | cleared (0.23.0 through `parquet` 58.4.2) |
| `zstd` 0.13.3 vuln | RUSTSEC-2026-0391 | cleared (0.13.4, plus 0.14.3 for `compression-codecs`) |
| `zstd-safe` 7.2.4 vuln x2 + unsound x10 | RUSTSEC-2026-0398, -0403; unsound -0395..-0397, -0399..-0402, -0404..-0406 | cleared (7.4.0, plus 8.2.0) |
| `zstd-sys` 2.0.16 vuln | RUSTSEC-2026-0410 | cleared (2.1.2, still bundling zstd 1.5.7) |
| `url` 2.5.8 vuln | RUSTSEC-2026-0592 | cleared (2.5.9) |
| `quinn-proto` 0.11.18 vuln x2 | RUSTSEC-2026-0523, -0524 | cleared (0.11.19) |
| `quinn-udp` 0.5.15 vuln | RUSTSEC-2026-0538 | cleared (0.5.16) |
| `arrow-data` 58.4.0 unsound | RUSTSEC-2026-0442 | cleared (58.4.2) |
| `parquet` 58.4.0 unsound | RUSTSEC-2026-0595 | cleared (58.4.2) |
| `rustix` 1.1.4 unsound | RUSTSEC-2026-0486 | cleared (1.1.6) |
| `pin-utils` 0.1.0 unmaintained | RUSTSEC-2026-0441 | cleared (no longer in the lock) |
| `chacha20` 0.10.1 yanked | - | cleared (0.10.2) |
| `clipboard-win` 5.4.1 yanked | - | cleared (5.4.2, step 3) |
| `libsqlite3-sys` 0.30.1 vuln | RUSTSEC-2026-0459 | **remains**, needs a manifest change |
| `quick-xml` 0.37.5 / 0.38.4 / 0.39.4 vuln x2 each | RUSTSEC-2026-0194, -0195 | **remains**, needs a manifest change, already ignored in `deny.toml` |
| `chrono` 0.4.45 unmaintained | RUSTSEC-2026-0543 | **remains**, no fixed release |
| `chrono-tz` 0.10.4 unmaintained | RUSTSEC-2026-0555 | **remains**, no fixed release |
| `humantime` 2.4.0 unmaintained | RUSTSEC-2026-0542 | **remains**, no fixed release |

Totals: 16 vulnerability findings (12 IDs) -> 7 (3 IDs). 4 unmaintained -> 3. 13 unsound -> 0.
2 yanked -> 0. The 2026-11-28 external review counted 15 findings across 11 IDs from an older
cached DB. The fresh DB adds `url` (RUSTSEC-2026-0592, published 2026-11-20) and the `parquet`
unsound advisory (RUSTSEC-2026-0595, published 2026-11-23).

**`cargo deny check advisories`** (what `.github/workflows/audit.yml` runs; it walks the
feature-resolved graph and applies the `deny.toml` ignores and `unmaintained = "workspace"`).
Exit 1 before, **exit 1 after**.

- Before: 9 errors (RUSTSEC-2026-0543 chrono unmaintained, -0595, -0391, -0398, -0403, -0410,
  -0435, -0459, -0592) and 2 yanked warnings.
- After: 2 errors (RUSTSEC-2026-0543 chrono unmaintained, RUSTSEC-2026-0459 libsqlite3-sys).
  No warnings.
- cargo-deny never flagged `quinn-*`: no feature set of any workspace member builds them, so
  they appear only in the lock (`cargo tree --workspace --all-features --target all -i quinn`
  prints nothing).

**CI status today:** the scheduled `Security audit` workflow has failed every night since
2026-10-26. That was the last successful run, out of the 200 most recent runs checked. This
refresh does not turn it green. The two errors left need either the manifest changes below or
owner-approved ignores. This unit added no ignores.

## Residual findings: disposition

| ID | Crate (locked) | Reached from | Feature / target | Reachable from fork code? | Fix |
|---|---|---|---|---|---|
| RUSTSEC-2026-0459 | `libsqlite3-sys` 0.30.1 (bundled SQLite) | `sqlx` `sqlite` feature in the **dev-dependencies** of `iceberg-catalog-sql` and `iceberg-catalog-loader` | all targets, dev/test only | **No** in shipped code. The library `iceberg-catalog-sql` enables only sqlx `any`, and the consumer picks the driver. `cargo tree -e normal,build -i libsqlite3-sys` across the whole workspace with all features prints nothing. Tests open only databases they create in temp dirs, so no `-wal` file from a less trusted party is ever opened. | `sqlx` 0.9.1 (`sqlx-sqlite` 0.9.1 allows `libsqlite3-sys <0.41`). Manifest change, see below. |
| RUSTSEC-2026-0194, -0195 | `quick-xml` 0.37.5 | `reqsign` 0.16.5 <- `iceberg-storage-opendal` (`opendal-s3`) | optional storage, S3 request signing (STS/IMDS XML replies) | Optional, not in the core default graph (`cargo tree -p iceberg -e normal -i quick-xml@0.37.5` matches nothing). Parses replies from AWS endpoints, not attacker-supplied documents. | `reqsign` >= 0.20 / `opendal` 0.59 (manifest) |
| RUSTSEC-2026-0194, -0195 | `quick-xml` 0.38.4 | `opendal` 0.55.0 <- `iceberg-storage-opendal` | optional storage, S3 service XML (list/error bodies) | Optional, same exposure as above (object-store server replies) | `opendal` 0.59.x (manifest) |
| RUSTSEC-2026-0194, -0195 | `quick-xml` 0.39.4 | `object_store` 0.13.2 `aws`/`gcp`/`http` features, enabled **only by `datafusion-cli`** (`iceberg-playground` binary) | playground binary | Not reachable from any library crate's own features. It shows up under other crates only through workspace feature unification. | `object_store` 0.14 needs a DataFusion family bump (datafusion 54 requires `^0.13`) |
| RUSTSEC-2026-0543 | `chrono` 0.4.45 (unmaintained) | direct workspace dependency, core default graph, plus arrow | all | Yes, it is used everywhere, but this is an unmaintained notice and no vulnerability is filed. 0.4.45 is the latest release. | none available |
| RUSTSEC-2026-0555 | `chrono-tz` 0.10.4 (unmaintained) | `arrow-array` 58.4.2, `datafusion-functions`, `orc-rust` (core default graph through `orc-rust`/`parquet-variant`) | all | Yes, transitively. Unmaintained only. cargo-deny does not fail on it (`unmaintained = "workspace"`). | none available |
| RUSTSEC-2026-0542 | `humantime` 2.4.0 (unmaintained) | `object_store` (datafusion), `sqllogictest` | DataFusion integration, sqllogictest | Not in the `iceberg` core graph. Unmaintained only. cargo-deny does not fail on it. | none available |

### Proposed ignores for the owner (NOT added)

RePark's `deny.toml` / `.cargo/audit.toml` at `862d7155a` already ignore RUSTSEC-2026-0194, -0195,
-0542, -0543 and -0555. The fork ignores only -0194 and -0195. Proposals:

1. **RUSTSEC-2026-0543 (chrono unmaintained).** Needed for `cargo deny` to pass, because chrono
   is a direct workspace dependency. Exposure: none beyond "no upstream maintainer". No
   vulnerability is filed and Arrow itself depends on chrono. Revisit trigger: a CVE against
   chrono, or Arrow adopting a successor.
2. **RUSTSEC-2026-0459 (libsqlite3-sys), only if the sqlx 0.9 bump is not approved.**
   Exposure: dev/test only, as the table above shows, and the trigger (opening a `-wal` pair
   written by a less trusted party) cannot happen in the test suite. Revisit trigger: the sqlx
   0.9 bump, or any non-dev crate enabling sqlx `sqlite`. The manifest bump is the better fix.
3. -0542 / -0555 do not need ignoring for `cargo deny` (they are transitive). They show up only
   as `cargo audit` warnings, which do not fail `cargo audit` either.

With (1) and (2) added, `cargo deny check advisories` would pass on this lock. I inferred that from
the after-run output above: those are the only two errors. I did not run it with the ignores
added.

## Manifest changes that would be needed (NOT made)

| Change | Clears | Notes |
|---|---|---|
| `Cargo.toml` `sqlx = { version = "0.9.1", default-features = false }`, and both `sqlx = { version = "0.8.1", ... }` entries in `crates/catalog/sql/Cargo.toml` -> `"0.9.1"` | RUSTSEC-2026-0459. It also drops the `webpki-roots` 0.26, `whoami`/`wasite`, and `windows-sys` 0.48 lines (through `etcetera`) | `sqlx` 0.9 declares rust-version 1.94 (= fork MSRV). It is a minor-version bump of a 0.x crate, so the SQL catalog API needs checking. |
| `Cargo.toml` `opendal = "0.59"`, plus `reqsign` `0.16.3` -> `0.20` in `crates/storage/opendal/Cargo.toml` (both entries) | RUSTSEC-2026-0194/-0195 on 0.37.5 and 0.38.4 | On the index, `reqsign-aws-v4` 3.5.0 and `opendal-service-s3` 0.59.5 require `quick-xml ^0.42`. These are API-breaking upstream releases, so this is a storage-crate port, not a lock refresh. |
| DataFusion family bump past 54 (so `object_store` reaches 0.14) | RUSTSEC-2026-0194/-0195 on 0.39.4 | Same scope as the 2026-08-05 DF54 bump. Only the playground is affected. |
| Optional floors: `zstd = "0.13.4"`, `url = "2.5.9"`, `parquet = "58.4.2"` and `arrow-* = "58.4.2"` | Stops a downstream resolver from picking the vulnerable versions | Not needed for the fork lock (the current requirements already admit the fixed versions). RePark already resolves them. |
| Optional cleanup: remove the workspace entry `thrift = "0.17.0"` | nothing | No workspace member uses it (`grep thrift */Cargo.toml` finds only `volo-thrift`), so it constrains nothing. `parquet` 58.4.2 now pulls `thrift` 0.23.0. |
| Optional: `crates/integration_tests/Cargo.toml` `ordered-float = "4"` | nothing (no advisory) | Would drop the 2.10.1 line |

None of these is required for this lock-only change.

## Notable version moves and whether they reach fork behavior

- `parquet` 58.4.2 now refuses to write bloom filters when Parquet encryption is on
  (RUSTSEC-2026-0595). The fork never configures Parquet encryption: `grep` for
  `FileEncryptionProperties` / `with_file_encryption` finds nothing in `crates/`. The fork's own
  writers are unaffected.
- `url` 2.5.9 changes more than `Url::origin()` (RUSTSEC-2026-0592). It also changes the
  **path percent-encode set**. In url 2.5.8, `src/parser.rs` defined `PATH` as `FRAGMENT` plus `#`,
  `?`, `{` and `}`. In 2.5.9 it is `QUERY` plus `?`, `^`, `` ` ``, `{` and `}`. The net effect is
  that `^` in a path is now encoded as `%5E`. I checked this by diffing the two registry sources.
  That does reach fork code. `crates/storage/opendal/src/azdls.rs:313` stores `url.path()` (the
  *encoded* path), and `azdls_resolve` (`azdls.rs:122-123`) then cuts the relative path off the
  *raw* string, using the encoded path's length. Every encoded character makes the cut start
  earlier. The Critic reproduced it with a temporary test on
  `abfss://myfs@myaccount.dfs.core.windows.net/dir^x/file.parquet`: at url 2.5.9 the relative path
  comes out as `et/dir^x/file.parquet`, and at url 2.5.8 the same test passes. A space in the path
  gives the wrong result at both versions, so the defect predates this refresh, and url 2.5.9 adds
  `^` to the characters that trigger it. url stays at 2.5.9: RePark already ships it, and going
  back would bring back RUSTSEC-2026-0592. The fix is its own unit, see "Found, not fixed".
  The fork never calls `.origin()`, so the advisory's own change does not reach it.
- `thrift` 0.17.0 -> 0.23.0 does not reach the fork's Parquet read/write paths. In parquet 58.4.2,
  the footer and page-header encode and decode go through parquet's own thrift implementation
  (`parquet::file::metadata::thrift`, the internal `parquet_thrift` module). The `thrift` crate is
  imported only by the deprecated `parquet::format` module (`src/format.rs`, due for removal in
  59.0.0), by `src/thrift.rs` (the `TCompact*` protocol re-exports), by the
  `From<thrift::Error>` impl in `src/errors.rs`, and by the `parquet-layout` bin. The fork uses none of
  `parquet::format`, `parquet::thrift` or `TCompact*`: `grep` over `crates/` finds nothing. The HMS
  catalog uses `volo-thrift`, not the `thrift` crate.
- `zstd-sys` stays on the bundled zstd C library 1.5.7. Without the settle phase it would have
  drifted to 2.2.0 (zstd 1.6.0), a version RePark does not ship.
- `aws-sdk-glue` 1.158.0 -> 1.182.0 and `aws-sdk-s3tables` 1.62.0 -> 1.76.0 are RePark's versions.
  The offline suite covers the Glue and S3 Tables clients only through their non-Docker tests (see
  the Docker list below).

## Gates (same machine, same `target/`, `taskset -c 16-31`, `CARGO_BUILD_JOBS=8`, test threads 8)

| Gate | Old lock (`b6e578dc4`) | New lock |
|---|---|---|
| `cargo test --workspace --exclude iceberg-sqllogictest --no-fail-fast -- --test-threads 8` | exit 101. 158 targets, 6538 passed / 44 failed / 37 ignored | exit 101. 158 targets, 6538 passed / 44 failed / 37 ignored |
| of which `iceberg` lib (`unittests src/lib.rs`) | 4690 passed / 0 failed / 9 ignored | 4690 passed / 0 failed / 9 ignored |
| of which `iceberg-datafusion` lib | 464 passed / 0 failed / 5 ignored | 464 passed / 0 failed / 5 ignored |
| `cargo fmt --all -- --check` | - | exit 0 |
| `cargo clippy --all-targets --all-features --workspace -- -D warnings` (includes `iceberg-sqllogictest`; `protoc` is installed) | - | exit 0 |
| `cargo check --workspace --no-default-features` | - | exit 0 |
| `make check-msrv` (`cargo +1.94 check --workspace`; toolchain 1.94 was already installed) | - | exit 0 |
| `make check-rust-file-size` / `check-comment-blocks` / `check-agent-artifacts` / `check-matrix-anchors` | - | exit 0 each |
| `taplo check` / `cargo machete` | - | exit 0 / exit 0 |
| `typos` | - | exit 0 (after a spelling fix in the new script) |

**No test changed result between the two locks.** I compared the old and new runs per target
with a log parser, on the target set, passed/failed/ignored counts and the names of failing tests.
The only "difference" was a parse artifact: one HMS line interleaved with a `volo_thrift` ERROR log
line. Both logs show `0 passed; 12 failed` with the same 12 names.

### Targets that need Docker (failed in both runs for that reason, identical sets)

| Target (`-p ... --test ...`) | Old lock passed / failed | New lock passed / failed |
|---|---|---|
| `iceberg-catalog-glue --test glue_catalog_test` | 0 / 14 | 0 / 14 |
| `iceberg-catalog-hms --test hms_catalog_test` | 0 / 12 | 0 / 12 |
| `iceberg-catalog-rest --test rest_catalog_test` | 0 / 9 | 0 / 9 |
| `iceberg-integration-tests --test conflict_commit_test` | 0 / 1 | 0 / 1 |
| `iceberg-integration-tests --test read_evolved_schema` | 0 / 1 | 0 / 1 |
| `iceberg-integration-tests --test read_positional_deletes` | 0 / 1 | 0 / 1 |
| `iceberg-storage-opendal --test file_io_s3_test` | 2 / 6 | 2 / 6 |

I checked all 44 failure bodies in each run. 37 are `Connection refused` / os error 111 /
`DispatchFailure` against localhost:5001 (Glue moto), :9083 (HMS), :8181 (REST) or :9000
(RustFS). Six are opendal `send http request` failures against `localhost:9000`. One is
`rest_catalog_test::test_get_non_exist_namespace`, whose assertion on the error text fails
because no REST server answers. The failing-test names match exactly between the two runs. A
skip is not a pass: these targets still need a `make test` run with Docker before anyone claims
the new lock is green for the service-bound suites.

### Found, not fixed

1. **AzDLS relative path is cut from the raw string using the encoded path's length
   (`crates/storage/opendal/src/azdls.rs:122-123`, fed by `url.path()` at `:313`).** Any character
   that `url` percent-encodes in a path shifts the cut. The relative path loses leading characters
   and picks up the end of the host instead: the Critic's case returned `et/dir^x/file.parquet`.
   It predates this refresh (a space fails at both locks). **Added by this refresh:** url 2.5.9
   puts `^` in the path encode set, so `^` in an `abfs[s]://` or `wasb[s]://` path now fails
   too, where it worked at url 2.5.8. Likely fix: derive the relative path from the raw string
   after the authority, the way `s3_relative_path` (`crates/storage/opendal/src/s3.rs:168`)
   does through `scheme_relative_path`, rather than from the length of `url.path()`. That needs a
   regression test with `^`, a space and a `%`-escape in the path. Java parity is NOT claimed:
   nobody checked Java's `ADLSLocation` against bytecode. Scope: its own unit. Not fixed here.

2. **Lib tests leave a tree under the crate directory (pre-existing).** Running the `iceberg`
   lib tests creates an untracked `crates/iceberg/s3:/interop-bucket/...` directory tree
   (`manage_snapshots`, `update_partition_spec`, `update_schema`). The interop-fixture tests
   appear to commit against the local filesystem with `s3://interop-bucket/...` metadata
   locations. It happens at both locks. I removed it after the runs and did not commit it. It is
   worth a separate unit, because a test writes outside its temp dir.

## CI job: `.github/workflows/consumer_lock.yml` (separate commit, droppable)

**Design (a): align to RePark main's `Cargo.lock`**, fetched from
`raw.githubusercontent.com/TRO-Wolf/repark/<ref>/Cargo.lock` (public, no token). The
`workflow_dispatch` input `consumer_ref` defaults to `main`. Why (a) over (b) (`cargo update` to
latest compatible):

- (a) tests what production ships. RePark's lock is the dependency set RePark builds against
  the fork. (b) tests whatever crates.io has that day, which neither the fork nor RePark resolves,
  so a (b) failure would not mean anything about production.
- (a) is robust to RePark resolving versions the fork's manifests cannot accept. Each package is
  a separate `cargo update --precise`. A refusal is logged as `REFUSED` / `STILL-REFUSED` and
  listed in the step summary, and it never fails the job (the script exits 0 after any number of
  refusals). Only a failed fetch, an unparsable lock or a failed test fails the job.
- (a) also catches drift the other way. When RePark repins to a newer fork rev or bumps its own
  lock, the next weekly run tests the fork's current main against it.

Job: ubuntu-latest, pinned action SHAs copied from `ci.yml` (`actions/checkout@de0fac2e...`,
`swatinem/rust-cache@e18b4977...`), `permissions: contents: read`, `persist-credentials: false`,
weekly cron `29 5 * * 3` (Wednesday; clear of audit/stale 00:00 daily, codeql Monday 04:16 and
interop Saturday 06:43), plus `workflow_dispatch`, and `timeout-minutes: 120`. Tests:
`cargo test --locked -p iceberg --lib` and `cargo test --locked -p iceberg-datafusion --lib`, with
no Docker and no protoc. `--locked` makes the tests fail if the aligned lock is inconsistent.
`rust-cache` runs after alignment, so its key follows the aligned lock.

### Local dry run of the job's script logic (2026-11-29)

I ran it in a clean `git archive HEAD` copy with the workflow's own commands: `curl` of
`TRO-Wolf/repark/main/Cargo.lock`, then
`python3 -I scripts/align_lock_to_consumer.py --consumer-lock ... --report ...`, then
`cargo metadata --locked`:

```
align exit 0
metadata --locked ok
real    6m9.774s
consumer lock identical to 862d7155a   (RePark main == 862d7155afd0, 2026-11-28T01:45:38Z)
OFF-CONSUMER redox_syscall 0.9.5 (was ['0.5.18', '0.9.1'])
STILL-REFUSED ordered-float 2.10.1 -> 4.6.0
STILL-REFUSED socket2 0.5.10 -> 0.6.5
STILL-REFUSED unicode-width 0.1.14 -> 0.2.3
STILL-REFUSED wasite 0.1.0 -> 1.0.2
STILL-REFUSED webpki-roots 0.26.11 -> 1.0.11
STILL-REFUSED whoami 1.6.1 -> 2.1.3
STILL-REFUSED windows-sys 0.48.0 -> 0.61.2
STILL-REFUSED windows-targets 0.48.5 -> 0.52.6
STILL-REFUSED windows_{aarch64_gnullvm,aarch64_msvc,i686_gnu,i686_msvc,x86_64_gnu,x86_64_gnullvm,x86_64_msvc} 0.48.5 -> 0.52.6
SUMMARY  aligned=154 refused=15 off_consumer=1
```

The dry-run lock is byte-identical to this branch's `Cargo.lock` except `clipboard-win` (5.4.1
there, 5.4.2 here, the step 3 fix the job does not apply). So the job's test step would run the
exact versions this ledger's new-lock test row ran: `iceberg` lib 4690 passed, `iceberg-datafusion`
lib 464 passed. The alignment took about 6 minutes locally on a warm index, and about 25 minutes
for the first run while the machine was under heavy load. I have not measured it on a hosted
runner, and I could not run GitHub Actions here.

## Files touched

- Lock side: `Cargo.lock`, this ledger, and `.typos.toml`. In `.typos.toml`, `typos` flagged two
  crate names in the changed-package table, `flate2` and `writeable`. The first round
  allowed both words repo-wide. The second round replaces that with one `extend-ignore-re`, which
  only skips the two names when they appear exactly as `` `flate2` `` or `` `writeable` `` in
  backticks. A bare `writeable` anywhere still fails `typos`.
- CI side, droppable on its own: `.github/workflows/consumer_lock.yml`,
  `scripts/align_lock_to_consumer.py`, `scripts/align_lock_to_consumer_test.py`, the Makefile target
  `check-lock-align-script` (part of `make check`), and the matching `AGENTS.md` lines (the
  workflow list and the `make check` description).
- No `Cargo.toml` changed.
