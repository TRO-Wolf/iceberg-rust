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

# Ledger — AZDLS-OPERATOR-CACHE-KEY-1: the Azure operator cache key is the whole parsed location

**Ledger id:** `AZDLS-OPERATOR-CACHE-KEY-1-2026-11-29`
**Branch:** `fix/azdls-operator-cache-key`, based on `origin/main` `16e88d67f`, where #390
(AZDLS-RELATIVE-PATH-1) is merged. The unit was first cut from `7f85b1abda10d176e19b7f40cb65c568f7be26ba`, the #390 branch tip.
`crates/storage/opendal` is byte-identical at the two commits (`git diff 7f85b1abda10d176e19b7f40cb65c568f7be26ba 16e88d67f --
crates/storage/opendal` is empty), so the proof and mutant runs on `7f85b1abda10d176e19b7f40cb65c568f7be26ba` hold for the new base.
**Matrix:** row R131 (FileIO), status unchanged (✅); dated line and three found-not-fixed items added.
**Files:** `crates/storage/opendal/src/azdls.rs`, `crates/storage/opendal/src/lib.rs`,
`scripts/check_rust_file_size.py` (the `lib.rs` ceiling goes down from 1939 to 1934, as the
checker requires when a file shrinks), `docs/parity/GAP_MATRIX.md`, this ledger. No `Cargo.toml`,
`Cargo.lock` or `deny.toml` change. `crates/storage/` has no `map.md`.

## 1. Defect

`OpenDalStorage::create_operator` (`lib.rs`, the `OpenDalStorage::Azdls` arm) resolved the
location with `azdls_resolve` and cached the finished `Operator` under `resolved.filesystem`, the
filesystem (container) name only. But `azdls_config_build` reads more than the filesystem from the
location. When `config.endpoint` is `None`, it sets the endpoint to `path.as_endpoint()`, which is
`<http scheme>://<account>.dfs.<endpoint suffix>`.

`match_path_with_config` checks the account only when `config.account_name` is `Some`, and checks
the suffix only when `config.endpoint` is `Some`. So, with no configured endpoint:

- with no configured account, `abfss://fs@accounta…` and then `abfss://fs@accountb…` used one
  operator, whose endpoint is account A's;
- with a configured account, `…@myaccount.dfs.core.windows.net` and then
  `…@myaccount.dfs.core.chinacloudapi.cn` used one operator, whose endpoint is the public cloud.

Every read, write, list and delete of the second location went to the first account or cloud.
Production I/O reaches this through every `Storage` method in `storage_impl.rs`, which all call
`create_operator`.

### 1.1 Proof on the unfixed code

The tests in §4 ran against the production code of `7f85b1abda10d176e19b7f40cb65c568f7be26ba`, which has the same
`crates/storage/opendal` content as `16e88d67f`. They call
`OpenDalStorage::create_operator`, the production entry. The endpoint comes from the operator's
`Debug` text: OpenDAL 0.55.0 `AzdlsCore`'s `Debug` prints `endpoint`
(`services/azdls/core.rs`, `impl Debug for AzdlsCore`), and every layer `Debug` prints its inner
accessor. No network I/O happens.

`cargo test -p iceberg-storage-opendal --all-features --lib`: **2 red out of 77**.

```
test azdls::tests::test_azdls_operator_cache_separates_endpoint_suffixes_for_one_account ... FAILED
test azdls::tests::test_azdls_operator_cache_separates_accounts_in_same_filesystem ... FAILED
…separates_endpoint_suffixes_for_one_account' panicked at crates/storage/opendal/src/azdls.rs:917:9:
  left: "https://myaccount.dfs.core.windows.net"
 right: "https://myaccount.dfs.core.chinacloudapi.cn"
…separates_accounts_in_same_filesystem' panicked at crates/storage/opendal/src/azdls.rs:898:9:
  left: "https://accounta.dfs.core.windows.net"
 right: "https://accountb.dfs.core.windows.net"
test result: FAILED. 75 passed; 2 failed
```

The `left` value is the endpoint of the operator the cache returned for the second location. It is
the first location's endpoint. The defect is real.

## 2. Java oracle

### 2.1 Artifacts

Copied from the AZDLS-RELATIVE-PATH-1 unit directory into this unit's scratch directory:

| Artifact | sha256 |
|---|---|
| `iceberg-azure-1.10.0.jar` | `52ed0d2c1c784840eee4874afe827086770b92d6111aee39eabf2485bd3f5062` |
| `iceberg-azure-1.11.0.jar` | `4b42a12f522bbb95053f6b4a7b06d724a51f3b9b4e988edc310148080ef05347` |
| `iceberg-azure-1.12.0.jar` | `62be437a171d7def2805e8cb33d6c9a70ea7fa93cfaf8d6390479a41d3981057` |

Decoded with `javap -c -p -constants`; bootstrap arguments with `javap -v -p`.

### 2.2 1.10.0 `ADLSFileIO`: a new client per call, no cache

Instance fields: `azureProperties`, `metrics`, `properties`, `vendedAdlsCredentialProvider`. The
only shared object is `static final HttpClient HTTP` (`static {}` offsets 8-11,
`HttpClient.createDefault`). There is no map of clients.

`fileClient(String)` (offsets 0-18): `new ADLSLocation(loc)`, `client(location)`, then
`getFileClient(location.path())`. `client(ADLSLocation)`:

```
 0: new DataLakeFileSystemClientBuilder
 7: getstatic HTTP ; 10: invokevirtual httpClient
14: aload_1 ; 15: invokevirtual ADLSLocation.container()
24: invokedynamic accept            // bootstrap #488: DataLakeFileSystemClientBuilder.fileSystemName
29: invokevirtual Optional.ifPresent
32-59: vended credential provider -> addPolicy(new VendedAzureSasCredentialPolicy(location.host(), …))
62: getfield azureProperties ; 66: aload_1 ; 67: invokevirtual ADLSLocation.host()
71: invokevirtual AzureProperties.applyClientConfiguration(String, DataLakeFileSystemClientBuilder)
75: invokevirtual DataLakeFileSystemClientBuilder.buildClient
78: areturn
```

`ADLSLocation.<init>` (offsets 44-120): `host` is the whole authority after `container@`, for example
`myaccount.dfs.core.windows.net`. It holds the account, the storage service and the endpoint
suffix.

### 2.3 `AzureProperties.applyClientConfiguration(String host, builder)` (1.10.0)

```
 17: getfield adlsSasTokens ; 21: aload_1 ; 22: Map.get(host)      -> 44: builder.sasToken
 51: getfield namedKeyCreds                                         -> 90: builder.credential(shared key)
 97: getfield token                                                -> 127: builder.credential(token)
134: new DefaultAzureCredentialBuilder                             -> 145: builder.credential
149: getfield adlsConnectionStrings ; 153: aload_1 ; 154: Map.get(host)
164-176: non-empty -> builder.endpoint(connectionString)
183: aload_2 ; 184: aload_1
185: invokedynamic makeConcatWithConstants   // recipe "https://\u0001"
190: builder.endpoint("https://" + host)
```

The constructor fills `adlsSasTokens` with `PropertyUtil.propertiesWithPrefix(props,
"adls.sas-token.")` (offsets 20-25) and `adlsConnectionStrings` with prefix
`"adls.connection-string."` (offsets 30-35). Both maps are keyed by host.

So in 1.10.0 everything the client build reads from the location is the container and the host.
The endpoint is `https://<host>` unless a per-host connection string exists. The scheme does not
change the endpoint: `abfs` and `abfss` both get `https`.

### 2.4 1.11.0 and 1.12.0: a client cache keyed `host/container`

Both add `private volatile transient Map<String, DataLakeFileSystemClient> clientCache`.
`client(ADLSLocation)` in 1.11.0:

```
 0-27: lazy init under monitorenter: clientCache = Maps.newConcurrentMap()
35: aload_1 ; 36: ADLSLocation.host()
39: aload_1 ; 40: ADLSLocation.container() ; 43: ldc "" ; 45: Optional.orElse
51: invokedynamic makeConcatWithConstants    // recipe "\u0001/\u0001"
56: astore_2                                  // key = host + "/" + container
58: getfield clientCache ; 61: aload_2
64: invokedynamic apply                       // this::buildClient(location)
69: Map.computeIfAbsent(key, …)
```

`buildClient(ADLSLocation)` (offsets 21-99) is the 1.10.0 `client` body: `fileSystemName(container)`
and `applyClientConfiguration(host, builder)`. So the cache key holds exactly the location fields
the build reads. The 1.11.0 and 1.12.0 `ADLSFileIO` listings are identical after constant-pool
indexes are removed (`diff` of the two outputs with `#<n>` stripped: 0 lines). Both `AzureProperties`
endpoint recipes are `https://\u0001`.

### 2.5 What the fork must do

Java routes each location by its own host and container, in every version. 1.10.0 has no cache to
get wrong. 1.11.0+ keys its cache on the same fields its build reads. No Java version shares one
client between two hosts. There is no owner choice here: the fork must key on every location
field its own build reads.

## 3. Fix

The build input is `AzureStoragePath { scheme, filesystem, account_name, endpoint_suffix }`.
`azdls_config_build(config, &AzureStoragePath)` reads `path.filesystem` always, and
`path.as_endpoint()` (scheme's http scheme, account, suffix) when `config.endpoint` is `None`. The
only other input is `config`, which is fixed for the life of one `OpenDalStorage`. So the fix keys
the cache on the `AzureStoragePath` value itself:

1. `OperatorCache` becomes `OperatorCache<K = String>`. The `String` default keeps S3, GCS, OSS,
   FS and memory unchanged. `get_or_insert_with` takes `key: K` with `K: Eq + Hash`.
2. `AzureStoragePath` and `AzureStorageScheme` derive `Eq` and `Hash` (and the path derives
   `Clone`). `AzureStoragePath` becomes `pub(crate)` so `lib.rs` can name it.
3. The `Azdls` variant holds `OperatorCache<AzureStoragePath>`. The factory builds it with
   `operator_cache_from_config(config)`, so the list-stat knob is kept.
4. `AzdlsResolved::cached_operator(config, cache)` does
   `cache.get_or_insert_with(self.path.clone(), || azdls_config_build(config, &self.path))`. The
   key and the build input are the same value, in one expression.
5. `AzdlsResolved.filesystem` and `AzdlsResolved::build_operator` are removed. The test helper
   `azdls_create_operator` calls `azdls_config_build` directly.

**Why the key is complete.** The build takes `&AzureStoragePath` and the storage's fixed config,
and nothing else. The key is that struct, with derived `Eq` and `Hash`. A field added to the struct
enters the key with no other change. A path fact the build reads must go through that struct,
because the build has no other parameter. Only a change to the build's signature can add an input
outside the key, and that change is visible in review.

**Cost.** When `config.endpoint` is `Some`, the build ignores the account, the suffix and the
scheme, so the key holds more than the build needs. One storage then can build more than one
operator for one endpoint, one per account or suffix in use. They have the same config, so the
result is the same. This is the cost of a key that cannot be incomplete.

The scheme is in the key, but no test can change it. `match_path_with_config` rejects a location
whose scheme is not the storage's configured scheme, and each `OpenDalStorage::Azdls` has one
configured scheme and its own cache (§4, M4).

Doc comments that the change made false are removed: the `filesystem` field doc, the "key on
`filesystem`" paragraph of `AzdlsResolved`, the `operator_cache` field doc on the `Azdls` variant,
the "Key by filesystem name" line in `create_operator`, and "AzDLS filesystem" in the
`OperatorCache` doc. No comment was added.

## 4. Tests

All new tests are in `azdls.rs` `mod tests`. Each builds an `OpenDalStorage::Azdls` with no
configured endpoint and calls `create_operator`, the production entry. The cache is shared with
the test through `OperatorCache::clone`, so the test reads the entry count.

| Test | Risk pinned | On the unfixed code (`16e88d67f` crate content) |
|---|---|---|
| `test_azdls_operator_cache_separates_accounts_in_same_filesystem` | accounts A and B, same filesystem, no configured account | **red**: B gets `https://accounta.dfs.core.windows.net` |
| `test_azdls_operator_cache_separates_endpoint_suffixes_for_one_account` | one configured account, public cloud then `core.chinacloudapi.cn` | **red**: China location gets `https://myaccount.dfs.core.windows.net` |
| `test_azdls_operator_cache_separates_endpoint_suffixes_without_configured_account` (round 2, Critic S4-1) | no configured account, public cloud then `core.chinacloudapi.cn` | not run on the unfixed tree; red under M5r2, the old filesystem-only key (§4.1) |
| `test_azdls_operator_cache_never_serves_a_location_with_another_scheme` | `abfs` location on an `abfss` storage after an `abfss` hit | green by design: the scheme check rejects it, cache stays at 1 entry |
| `test_azdls_operator_cache_reuses_operator_for_same_location_tuple` | repeat locations in one tuple (different paths, `?`/`#`, the filesystem root) hit one operator | green by design: the old key over-shared, it did not under-share |

Each asserts the endpoint string, operator identity (`Arc::ptr_eq` on `Operator::inner`) and the
cache entry count.

**`abfs` vs `abfss`.** They give different endpoints (`http` vs `https`, pinned by the existing
`test_azure_storage_path_endpoint`). They cannot meet in one cache: one storage has one configured scheme and
rejects the other. The scheme test pins that. It is not red on old code, and it is not meant to be.

**Cache hit.** The repeat test cannot be red on old code, because the old key was coarser. It
guards the fix against over-keying and against bypassing the cache (M6 below). The existing
`lib.rs` test `test_operator_cache_reuses_operator_for_same_azdls_filesystem` (configured account
and endpoint) is unchanged and still green.

### Red-on-old and green

- Round-1 tests on `7f85b1abda10d176e19b7f40cb65c568f7be26ba` production code: **2 red out of 77** (§1.1).
- Fixed code: **77 passed** in round 1, **78 passed** in round 2 (one test added).
- Fixed code, `--no-default-features --features opendal-azdls`: 34 passed.

### Mutants

Applied one at a time to the fixed `azdls.rs` with a harness that hard-fails when its anchor does
not match exactly once, restores the file, and checks it with `cmp`. Population: the full
`iceberg-storage-opendal --all-features --lib` suite, **77**.

| Mutant | Result | Killed by |
|---|---|---|
| M1 key drops `account_name` (`AzureStoragePath { account_name: String::new(), ..self.path.clone() }`) | 1 red out of 77 | `…separates_accounts_in_same_filesystem` |
| M2 key drops `endpoint_suffix` | 1 red out of 77 | `…separates_endpoint_suffixes_for_one_account` |
| M3 key drops `filesystem` | 1 red out of 77 | `lib.rs` `test_operator_cache_reuses_operator_for_same_azdls_filesystem` (`otherfs`) |
| M4 key drops `scheme` (constant `Abfs`) | **0 red out of 77 (survived)** | unkillable through `create_operator`; see below |
| M5 the old key: filesystem only (scheme, account and suffix blanked) | 2 red out of 77 | both `separates_*` tests |
| M6 bypass the cache (`azdls_config_build(…).map(finish_operator)`) | 5 red out of 77 | all four new tests (entry count) and the `lib.rs` reuse test |
| M7 drop the scheme check in `match_path_with_config` (not a key mutant) | 2 red out of 77 | `…never_serves_a_location_with_another_scheme`, `test_azdls_create_operator` |

M4 survives because the scheme in a resolved path always equals the storage's configured scheme,
and the cache belongs to that one storage. The field is in the key by derive, at no cost. No test
can make two paths in one cache differ only in scheme, so this assertion is not load-bearing and
is recorded as such.

### 4.1 Round 2: Critic follow-ups

Population: the full `iceberg-storage-opendal --all-features --lib` suite, **78** (baseline run
this round: 78 passed). Same hard-fail harness; after each run the file was restored and `cmp`
passed.

**S4-1.** The Critic's mutant C11 drops `endpoint_suffix` from the key only when
`config.account_name` is `None`. It survived round 1 (77/77), because the round-1 suffix test
configures an account. `…separates_endpoint_suffixes_without_configured_account` closes that gap.

| Mutant | Result | Killed by |
|---|---|---|
| C11 `if config.account_name.is_none() { AzureStoragePath { endpoint_suffix: String::new(), ..self.path.clone() } } else { self.path.clone() }` | 1 red out of 78 | `…separates_endpoint_suffixes_without_configured_account` (`left: "https://myaccount.dfs.core.windows.net"`, `right: "https://myaccount.dfs.core.chinacloudapi.cn"`) |
| M5r2 the old filesystem-only key | 3 red out of 78 | both round-1 `separates_*` tests and the new test |
| C4r2 the Azure factory arm uses `OperatorCache::default()` in place of `operator_cache_from_config(config)` | **0 red out of 78 (survived)** | none; see §6 |

Without C11 the suite is 78 passed.

## 5. Symmetry sweep: the other backends

For each backend: what the build reads from the location, and the cache key.

| Backend | Build reads from the location | Cache key | Result |
|---|---|---|---|
| S3 (`s3_config_build`) | `Url::parse(path).host_str()` → `bucket`; the endpoint, region and credentials come from `config` and the custom loader, both fixed per storage | `url.host_str()` of the same `Url::parse(path)` | complete; the scheme alias (`s3`/`s3a`/`s3n`) is not read by the build |
| GCS (`gcs_config_build`) | `host_str()` → `cfg.bucket` | `host_str()` | complete |
| OSS (`oss_config_build`) | `host_str()` → `bucket` | `host_str()` | complete |
| FS (`fs_config_build`) | nothing | `"fs"` | complete |
| Memory | nothing (the stored operator) | `"memory"` | complete |

No other backend has this defect class. No other backend changed.

## 6. Found, not fixed (named in row R131)

These come from the §2 decode. They are not cache-key defects.

- **(c) `http` endpoint for `abfs` and `wasb`.** `AzureStoragePath::as_endpoint` uses `http` for
  `abfs` and `wasb` (pinned by `test_azure_storage_path_endpoint`, "abfs uses http"). Java 1.10.0-1.12.0 always uses
  `https://<host>` (§2.3, offset 185). Changing it changes where the fork sends traffic, so it is
  for the owner to schedule.
- **(d) Per-host credentials and endpoints.** Java reads `adls.sas-token.<host>` and
  `adls.connection-string.<host>` and applies them by host (§2.3). The fork reads only global keys
  (`adls.sas-token`, `adls.account-name`, …). **Security effect:** the fork puts its one global
  `adls.sas-token` on every operator. When no endpoint is configured, that operator's endpoint is the
  location's account and suffix. So the fork sends the token to any endpoint suffix a location
  names, and to any account when no account is configured. Java 1.10.0 sends a SAS token only to a
  host that has a matching `adls.sas-token.<host>` key (offsets 17-44); other hosts fall through to
  the next credential. Java's shared-key and `adls.token` credentials are not per host (offsets
  51-127). Not examined further in this unit.
- **(e) The port is dropped.** `parse_azure_storage_endpoint` reads `url.host_str()`, which has no
  port. For `abfss://myfs@myaccount.dfs.core.windows.net:8443/a` the fork endpoint is
  `https://myaccount.dfs.core.windows.net` (round-2 probe through `create_operator`, test removed
  after the run). Java `ADLSLocation.host` is everything after `@`, port included (§2.2), so Java's
  endpoint is `https://myaccount.dfs.core.windows.net:8443`. This predates this unit. It is not a
  cache-key defect: the build does not read the port, so the key holds everything the build reads.
- **Azure factory list-stat knob not pinned (Critic S4-2).** `OpenDalStorageFactory::build` gives the
  Azure arm `operator_cache_from_config(config)`, which carries `client.list-stat-concurrency`. No
  test pins it for Azure: C4r2 (§4.1) survives 78/78. The gap predates this unit, because the old
  shared `operator_cache` binding was not pinned for Azure either. Not fixed here.
- **Also seen, not examined.** For `wasb[s]` the fork endpoint host is `<account>.dfs.<suffix>`,
  where Java passes the location host (`<account>.blob.<suffix>`) to the Data Lake builder. This unit
  makes no claim about what the Azure SDK sends for a `blob` endpoint.

## 7. Gates

| Gate | Exit |
|---|---|
| `cargo test -p iceberg-storage-opendal --all-features --lib` | 0 (77 passed round 1; 78 passed round 2) |
| `make check` (fmt, clippy `-D warnings`, taplo, machete, agent-artifact, matrix-anchor, comment-block, file-size) | 0 |
| `cargo check --workspace --no-default-features` | 0 |
| `typos` | 0 |
| `make check-matrix-anchors` | 0 |

Round 2, on `16e88d67f` plus this branch: the test gate, `make check`, `typos` and
`make check-matrix-anchors` each exit 0. `cargo check --workspace --no-default-features` was not
re-run, because round 2 changes only a test and Markdown.

Every cargo command ran under `taskset -c 16-31` with `CARGO_BUILD_JOBS=8` and
`CARGO_CACHE_AUTO_CLEAN_FREQUENCY=never`, in the worktree's own `target/`.

Extra check, not a gate: `cargo clippy -p iceberg-storage-opendal --no-default-features --features
opendal-azdls --all-targets -- -D warnings` exits 101. All three findings are in files this unit
does not touch: an unused `use super::*` in `storage_impl.rs` tests, and `is_truthy` and
`scheme_relative_path` in `utils.rs` unused when only Azure is enabled. Without `-D warnings` the
command exits 0, and none of the warnings is in a changed file.

The crate's integration targets (`tests/file_io_s3_test.rs`, `tests/file_io_gcs_test.rs`) need
Docker services and do not touch Azure. They were not run.

Not verified: any live Azure account, and the HTTP request either client sends.
