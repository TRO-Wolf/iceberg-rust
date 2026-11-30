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

# Ledger — AZDLS-HTTPS-ENDPOINT-1: a location-derived Azure endpoint always uses https

**Ledger id:** `AZDLS-HTTPS-ENDPOINT-1-2026-11-30`
**Branch:** `fix/azdls-https-endpoint`, cut from `93f2b8713`. That commit is the head of
`fix/azdls-sas-token-scope` (PR #393, not merged). Review the unit as `git diff 93f2b8713..HEAD`.
**Matrix:** row R131 (FileIO), status unchanged (✅). Residue (c) of AZDLS-OPERATOR-CACHE-KEY-1 is fixed.
**Files:**

| File | Lines before → after | Change |
|---|---|---|
| `crates/storage/opendal/src/azdls.rs` | 897 → 958 | `as_endpoint` uses `https`; `test_azure_storage_path_endpoint` covers all four schemes; two configured-endpoint guard tests |
| `crates/storage/opendal/src/azdls/properties.rs` | 860 → 890 | the wire observable moves from a proxy to a recording `HttpFetch`; one new wire test |
| `crates/storage/opendal/Cargo.toml` | 58 → 59 | `http = { workspace = true }` under `[dev-dependencies]` (owner-approved, below) |
| `Cargo.lock` | +1 line | `"http",` in the `iceberg-storage-opendal` dependency list |
| `docs/parity/GAP_MATRIX.md`, this ledger | | dated R131 sentence; this record |

`lib.rs` is not changed and stays at its 1934 ceiling. Both changed `.rs` files are under the default
ceiling of 1000. No ceiling changes. `crates/storage/` has no `map.md`.

**Dependency approval.** The owner approved this on 2026-11-30, scoped to exactly two changes:

- `http = { workspace = true }` under `[dev-dependencies]` in `crates/storage/opendal/Cargo.toml`;
- the resulting one-line `Cargo.lock` change, `"http",` in the `iceberg-storage-opendal` dependency list.

Nothing else in a manifest or lock changed. `git diff 93f2b8713 -- Cargo.lock` is that one added line.
`git diff 93f2b8713 -- deny.toml` is empty. The lock already held one `http` package, 1.5.0, through
OpenDAL and reqwest, so no package was added. `cargo deny check` passes (§7). §5.1 has why the tests
need the crate.

## 1. Defect

With no configured endpoint, `azdls_config_build` sets the endpoint to `AzureStoragePath::as_endpoint()`.
On `93f2b8713` that was `<as_http_scheme()>://<account>.dfs.<suffix>`, and `as_http_scheme` returns
`http` for `abfs` and `wasb`. So every request for an `abfs://` or `wasb://` location went to Azure in
plain text: the shared-key signature, the SAS query and the bearer token, and the data itself.

Production always takes this path. No code sets `AzdlsConfig.endpoint` from properties:

- `azdls_config_parse` reads only `adls.connection-string` (to reject it), `adls.account-name`,
  `adls.account-key`, `adls.sas-token`, `adls.tenant-id`, `adls.client-id`, `adls.client-secret` and
  `adls.authority-host`.
- `iceberg::io` has no `adls.endpoint` constant (`crates/iceberg/src/io/storage/config/azdls.rs`).
- `azdls_storage` is the only production constructor of `OpenDalStorage::Azdls`, and the factory arm
  calls it. A configured endpoint exists only when code builds the variant directly or deserializes one.

Red on old (§5.3) shows the plain-text request:
`HEAD http://myaccount.dfs.core.windows.net/myfs/a.parquet?action=getStatus HTTP/1.1`.

## 2. Java oracle

### 2.1 Artifacts

Copied from `unit7-critic/jars/` into this unit's scratch directory. The sha256 values match
AZDLS-OPERATOR-CACHE-KEY-1 §2.1:

| Artifact | sha256 |
|---|---|
| `iceberg-azure-1.10.0.jar` | `52ed0d2c1c784840eee4874afe827086770b92d6111aee39eabf2485bd3f5062` |
| `iceberg-azure-1.11.0.jar` | `4b42a12f522bbb95053f6b4a7b06d724a51f3b9b4e988edc310148080ef05347` |
| `iceberg-azure-1.12.0.jar` | `62be437a171d7def2805e8cb33d6c9a70ea7fa93cfaf8d6390479a41d3981057` |

Every class in each jar was decoded with JDK 11 `javap -c -p -constants` and `javap -v -p`: 11 classes
in 1.10.0, 16 in 1.11.0 and 1.12.0.

### 2.2 The endpoint recipe

The decode of `AzureProperties.applyClientConfiguration(String host, DataLakeFileSystemClientBuilder)` is
in AZDLS-SAS-TOKEN-SCOPE-1 §2.3 and AZDLS-OPERATOR-CACHE-KEY-1 §2.3. This unit re-read the endpoint
branch in each version:

| Version | Per-host connection string | Fallback | Bootstrap #0 argument |
|---|---|---|---|
| 1.10.0 | offsets 149-180: `cs = adlsConnectionStrings.get(host)`; non-null and non-empty → `builder.endpoint(cs)` | offsets 183-193: `builder.endpoint(makeConcatWithConstants(host))` | `#273 https://\u0001` |
| 1.11.0 | offsets 155-186, same shape | offsets 189-199, same shape | `#305 https://\u0001` |
| 1.12.0 | offsets 155-186, same shape | offsets 189-199, same shape | `#305 https://\u0001` |

The 1.11.0 and 1.12.0 `AzureProperties` listings are identical once constant-pool indexes are removed
(0 diff lines). So with no per-host connection string, Java's endpoint is `https://` plus the location
host, in every version.

### 2.3 No path picks `http` by scheme

- **Constants.** Across every class of all three jars, the only URL-scheme string constant is
  `https://\u0001` in `AzureProperties`. No class holds `http://`. The only other `http`-like `Utf8`
  entries are type descriptors (`com/azure/core/http/...`, `org/apache/iceberg/rest/HTTPClient`) and the
  field names `HTTP` and `httpClient`.
- **Endpoint call sites.** `DataLakeFileSystemClientBuilder.endpoint(String)` is called only at the two
  sites in §2.2, in every version.
- **`ADLSLocation`.** Its fields are `storageAccount`, `container`, `path` and `host`. It has no scheme
  field. `<init>` calls `Matcher.group` twice, for group 2 (offset 45) and group 3 (offset 125). It
  never reads group 1, the scheme. The listing is identical in 1.10.0 and 1.12.0 after index removal,
  and AZDLS-RELATIVE-PATH-1 §2.1 found it byte-identical in all three versions.
- **`ADLSFileIO`.** It passes `location.host()` to `applyClientConfiguration` and to the vended policy,
  and `location.container()` to `fileSystemName` (AZDLS-OPERATOR-CACHE-KEY-1 §2.2 and §2.4). The scheme
  never reaches the client build.

So `abfs` and `abfss` get the same `https://<host>` endpoint, and so do `wasb` and `wasbs`.

### 2.4 Vended credentials build no storage endpoint

- `VendedAzureSasCredentialPolicy.lambda$maybeUpdateCredential$1`, offsets 39-40, in all three
  versions: `new AzureSasCredentialPolicy(credential, false)`. It only attaches the SAS. It sets no
  endpoint.
- `VendedAdlsCredentialProvider.httpClient()`, offset 44, in all three versions:
  `HTTPClient.Builder.uri(String)`. That URI comes from the `credentials.uri` or the catalog `uri`
  property. It is the catalog's credential endpoint, not a storage endpoint.

### 2.5 Per-host `adls.connection-string.<host>` (out of scope, recorded)

Java passes a non-empty value verbatim to `builder.endpoint(String)` (§2.2). The value is used as an
endpoint, not parsed as a connection string. So a user who sets it to an `http://…` URL gets that URL.
This is the only route to a non-`https` endpoint in Java, and it is explicit configuration. The Critic
decoded the SDK side (`azure-storage-file-datalake` 12.24.1, `unit7-critic/jars-sdk`):
`DataLakeFileSystemClientBuilder.endpoint(String)` rewrites `.blob.` to `.dfs.`
(`DataLakeImplUtils.endpointToDesiredEndpoint`, offsets 0-8), then parses the value as a
`java.net.URL`, and `BuilderHelper.getEndpoint` keeps that URL's own scheme. So an `http://…` value
gives Java a plain-http endpoint, and a real `DefaultEndpointsProtocol=…` connection string throws
`IllegalArgumentException("The Azure Storage Datalake endpoint url is malformed.")`. The fork still
ignores these keys (R131 residue (d)).

### 2.6 What the fork must do

The endpoint a location produces must be `https://`, for all four schemes. An endpoint that a user
configures is the user's choice. Java has no global configured endpoint, so the oracle says nothing
against the fork's configured-endpoint guard.

## 3. Design

### 3.1 The change

`AzureStoragePath::as_endpoint` returns `format!("https://{}.dfs.{}", account_name, endpoint_suffix)`.
Nothing else in production changes.

- The host form stays `<account>.dfs.<suffix>`. For `wasb[s]` the `.dfs.` host is parity: the Java SDK
  maps a `.blob.` endpoint to `.dfs.` (AZDLS-SAS-TOKEN-SCOPE-1 §8, "Corrected in round 2").
- The port is still dropped. That is residue (e), a later unit.

### 3.2 The configured-endpoint guard is kept

`match_path_with_config` still checks a configured endpoint against `as_http_scheme()`:

- `abfss` and `wasbs` need an endpoint that starts with `https`;
- `abfs` and `wasb` need an endpoint that starts with `http`, so `http…` and `https…` both pass.

A user who configures an `http` endpoint for `abfs` or `wasb`, for example a proxy or an emulator,
keeps it. `azdls_config_build` uses a configured endpoint unchanged, as before. Two new tests pin both
directions of the guard (§5.3).

### 3.3 Public API

No public item changes.

- `AzureStorageScheme` is `pub` inside the private module `azdls`, and `lib.rs` does not re-export it.
  Code outside the crate cannot name it. It can reach a value only through serde or by matching
  `OpenDalStorageFactory::Azdls` or `OpenDalStorage::Azdls`. On such a value it can call
  `as_http_scheme`.
- `as_http_scheme` keeps its signature and its return values. The guard is now its only caller.
- `as_endpoint` is private.

### 3.4 The cache

The #392 cache key is the parsed `AzureStoragePath`, with `scheme` in it. An `abfs` path and an `abfss`
path for one account are different keys. Before this unit they built different endpoints (`http` and
`https`). Now they build the same endpoint and equivalent operators.

The two keys still cannot meet in one cache. Each storage has one configured scheme, and
`match_path_with_config` rejects any other scheme before the cache is read
(`test_azdls_operator_cache_never_serves_a_location_with_another_scheme`; AZDLS-OPERATOR-CACHE-KEY-1 M4).
If they did meet, the result would be two equal operators: a small cost, not a defect. So the key does
not change. Dropping `scheme` from it would make the key depend on the fact that the build no longer
reads the scheme, which is a coupling the #392 design avoids.

### 3.5 What did not change

- The SAS choice (`config_for_location`) and its error text.
- Account and suffix checks in `match_path_with_config`.
- The operator's `Debug`, which still prints the endpoint. The #392 tests read it through
  `operator_and_endpoint`. They use `abfss` locations, so their `https://` assertions hold before and
  after, and they are unchanged.

## 4. Public surface and behaviour changes

**Public API:** none (§3.3).

**Behaviour change.** With no configured endpoint, `abfs://` and `wasb://` locations now use TLS. The
endpoint is `https://<account>.dfs.<suffix>`, on port 443. Before, it was `http://`, on port 80.
`abfss://` and `wasbs://` do not change. A configured `AzdlsConfig.endpoint` is used as before.
`abfs` and `wasb` traffic now follows `HTTPS_PROXY` rather than `HTTP_PROXY`, because reqwest 0.12's
default client reads the proxy environment variables by URL scheme. Java's SDK does the same for
`https`, so this is not a parity change.

**What relies on plain-http `abfs` or `wasb` in this repo.** Nothing:

- `git grep -i` finds no `azurite`, `devstoreaccount` or `UseDevelopmentStorage` anywhere.
- `abfs://` and `wasb://` appear only in the azdls sources and in `task/azdls-relative-path-1-ledger.md`.
- `dev/docker-compose.yaml` and the CI workflows have no Azure service.

**Emulators.** Without residue (e) the port is dropped, and the endpoint is always host-style. A scratch
probe on the fixed tree, then removed, gave:

- `abfs://myfs@devstoreaccount1.dfs.127.0.0.1:10000/a.parquet` → `https://devstoreaccount1.dfs.127.0.0.1`;
- `wasb://myfs@devstoreaccount1.blob.localhost:10000/a.parquet` → `https://devstoreaccount1.dfs.localhost`.

On `93f2b8713` the scheme was `http` and nothing else differs. So Azurite's default endpoint,
`http://127.0.0.1:10000/devstoreaccount1` (path-style, port 10000), was never reachable through a
properties-built storage. Only a plain-http service that answered `<account>.dfs.<suffix>` on port 80
was reachable, and this change moves that service to port 443 with TLS.

## 5. Evidence

### 5.1 The observable: a recording `HttpFetch`

**Why the SAS-scope tests had to move.** PR #393's wire tests (AZDLS-SAS-TOKEN-SCOPE-1 §5.1) sent the
request through a `reqwest` proxy at a local listener. They used `abfs` and `wasb` locations because
those were `http`, so the listener saw the whole request line. Over `https` a proxy sees only a tunnel
request. The scratch run below shows this. It combines the fixed `as_endpoint` with the unported
`93f2b8713` tests, in its own target directory:

```
request line "CONNECT myaccount.dfs.core.windows.net:443 HTTP/1.1" does not go to myaccount.dfs.core.windows.net
test result: FAILED. 84 passed; 11 failed
```

The 11 red tests are the old `test_azure_storage_path_endpoint` and ten SAS wire tests. Every
location-derived wire test went red. Each one has a positive assertion (the destination, a `sig=`, or
the shared-key header), so none passed vacuously. The two configured-endpoint wire tests stayed green,
because their endpoints are still `http`.

**Why a dev-dependency.** The only hook that sees the method, the full URL and the headers before TLS is
OpenDAL's `HttpFetch`. Its method takes `http::Request<Buffer>` and returns `http::Response<HttpBody>`.
This crate could not name those types:

- `reqwest` 0.12.28 re-exports only `http::header`, `Method`, `StatusCode` and `Version`.
- OpenDAL 0.55, reqsign 0.16.5, `iceberg` and `iceberg_test_utils` re-export no `http` type, and expose
  no associated type that resolves to one.

The other hooks were checked and see too little:

- `reqwest::Proxy::custom` receives only the scheme, host and port.
- The DNS resolver sees only the host.
- `connector_layer` sees only the destination, and needs `tower`.
- OpenDAL's `observe` metrics interceptor receives labels only.
- Azdls has no presign.

Reading the URL from a transport error would drop the shared-key header assertions. It would also
depend on the `sig`-in-error leak that R131 names as a residue. So the owner approved `http` as a
dev-dependency.

**The recorder** (`properties.rs` `mod tests`):

- `RecordingFetcher` implements `HttpFetch`. It records `METHOD URI VERSION`, then each header as
  `name: value`, in the head format the proxy produced. It then returns a permanent
  `opendal::ErrorKind::NotFound` error. `RetryLayer` retries only temporary errors, so there is one
  request.
- `request_head` resolves the location through `OpenDalStorage::create_operator`, the production entry,
  layers `HttpClientLayer::new(HttpClient::with(fetcher))`, calls `stat`, and asserts that `stat` failed
  and that exactly one request was recorded.
- No network and no thread. The old proxy's 20-second accept deadline is gone.

**What the assertions changed.** Only `assert_sent_to`. It now takes the full origin, with the scheme.
Location-derived calls pass `https://…`. The two configured-endpoint tests pass the configured
`http://…` origin, unchanged. Every other assertion is byte-identical.

**Where the observation point moved.** The proxy saw the request after reqwest. The recorder sees it
before reqwest. Between them, OpenDAL's `impl HttpFetch for reqwest::Client` does
`reqwest::Url::from_str(&uri.to_string())`. For the SAS value with `%3A`, `%2B`, `+`, `/` and `%3D`,
AZDLS-SAS-TOKEN-SCOPE-1 §9.2 showed that this parse leaves the query unchanged on the wire. The
recorder still sees reqsign's signed request, because OpenDAL signs before it calls the HTTP client
(`AzdlsCore::azdls_get_properties`: `self.sign(&mut req)`, then `self.send(req)`).

### 5.2 Proof that the port is still load-bearing

The SAS-scope mutants re-run through the recorder, on the fixed tree. Population: the full
`cargo test -p iceberg-storage-opendal --all-features --lib` suite, **98**.

| Mutant | Result | Red tests | AZDLS-SAS-TOKEN-SCOPE-1 §9.3 (population 95) |
|---|---|---|---|
| M1 global token sent unconditionally (`if true`) | 3 red out of 98 | `…with_account_name_fails_closed_off_the_public_cloud`, `…with_configured_endpoint_needs_only_the_account_pin`, `…without_account_name_fails_closed_for_any_host` | 3 red, same set |
| M11 build bypasses `config_for_location` (`config.clone().into_builder()`) | 9 red out of 98 | `…empty_global_sas_token_counts_as_absent`, the three fail-closed tests, `…for_wasb_uses_the_blob_host_key`, `…is_sent_to_its_host`, `…is_used_where_the_global_token_is_not_pinned`, `…takes_precedence_over_the_global_token`, `…value_is_sent_unchanged` | 9 red, same set |
| X2 per-host value trimmed in `from_props` | 1 red out of 98 | `…value_reaches_the_operator_config_unchanged` | 1 red, same set |

The three new tests are not in any red set. So the populations differ by three, and the red sets are
the same.

### 5.3 Tests and red on old

| Test | Risk pinned | On `93f2b8713` production code |
|---|---|---|
| `properties.rs` `test_location_endpoint_uses_https_for_every_scheme` (new) | for `abfss`, `abfs`, `wasbs` and `wasb` with no configured endpoint, the request line is exactly `HEAD https://myaccount.dfs.core.windows.net/myfs/a.parquet?action=getStatus HTTP/1.1`, and the shared key is still sent | **red** (below) |
| `azdls.rs` `test_azure_storage_path_endpoint` (rewritten) | `as_endpoint` is `https://myaccount.dfs.core.chinacloudapi.cn` for all four schemes. The old version had a case named `wasbs` that was built with `Abfss`, so it never tested `wasbs`. The sovereign suffix shows the suffix is kept | **red** (below) |
| `azdls.rs` `test_azdls_tls_scheme_refuses_a_configured_plain_http_endpoint` (new) | `abfss` and `wasbs` refuse a configured `http://` endpoint with `DataInvalid` (`does not use the expected http scheme https`) | green by design: the guard is unchanged (ruling 2). Killed by G1 and G1b (§6) |
| `azdls.rs` `test_azdls_configured_endpoint_is_used_as_configured_for_every_scheme` (new) | a configured endpoint is the operator's endpoint, unchanged: `https` for all four schemes, and `http` for `abfs` and `wasb` | green by design: unchanged behaviour. Killed by G2, G2b and G3 (§6) |
| six ported wire tests whose `assert_sent_to` now names an `https://` origin | the SAS destination is the location host, over TLS | **red**: `request line "HEAD http://…" does not go to https://…` |

The two guard tests cannot be red on old code. They pin behaviour that ruling 2 keeps. Their evidence
is the mutants.

**How red on old was run.**

- The tree is `git archive 93f2b8713` in scratch, with the new `azdls.rs` and `properties.rs`, and
  `as_endpoint` reverted to its `93f2b8713` text. A script checked that each file's text before
  `#[cfg(test)]\nmod tests {` equals the `93f2b8713` file. So the production code is `93f2b8713`'s and
  the tests are this unit's.
- The tree's crate `Cargo.toml` has the approved `http` dev-dependency, which the recorder needs.
- It was built in its own target directory (`unit10/tgt-old` in scratch). The run printed
  `Compiling iceberg-storage-opendal v0.9.1 (…/unit10/oldtree/crates/storage/opendal)`.

Population **98**. Result: **8 red out of 98**. The red tests are `test_location_endpoint_uses_https_for_every_scheme`,
`test_azure_storage_path_endpoint`, and the six ported wire tests:
`test_global_sas_token_reaches_the_pinned_public_cloud_account`, `test_per_host_sas_token_is_sent_to_its_host`,
`test_per_host_sas_token_for_wasb_uses_the_blob_host_key`, `test_per_host_sas_token_is_not_sent_to_another_host`,
`test_per_host_sas_token_is_used_where_the_global_token_is_not_pinned`, `test_empty_global_sas_token_counts_as_absent`.

Failure text of the two endpoint tests:

```
test_location_endpoint_uses_https_for_every_scheme … panicked at crates/storage/opendal/src/azdls/properties.rs:751:13:
assertion `left == right` failed: "abfs://myfs@myaccount.dfs.core.windows.net/a.parquet"
  left: "HEAD http://myaccount.dfs.core.windows.net/myfs/a.parquet?action=getStatus HTTP/1.1"
 right: "HEAD https://myaccount.dfs.core.windows.net/myfs/a.parquet?action=getStatus HTTP/1.1"

test_azure_storage_path_endpoint … panicked at crates/storage/opendal/src/azdls.rs:727:13:
assertion `left == right` failed: abfs
  left: "http://myaccount.dfs.core.chinacloudapi.cn"
 right: "https://myaccount.dfs.core.chinacloudapi.cn"
```

Both tests loop over the schemes and stop at the first failing row, `abfs`. Mutant D2 (§6) shows the
`wasb` rows fail on their own.

One ported example: `request line "HEAD http://myaccount.dfs.core.windows.net/myfs/a.parquet?action=getStatus&sv=2024-01-01&sig=public-token HTTP/1.1" does not go to https://myaccount.dfs.core.windows.net`.
This is the old defect: a SAS token in plain text.

### 5.4 Green on the fix

- `cargo test -p iceberg-storage-opendal --all-features --lib`: **98 passed**, that is 95 base tests plus
  3 new.
- `--no-default-features --features opendal-azdls`: **55 passed**, that is 52 plus 3.

## 6. Mutants

The scratch harness (`unit10/scripts/mutate.py`) applies one mutant at a time:

- Each mutant is an exact text anchor. The harness hard-fails when the anchor does not match exactly
  once.
- It copies the file before the run, restores it after, checks the restore by text compare, and
  refreshes the mtime.
- It then re-runs the suite. The restore run must print the `Compiling iceberg-storage-opendal` line with
  the worktree path and give 98 passed, or the harness stops.

Every mutant run and every restore run printed that `Compiling` line, and every restore run gave 98
passed. After all runs, `azdls.rs`, `properties.rs` and `lib.rs` matched their pre-run md5.

Population: the full `cargo test -p iceberg-storage-opendal --all-features --lib` suite, **98**. Short
names drop the module prefix.

| Mutant | Result | Red tests |
|---|---|---|
| D1 `abfs` back to `http` (`if self.scheme == Abfs { "http" } else { "https" }`) | 7 red out of 98 | `test_location_endpoint_uses_https_for_every_scheme`, `test_azure_storage_path_endpoint`, and five ported wire tests: `…reaches_the_pinned_public_cloud_account`, `…is_sent_to_its_host`, `…is_not_sent_to_another_host`, `…is_used_where_the_global_token_is_not_pinned`, `…empty_global_sas_token_counts_as_absent` |
| D2 `wasb` back to `http` | 3 red out of 98 | `test_location_endpoint_uses_https_for_every_scheme`, `test_azure_storage_path_endpoint`, `…for_wasb_uses_the_blob_host_key` |
| D3 `abfss` broken to `http` | 6 red out of 98 | `test_location_endpoint_uses_https_for_every_scheme`, `test_azure_storage_path_endpoint`, and the four #392 cache tests that read the `Debug` endpoint |
| D3b `wasbs` broken to `http` | 2 red out of 98 | `test_location_endpoint_uses_https_for_every_scheme`, `test_azure_storage_path_endpoint` |
| D4 the `93f2b8713` expression (`self.scheme.as_http_scheme()`) | 8 red out of 98 | the same eight as red on old (§5.3) |
| G1 guard loosened: `abfss` accepts `http` (`as_http_scheme` gives `http` for `Abfss`) | 1 red out of 98 | `test_azdls_tls_scheme_refuses_a_configured_plain_http_endpoint` |
| G1b guard loosened: `wasbs` accepts `http` | 1 red out of 98 | `test_azdls_tls_scheme_refuses_a_configured_plain_http_endpoint` |
| G2 guard tightened: `abfs` rejects `http` (`as_http_scheme` gives `https` for `Abfs`) | 3 red out of 98 | `test_azdls_configured_endpoint_is_used_as_configured_for_every_scheme`, `…per_host_sas_token_is_not_sent_to_a_configured_endpoint`, `…with_configured_endpoint_needs_only_the_account_pin` |
| G2b guard tightened: `wasb` rejects `http` | 1 red out of 98 | `test_azdls_configured_endpoint_is_used_as_configured_for_every_scheme` |
| G3 the location endpoint replaces a configured one (`if config.endpoint.is_none()` → `if true`) | 3 red out of 98 | the same three as G2 |

The SAS mutants M1, M11 and X2 are in §5.2.

**The observable, mutated.** D1, D2 and D4 are the defect itself. They are caught on the wire through
the recorder, not only through the `as_endpoint` unit test.

## 7. Gates

| Gate | Exit |
|---|---|
| `cargo test -p iceberg-storage-opendal --all-features --lib` | 0 (98 passed) |
| `cargo test -p iceberg-storage-opendal --no-default-features --features opendal-azdls --lib` | 0 (55 passed; 2 warnings, both in untouched files: `storage_impl.rs:206` unused `use super::*`, `utils.rs:18` unused `is_truthy`) |
| `make check` (fmt, clippy `--all-targets --all-features --workspace -D warnings`, taplo, machete, agent-artifact, matrix-anchor, comment-block, file-size, lock-align script tests) | 0 |
| `make check-matrix-anchors` | 0 |
| `typos` | 0 |
| `cargo check --workspace --no-default-features` | 0 |
| `cargo deny check` (not part of `make check`) | 0 (`advisories ok, bans ok, licenses ok, sources ok`) |
| `git diff --check` | 0 |

Every cargo command ran under `taskset -c 16-31` with `-j8` (or `CARGO_BUILD_JOBS=8` for `make`) and
`CARGO_CACHE_AUTO_CLEAN_FREQUENCY=never`. The worktree's runs used its own `target/`. The scratch trees
used their own target directories.

The crate's integration targets need Docker and do not touch Azure. They were not run.

Not verified: any live Azure account, and the TLS handshake itself. The tests stop at the recorder,
before reqwest.

## 8. Found, not fixed

- **(R131) (e) the port.** Still owed. §4 shows that a location's port never reaches the endpoint.
- **(R131) (d) per-host connection strings.** Java uses `adls.connection-string.<host>` verbatim as that
  host's endpoint (§2.5). The fork ignores the key.
- **Java's vended SAS policy does not require https** (`AzureSasCredentialPolicy(credential, false)`,
  §2.4). Java's endpoint is `https` anyway unless a per-host connection string says otherwise. Recorded
  only.
- **Where the recorder stops matching the wire.** `RecordingFetcher` sees the request before reqwest
  runs `Url::from_str`, which removes `.` and `..` path segments. The Critic's TLS probe (a real https
  request to a local `openssl s_server`) showed the recorder keep
  `/myfs/../otherfs/a.parquet` while the decrypted request line was `/otherfs/a.parquet`. For every
  other request the tests make, including the SAS value with `%3A`, `%2B`, `+`, `/` and `%3D`, the
  recorder and the decrypted wire matched byte for byte. No current test uses a dot-segment path, so no
  assertion is weaker. See the next item for why this matters beyond the tests.
- **(R131) Dot segments escape the container (security, on `main` since AZDLS-RELATIVE-PATH-1).** The
  same probe shows an operator built for filesystem `myfs` sending its request to `/otherfs/a.parquet`
  for the location `abfs://myfs@myaccount.dfs.core.windows.net/../otherfs/a.parquet`. The object key
  keeps `..` (as Java's raw path does), OpenDAL does not resolve it, and reqwest resolves it after
  signing. With a shared key and a `/./` path the fork signs one path and sends another. Any check that
  trusts a location's string prefix can therefore be bypassed into another container. Java's behaviour
  after `ADLSLocation` (the SDK and its HTTP client) was not decoded. This needs its own unit, with a
  sweep of the other OpenDAL HTTP backends.
- **Stale text in earlier ledgers.** AZDLS-OPERATOR-CACHE-KEY-1 §4 ("`abfs` vs `abfss`… `http` vs
  `https`") and AZDLS-SAS-TOKEN-SCOPE-1 §5.1 (the proxy observable) describe the tree before this unit.
  They are dated records and were not edited. This ledger supersedes them on those two points.

## 9. Critic follow-ups (orchestrator)

The independent Critic converged with one S3 and three S4 notes, plus one finding outside the diff.
The orchestrator applied them in the ledger and R131 only; no code changed:

- **S3-1:** §8 now names where the recorder stops matching the wire (dot segments).
- **S4-1:** §4 now states the `HTTPS_PROXY` effect.
- **S4-2:** §2.5 now cites the Critic's SDK decode of `endpoint(String)`.
- **S4-3:** accepted as is; §8 already says this ledger supersedes the two older remarks.
- **Outside the diff:** the dot-segment container escape is recorded in §8 and in R131 as a named
  residue, for its own unit.
