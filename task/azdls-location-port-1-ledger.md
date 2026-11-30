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

# Ledger — AZDLS-LOCATION-PORT-1: an Azure location's port reaches the endpoint, the SAS host and the cache key

**Ledger id:** `AZDLS-LOCATION-PORT-1-2026-11-30`
**Branch:** `fix/azdls-location-port`, cut from `529b6c1bd`. That commit is the head of
`fix/storage-dot-segment-escape` (PR #397), stacked on #396, #394 and #393. None is merged. Review the
unit as `git diff 529b6c1bd..HEAD`. Round 1 is `699646ff1`. Round 2 (§11) is the commit after it: it
replaces decision 11 by the coordinator's ruling.
**Matrix:** row R131 (FileIO), status unchanged (✅). Residue (e) of AZDLS-OPERATOR-CACHE-KEY-1 is fixed.
**Files:**

| File | Lines at `529b6c1bd` → now | Change |
|---|---|---|
| `crates/storage/opendal/src/azdls.rs` | 966 → 775 | `AzureStoragePath.port`; `as_endpoint` adds the port; `split_raw_authority` and `raw_location_port`; two test literals get `port: None`; the endpoint and cache tests move out (below) |
| `crates/storage/opendal/src/azdls/endpoint_tests.rs` | new → 254 | the 228 test lines that followed `test_azure_storage_path_endpoint` in `azdls.rs`, moved verbatim (4-space dedent, checked by script), plus header and imports |
| `crates/storage/opendal/src/azdls/properties.rs` | 893 → 933 (round 1) → 926 | `host()` adds the port; the global-token pin needs no port; one advice branch; declares the test module; round 2 replaces the account-key rejection with `shared_key_account_name` |
| `crates/storage/opendal/src/azdls/properties/location_port_tests.rs` | new → 529 (round 1) → 637 | the 12 tests of §5.3 (round 2 removes one and adds four) |
| `docs/parity/GAP_MATRIX.md`, this ledger | | one dated R131 sentence; this record |

`lib.rs` is unchanged and stays at its 1862 ceiling. Every changed `.rs` file is under the default
ceiling of 1000, and `azdls.rs` is not on the legacy list, so no ceiling changes. The move is the
brief's "move code rather than raise a ceiling": with the port code and without the move, `azdls.rs`
was 1007 lines. No `Cargo.toml`, `Cargo.lock` or `deny.toml` change. `crates/storage/` has no `map.md`.
The new code has no comments. The plan for this unit is the orchestrator's brief, so `task/todo.md` is
not changed, as in the earlier Azure units.

## 1. Defect

`parse_azure_storage_endpoint` reads `url.host_str()`, which has no port. `AzureStoragePath` had no port
field. So on `529b6c1bd`, for `abfss://myfs@myaccount.dfs.core.windows.net:8443/a.parquet`:

- **Endpoint.** `https://myaccount.dfs.core.windows.net`, port 443.
- **SAS lookup host.** `myaccount.dfs.core.windows.net`. A key `adls.sas-token.<host>:8443` never
  matched, and a portless key matched a location with a port.
- **Cache key.** Two locations that differ only by port shared one operator.

Red on old (§5.3) shows each: the request leaves without the port and with the portless token, and two
ports give one operator.

## 2. Java oracle

### 2.1 Artifacts

Copied from `u12c/jars/` in scratch. Each jar's sha1 was compared with the `.sha1` file fetched again
from Maven Central on 2026-11-30 (`https://repo1.maven.org/maven2/<group>/<artifact>/<version>/<jar>.sha1`).

| Artifact | sha1 (= Maven Central) | sha256 |
|---|---|---|
| `iceberg-azure-1.10.0.jar` | `e2b31a50b6336f9c6dd807d6151349a3fe79fcfd` | `52ed0d2c1c784840eee4874afe827086770b92d6111aee39eabf2485bd3f5062` |
| `azure-storage-file-datalake-12.24.1.jar` | `1c5cadfb75af9d10e4a2b0e045a754f77ec8adaf` | `3169687b835d2136b8ca890f5f3631a72ec0fbf2c48aeba62ef1609b32d3bbb4` |
| `azure-storage-blob-12.31.1.jar` | `254d6433a7f159094e943219617230c861933942` | `6f6a550489fc6b7a0647c827f3a65ff6bd017d42757f0c2189507caa50ee1a55` |
| `azure-core-1.55.5.jar` | `93227034496e2a0dc0b7babcbba57f5a6bb8b4cb` | `cbab4d86b7c5017c97bf6c634568f55585478cfad7509fa8cf89acc6de7f82cf` |

The sha256 values match the earlier ledgers (AZDLS-HTTPS-ENDPOINT-1 §2.1, STORAGE-ERROR-URL-REDACT-1
§2.1). Decoder: JDK 11.0.33 `javap -c -p -constants`, and `javap -v -p` for bootstrap arguments. Nothing
was run. `azure-storage-blob` is outside the brief's list. It holds `BlobUrlParts`, which decides what
the SDK does with a port (§2.4), so it was needed. Two more sources were read and not re-decoded:
azure-core `RestProxyBase` from the STORAGE-DOT-SEGMENT-1 dump (`unit12/javap-decode/`), and JDK 11
`URLStreamHandler` from the same dump (a platform class, not a Maven artifact).

### 2.2 `ADLSLocation.host` (1.10.0)

`<clinit>` 0: the pattern is `^(abfss?|wasbs?)://([^/?#]+)(.*)?$`. `<init>` 43-78: group 2 is split on
`@` (`split("@", -1)`), and `host = parts[1]`. Nothing parses the port. So `host` holds the text between
the first `@` and the first `/`, `?` or `#`, port included, byte for byte: `:8443`, `:443`, `:`,
`:08443`, `:abc`, `:99999` and `:-1` all stay in it.

### 2.3 `AzureProperties` and `ADLSFileIO` (1.10.0)

- `ADLSFileIO.client`, offsets 67-71: `applyClientConfiguration(location.host(), builder)`. The vended
  policy gets the same `host` (`lambda$client$0`, 5-9).
- `applyClientConfiguration`, offsets 17-44: `sas = adlsSasTokens.get(host)`; a non-empty value goes to
  `builder.sasToken`. The key is the raw host, so `adls.sas-token.<host>:8443` matches only `…:8443`.
- Offsets 149-193: with no `adls.connection-string.<host>`, `builder.endpoint("https://" + host)`
  (bootstrap `#273 https://\u0001`).
- Constructor, offsets 39-89: a shared key needs both `adls.auth.shared-key.account.name` and `.key`
  (`checkArgument`, "shared-key requires both %s and %s"). Java never takes the account from a host.

### 2.4 What the SDK does with `https://<host>`

- `DataLakeFileSystemClientBuilder.endpoint(String)` (datalake 12.24.1), offsets 0-8:
  `DataLakeImplUtils.endpointToDesiredEndpoint(endpoint, "dfs", "blob")`. That method (0-68) is text
  only: it replaces the first `.blob.` with `.dfs.` and never parses the port. Offsets 25-74:
  `new URL(endpoint)`, then `BlobUrlParts.parse(url)`, then `endpoint = BuilderHelper.getEndpoint(parts)`.
  Offsets 104-121: a `MalformedURLException` becomes
  `IllegalArgumentException("The Azure Storage Datalake endpoint url is malformed.")`.
- `BlobUrlParts.parse(URL)` (blob 12.31.1), offsets 15-35: `ModelHelper.determineAuthorityIsIpStyle(
  url.getAuthority())` picks `parseIpUrl` or `parseNonIpUrl`.
- `ModelHelper.determineAuthorityIsIpStyle(String)`, offsets 0-38: `new URL("http://" + authority)
  .getPort() != -1`. **Any explicit port makes the URL "IP style"**, whatever the host is.
- `parseIpUrl`, offsets 0-65: `host = url.getAuthority()` (port kept as written), and the account name
  is the first path segment. For `https://<host>:8443` the path is empty, so the account name is `""`.
- `parseNonIpUrl`, offsets 0-49: `host = url.getHost()` (no port); the account name is the text before
  the first `.`.
- `BuilderHelper.getEndpoint(BlobUrlParts)` (datalake), offsets 0-64: IP style gives
  `"%s://%s/%s"` (scheme, host, account name), so `https://<host>:8443/`. Otherwise `"%s://%s"`.
- azure-core 1.55.5 `RestProxyBase.createHttpRequest`, offsets 79-128: when the host URL's path is `/`,
  the request path replaces it. So the request URL is `https://<host>:8443/<filesystem>/<path>`, the
  same path as without a port.

### 2.5 `java.net.URL` port text (JDK 11 `URLStreamHandler.parseURL`, offsets 568-665)

The port is the text after the first `:` of the authority. When that text is not empty,
`Integer.parseInt(text, 10)` reads it; when it is empty the port is -1. Only a port below -1 throws
(`"Invalid port number :"`). So `:08443` is 8443, `:+443` is 443, `:-1` is -1 (no port), `:99999` is
99999, and `:abc` throws `NumberFormatException`. How `java.net.URL` wraps that exception was not decoded.

### 2.6 Java, per case

"Endpoint" is where Java's request goes. "SAS key" is the `adls.sas-token.` suffix Java looks up.

| Location authority after `@` | SAS key | Endpoint and request |
|---|---|---|
| `<h>` | `<h>` | `https://<h>`, port 443 |
| `<h>:8443` | `<h>:8443` | IP style, `https://<h>:8443/`; requests to port 8443, path `/<fs>/<path>` |
| `<h>:443` | `<h>:443` | IP style, `https://<h>:443/`; port 443 |
| `<h>:` | `<h>:` | not IP style (port -1), `https://<h>`; port 443 |
| `<h>:08443` | `<h>:08443` | IP style, host text `<h>:08443`; port 8443 |
| `<h>:+443` | `<h>:+443` | IP style; port 443 |
| `<h>:-1` | `<h>:-1` | not IP style, `https://<h>`; port 443 |
| `<h>:99999` | `<h>:99999` | IP style; the connection fails (port out of range) — not decoded past `URL` |
| `<h>:abc` | not reached | `IllegalArgumentException` at client build (§2.4) |
| `[::1]:8443` | `[::1]:8443` | IP style, `https://[::1]:8443/` |
| any of the four schemes | the same | the same: no class reads the scheme (AZDLS-HTTPS-ENDPOINT-1 §2.3); `wasb[s]` hosts become `.dfs.` |

The IP-style account name `""` does not change the request path (§2.4, `RestProxyBase`). The shared key
signs with its own configured account name. The Host header Java sends for an explicit port was not
decoded.

## 3. Ruling decisions

The brief rules: Java-exact for the port in the endpoint, the SAS lookup host and the cache key; fail
closed with `DataInvalid` where Java and the `url` crate disagree; keep the rules of #393, #394, #396 and
unit 12. The decisions below apply that ruling to each case.

1. **The port text is kept as written.** `AzureStoragePath.port` is the raw text after the last `:` of
   the raw authority's host part, taken from the location string, not from `url.port()`. The `url` crate
   normalizes `:08443` to 8443 and drops an empty port, and Java's key keeps both. The text comes from
   the same raw authority `raw_path_after_authority` already uses (exact scheme prefix, authority ends at
   the first `/`, `?` or `#`), after the last `@`, as `url` splits user info.
2. **SAS host and cache key** carry `:` plus that text whenever the location has a `:` (Java's
   `host`). The cache key is the whole `AzureStoragePath`, so it changes with the field.
3. **Endpoint.** `https://<account>.dfs.<suffix>:<text>` when the text is not empty. Java's endpoint
   for any explicit port keeps the authority as written (§2.4), so `:443` and `:08443` stay in the
   endpoint text. reqwest then connects to the numeric port.
4. **Empty port (`<h>:`).** SAS key `<h>:`, endpoint without a port (Java: port -1, not IP style, 443).
   It is a different cache key from `<h>`, because the SAS choice differs.
5. **Explicit default port (`:443`).** Kept everywhere, not normalised: Java's key is `<h>:443`, so a
   portless key does not match it.
6. **Leading zeros (`:08443`).** Kept in the key and the endpoint text. Connects to 8443. `:08443` and
   `:8443` are two cache keys, as they are two host strings in Java.
7. **Fail closed.** `url` rejects `:abc`, `:-1`, `:+443`, `:65536` and `:99999` (Java accepts the last
   four at parse time); these stay `DataInvalid` ("Failed to parse url"), as before. The reverse case is
   new: `url` removes a tab, LF or CR inside the port, and Java's `Integer.parseInt` fails on it. The
   fork now checks that the raw port text is ASCII digits only and fails `DataInvalid` ("Port has a
   character that is not an ASCII digit") otherwise.
8. **IPv6 literal.** Unchanged: `[::1]` has no `.`, so `parse_azure_storage_endpoint` fails with
   "No account name" before the port is read. Java accepts it (§2.6). Recorded in §9.
9. **Each scheme.** All four take the same port rules. The endpoint stays `https` and `.dfs.` for all
   four (#394); the SAS host keeps `.blob.` for `wasb[s]` (#393).
10. **Global-token pin: never a location with a port.** Java has no global token. Its nearest rule is
    the exact-string SAS key: a key for `<account>.dfs.core.windows.net` never matches
    `<account>.dfs.core.windows.net:<anything>`, `:443` and `:` included. The pin is the fork's stand-in
    for that one portless host, so it now also needs `port` to be absent. With an endpoint set in
    `AzdlsConfig` the pin is unchanged (account only): every request goes to the configured endpoint, and
    the location's port does not choose a destination.
11. **Account key without account name (coordinator ruling, round 2).** OpenDAL infers the
    shared-key account from the endpoint (`opendal` 0.55.0 `raw/azure.rs` 89-109): the text before the
    first `.`, only when the text after the service label is `core.windows.net`,
    `core.usgovcloudapi.net` or `core.chinacloudapi.cn`. With a port that text is
    `core.windows.net:8443`, so OpenDAL infers nothing, and reqsign falls through from the shared key to
    the client secret, workload identity and IMDS (`reqsign` 0.16.5 `azure/storage/loader.rs` 45-76).
    **Ruling:** a location with a port behaves exactly like its portless twin for this inference: no new
    error and no credential change. `shared_key_account_name` sets the operator's account name to the
    location's account when all of these hold: no `adls.account-name`, no configured endpoint, a
    non-empty port, and a location suffix in `ACCOUNT_INFERENCE_ENDPOINT_SUFFIXES` (the same three
    suffixes, one constant beside `PUBLIC_CLOUD_ENDPOINT_SUFFIX`). Otherwise the operator gets the
    configured account name, or none, as before. An unknown suffix keeps its portless behaviour: no
    inference. A configured endpoint stays with OpenDAL's inference from that endpoint. For a portless
    location or an empty port, OpenDAL infers the same account the fork would set, so the port condition
    leaves those to OpenDAL and changes no output. Java never infers an account (§2.3); this is the
    fork-only convenience made independent of the port. Round 1 rejected the case with `DataInvalid`
    instead; round 2 removes that rejection.
12. **Kept.** #393: the per-host key is the exact prefix plus the host; an empty value is absent; a
    configured endpoint disables per-host keys. #394: every location endpoint is `https`; a configured
    endpoint is used as configured. #396: every location in an error message goes through
    `redacted_location`, the new message included. Unit 12: the object key is the raw text after the
    authority, and dot segments are rejected; the authority end and the scheme-prefix check are the same
    code (`split_raw_authority`).

One ordering change: `AzureStoragePath::from_str` now runs the exact scheme-prefix check, which before
ran only in `azdls_resolve` after `match_path_with_config`. A location with both a non-exact scheme and
a wrong account now reports the scheme. Both are `DataInvalid`, and the message text is unchanged.

## 4. Code

- `azdls.rs`: `port: Option<String>` on `AzureStoragePath`. `from_str` calls `split_raw_authority`
  (the old prefix strip and authority split, now returning both parts) and `raw_location_port`.
  `raw_path_after_authority` calls `split_raw_authority`. `as_endpoint` appends `:<port>` from
  `endpoint_port()`, which is the port when it is not empty.
- `properties.rs`: `host()` appends `:<port>` when `port` is `Some`, empty included.
  `global_sas_token` pins on `port.is_none()`. `shared_key_account_name` is decision 11; its result is
  the `account_name` of the per-location config that `config_for_location` returns.
  `unpinned_global_sas_token_advice` has a port branch: "It never goes to a location with a port."
- **Cache soundness.** The key is still the struct the build reads. The build reads `port` through
  `as_endpoint`, `host()`, the pin and `shared_key_account_name`, so the key holds everything the build
  reads.

## 5. Evidence

### 5.1 The observable

All tests are in `properties/location_port_tests.rs`, a child of `properties`, so they build the storage
from properties exactly as `error_text_tests` does (`azdls_config_parse` plus
`AzureSasTokens::from_props`) and keep a handle on the operator cache.

- **`RequestForwarder`** is an OpenDAL `HttpFetch`. It records the request head (method, full URI,
  headers) as reqsign signed it. Without a client it returns a permanent `NotFound`, so it is the same
  recorder as AZDLS-HTTPS-ENDPOINT-1 §5.1. With a client it changes only the URI scheme from `https` to
  `http` and sends the request through a plain reqwest client (`plain_http_client`, unit 12), which
  resolves `myaccount.dfs.core.windows.net` to a decoy `WireListener`.
- **The decoy.** reqwest's `resolve` keeps a port that the URL states and uses the resolved address's
  port only when the URL has none (reqwest 0.12.28 docs; hyper-util 0.1.21 `connect/http.rs`
  `set_port`, 1015-1019). So a request with a port in its URL reaches the listener on that port, and a
  request without one reaches the decoy. A request that loses its port is caught on the decoy, not lost.
- **Positive controls.** Each wire test asserts the exact request lines on every listener, the decoy
  included. A listener that nothing reached fails the test. Each wire test also sends one request that
  must reach the decoy or a second listener.
- **The production path.** `create_operator` fills the cache; `route_cached_operators` puts the
  forwarder under every cached operator; then each location goes through `Storage::metadata`.
- **What this does not cover.** TLS. The forwarder strips it. §5.2 covers it in scratch.

### 5.2 TLS on a non-443 port (scratch probe, not committed)

The method of the AZDLS-HTTPS-ENDPOINT-1 Critic: `openssl s_server -accept 127.0.0.1:18443 -quiet
-naccept 1` with a self-signed certificate, and a temporary test that routes the cached operator through
a reqwest client with `danger_accept_invalid_certs(true)`, `resolve(myaccount.dfs.core.windows.net,
127.0.0.1:0)` and a 3-second timeout. Props: `adls.sas-token.<host>:18443` = `sig=port-token` and
`adls.sas-token.<host>` = `sig=portless-token`. Location `abfss://myfs@<host>:18443/a.parquet`. The probe
ran in a copy of the fixed tree and in the old tree, each in its own target directory, and was not
committed (scripts `unit13/tls-probe.sh`, `unit13/probe-test.rs`).

- Fixed tree (`Compiling iceberg-storage-opendal … unit13/probe-fixed/crates/storage/opendal`): the
  server decrypted
  ```
  HEAD /myfs/a.parquet?action=getStatus&sv=2024-01-01&sig=port-token HTTP/1.1
  x-ms-version: 2022-11-02
  accept: */*
  host: myaccount.dfs.core.windows.net:18443
  ```
- Old tree (`Compiling iceberg-storage-opendal … unit13/oldtree/crates/storage/opendal`): the server
  received nothing. The error names `https://myaccount.dfs.core.windows.net/myfs/a.parquet?…`, port 443.

### 5.3 Tests and red on old

| Test | Risk pinned |
|---|---|
| `test_location_port_reaches_the_endpoint_and_the_sas_host_for_every_scheme` | for `abfss`, `abfs`, `wasbs`, `wasb` with `:8443`: request line exactly `HEAD https://myaccount.dfs.core.windows.net:8443/myfs/a.parquet?action=getStatus&sv=2024-01-01&sig=port-token HTTP/1.1`, from the `<account>.<dfs or blob>.core.windows.net:8443` key, not the portless key |
| `test_location_port_text_is_kept_as_written` | portless, `:443`, `:08443` and `:` each get their own key and endpoint text (`:443` and `:08443` kept; `:` gives no port); 4 cache entries |
| `test_location_port_that_java_and_the_url_crate_read_differently_is_data_invalid` | a tab or LF in the port fails (new); `:abc`, `:65536`, `:99999`, `:-1`, `:+443` and `[::1]:8443` stay `DataInvalid` |
| `test_location_port_routes_the_request_to_that_port_with_its_sas_token` | wire: the port listener gets `sig=port-token`; the decoy gets the portless location with `sig=portless-token` |
| `test_portless_sas_token_is_not_sent_to_a_location_with_a_port` | wire: the port listener gets no `sig`, and the head carries `Authorization: SharedKey myaccount:`; the decoy gets the portless token for the portless location |
| `test_two_ports_on_one_host_get_two_operators` | two ports, two operators (`Arc::ptr_eq` both ways, 2 cache entries); each listener gets only its own requests; the decoy gets none |
| `test_leading_zero_port_reaches_the_port_with_its_own_sas_token` | wire: `:0<port>` reaches `<port>` with the `:0<port>` key, `:<port>` with its own key; two cache entries |
| `test_global_sas_token_never_goes_to_a_location_with_a_port` | `:8443`, `:443` and `:` fail `DataInvalid` with the port advice and no token text; the portless location still gets the global token |
| `test_location_port_keeps_the_shared_key_account_of_its_portless_twin` (round 2) | wire: with `adls.account-key` and no `adls.account-name`, the `:<port>` location reaches the port listener, and its portless and `:` twins reach the decoy; all three heads carry `Authorization: SharedKey myaccount:`; the local token listener gets nothing |
| `test_location_port_on_an_unknown_suffix_infers_no_account_as_its_portless_twin` (round 2) | `myaccount.dfs.example.invalid:8443` and its portless twin both sign with the local bearer token, never the shared key; the token listener gets one token request per operator |
| `test_location_port_leaves_a_configured_endpoint_to_its_own_account_inference` (round 2) | with an endpoint in `AzdlsConfig` (`https://storage-proxy.core.windows.net`, from which OpenDAL infers nothing) a `:8443` location signs with the local bearer token, not the shared key |
| `test_location_port_never_replaces_a_configured_account_name` (round 2) | seam: `config_for_location` keeps a configured `adls.account-name` for a `:8443` location |

**How red on old was run.** The tree is `git archive 529b6c1bd` in scratch (`unit13/oldtree`), plus the
new test file and its three-line `#[cfg(test)] mod location_port_tests;` declaration in `properties.rs`.
A script compared every file of `crates/storage/opendal` with `529b6c1bd`: only `properties.rs` differs,
by those three lines. The new tests use no API that `529b6c1bd` lacks. It was built in its own target
directory (`unit13/tgt-old`), and the run printed
`Compiling iceberg-storage-opendal v0.9.1 (…/unit13/oldtree/crates/storage/opendal)`.

This is the round-1 run, with the round-1 test file. Its ninth test was
`test_account_key_without_account_name_fails_closed_for_a_location_with_a_port`, which round 2 removes
(§11). Baseline on the same tree before the test file was added: **177 passed**. With it: population
**186**, result **9 red out of 186**, every new test. Failure text, shortened only where marked:

```
test_location_port_reaches_the_endpoint_and_the_sas_host_for_every_scheme
  assertion `left == right` failed: "abfss://myfs@myaccount.dfs.core.windows.net:8443/a.parquet"
  left: ["HEAD https://myaccount.dfs.core.windows.net/myfs/a.parquet?action=getStatus&sv=2024-01-01&sig=portless-token HTTP/1.1"]
 right: ["HEAD https://myaccount.dfs.core.windows.net:8443/myfs/a.parquet?action=getStatus&sv=2024-01-01&sig=port-token HTTP/1.1"]
test_location_port_text_is_kept_as_written
  left: [<portless-token line>, "HEAD https://myaccount.dfs.core.windows.net/myfs/a.parquet?action=getStatus&sv=2024-01-01&sig=portless-token HTTP/1.1", …]
 right: [<portless-token line>, "HEAD https://myaccount.dfs.core.windows.net:443/myfs/a.parquet?action=getStatus&sv=2024-01-01&sig=default-port-token HTTP/1.1", …]
test_location_port_that_java_and_the_url_crate_read_differently_is_data_invalid
  the port must fail closed: (Operator { … endpoint: "https://myaccount.dfs.core.windows.net", … }, "/a.parquet")
test_location_port_routes_the_request_to_that_port_with_its_sas_token
  left: []
 right: ["HEAD /myfs/a.parquet?action=getStatus&sv=2024-01-01&sig=port-token HTTP/1.1"]
test_portless_sas_token_is_not_sent_to_a_location_with_a_port
  left: []
 right: ["HEAD /myfs/a.parquet?action=getStatus HTTP/1.1"]
test_two_ports_on_one_host_get_two_operators
  left: 1
 right: 2
test_leading_zero_port_reaches_the_port_with_its_own_sas_token
  left: []
 right: ["HEAD /myfs/a.parquet?action=getStatus&sv=2024-01-01&sig=leading-zero-token HTTP/1.1", "HEAD /myfs/b.parquet?action=getStatus&sv=2024-01-01&sig=canonical-port-token HTTP/1.1"]
test_global_sas_token_never_goes_to_a_location_with_a_port
  the global SAS token must not reach a location with a port: (Operator { … endpoint: "https://myaccount.dfs.core.windows.net", … }, "/a.parquet")
test_account_key_without_account_name_fails_closed_for_a_location_with_a_port
  the account key must not lose its account name: (Operator { … endpoint: "https://myaccount.dfs.core.windows.net", … }, "/a.parquet")
```

The first line of the first test is the old defect in one request: the `:8443` location goes to 443 with
the portless token. The `DataInvalid` test is red on old because of its tab row only. Its rows
`:abc`, `:65536`, `:99999`, `:-1`, `:+443` and `[::1]:8443` are green on old: they pin the
fail-closed decision (decision 7), and no mutant in this tree can kill them, because the `url` crate
rejects them (§6).

### 5.4 Green on the fix

`cargo test -p iceberg-storage-opendal --all-features --lib`: **189 passed** after round 2 (177 + 12).
Round 1 gave 186 (177 + 9).

## 6. Mutants

The scratch harness applies one mutant at a time (`unit13/scripts/mutate.py` in round 1,
`unit13/r2/mutate_r2.py` in round 2):

- Each mutant is an exact text anchor. The harness hard-fails when the anchor does not occur exactly
  once.
- It runs the suite, then writes the original text back (a plain write, so a new mtime), and checks the
  file's md5 against the pre-run value. It hard-fails when a run prints no `Compiling
  iceberg-storage-opendal` line.
- After the last mutant it runs the suite once more. Round 2 also prints each run's wall time.

The table is round 2, on the round-2 code. Every run printed
`Compiling iceberg-storage-opendal v0.9.1 (…/iceberg-rust-ws/crates/storage/opendal)` and took 10 s of
wall time, compile included. The final restore run printed the same line, took 10 s and gave **189
passed**. `azdls.rs`, `properties.rs`, `lib.rs` and the test file matched their pre-run md5 after all
runs. All cargo calls had `CARGO_NET_OFFLINE=true`.

Population: the full `cargo test -p iceberg-storage-opendal --all-features --lib` suite, **189**. Short
names drop the module prefix and the `test_` prefix.

| Mutant | Result | Red tests |
|---|---|---|
| M1 the port dropped from the endpoint (`as_endpoint` filters `endpoint_port()` to `None`) | 8 red out of 189 | `leading_zero_port_reaches_the_port…`, `location_port_keeps_the_shared_key_account…`, `location_port_on_an_unknown_suffix…`, `location_port_reaches_the_endpoint_and_the_sas_host…`, `location_port_routes_the_request…`, `location_port_text_is_kept_as_written`, `portless_sas_token_is_not_sent…`, `two_ports_on_one_host…` |
| M2 the port dropped from the SAS host (`host()` filters `port` to `None`) | 6 red out of 189 | `global_sas_token_never_goes…`, `leading_zero_port…`, `location_port_reaches_the_endpoint…`, `location_port_routes_the_request…`, `location_port_text_is_kept_as_written`, `portless_sas_token_is_not_sent…` |
| M3 the port dropped from the cache key (key `AzureStoragePath { port: None, ..path }`, build unchanged) | 7 red out of 189 | `leading_zero_port…`, `location_port_keeps_the_shared_key_account…`, `location_port_on_an_unknown_suffix…`, `location_port_routes_the_request…`, `location_port_text_is_kept_as_written`, `portless_sas_token_is_not_sent…`, `two_ports_on_one_host…` |
| M4 the default port normalised away (`"443"` becomes no port) | 2 red out of 189 | `global_sas_token_never_goes…`, `location_port_text_is_kept_as_written` |
| M4b leading zeros normalised away (the text re-rendered as an integer) | 2 red out of 189 | `leading_zero_port…`, `location_port_text_is_kept_as_written` |
| M4c the empty port normalised away (`""` becomes no port) | 2 red out of 189 | `global_sas_token_never_goes…`, `location_port_text_is_kept_as_written` |
| M5 the wrong scheme for the endpoint (with a port, `as_endpoint` uses `as_http_scheme()`) | 1 red out of 189 | `location_port_reaches_the_endpoint_and_the_sas_host…` (its `abfs` row) |
| M6 the global-token pin ignores the port | 1 red out of 189 | `global_sas_token_never_goes…` |
| M8 the port digit check removed | 1 red out of 189 | `location_port_that_java_and_the_url_crate_read_differently…` |
| M10 the endpoint keeps an empty port as `:` | 2 red out of 189 | `location_port_keeps_the_shared_key_account…`, `location_port_text_is_kept_as_written` |
| M12 the port advice branch removed | 1 red out of 189 | `global_sas_token_never_goes…` |
| R1 refactor check: `split_raw_authority` ends the authority at 0 | 2 red out of 189 | `test_azdls_filesystem_root_resolves_to_empty_path`, `test_azdls_relative_path_filesystem_root_with_trailing_slash` (both older) |
| N1 the port-lost account inference removed (`if false`) | 1 red out of 189 | `location_port_keeps_the_shared_key_account…` |
| N2 the inference applied to unknown suffixes (suffix check removed) | 1 red out of 189 | `location_port_on_an_unknown_suffix…` |
| N3 the inference overrides a configured `adls.account-name` (account check removed) | 1 red out of 189 | `location_port_never_replaces_a_configured_account_name` (seam; equivalent on production paths, §9) |
| N4 the inference applied with a configured endpoint (endpoint check removed) | 1 red out of 189 | `location_port_leaves_a_configured_endpoint…` |

M1, M2 and M3 are the defect itself, split by where the port is lost. Each is caught on the wire, not
only in the recorder.

**Round 1.** The same harness ran on the round-1 code (`699646ff1`) with population **186**. M1-M6, M8, M10, M12 and R1
were red there too; their round-1 red sets also held the round-1 rejection test. Round 1's three
mutants of the rejection (M7 removed it, M9 ignored a chosen SAS token, M11 treated an empty port as a
port) each gave 1 red out of 186. Round 2 deletes that code, so they no longer apply.

**Round-1 M10 side effect.** Its run took 55 s, where every other run took 7 s of test time. §11.2 has
the cause and the fix. In round 2 the same mutant takes 10 s of wall time: the shared key is lost for
the `:` twin, the chain stops at the local bearer token, and the shared-key test goes red.

**Unkillable rows.** The `DataInvalid` rows for `:abc`, `:65536`, `:99999`, `:-1`, `:+443` and
`[::1]:8443` fail inside the `url` crate or in `parse_azure_storage_endpoint` before any code of this
unit runs. No mutant in this unit can reach them. They pin decision 7 against a later change that
parses ports leniently, and are not counted as coverage of this unit's code.

## 7. Gates

One `&&` chain, each step unpiped, run on the staged tree (`unit13/scripts/gates.sh` in round 1,
`unit13/r2/gates.sh` in round 2). The table is round 2; round 1 also passed every gate, with 186 and 111
tests.

| Gate | Exit |
|---|---|
| `cargo test -p iceberg-storage-opendal --all-features --lib` | 0 (189 passed) |
| `cargo test -p iceberg-storage-opendal --no-default-features --features opendal-azdls --lib` | 0 (114 passed; 1 warning, in an untouched file: `utils.rs` `is_truthy` unused) |
| `make check` (fmt, clippy `--all-targets --all-features --workspace -D warnings`, taplo, machete, agent-artifact, matrix-anchor, comment-block, file-size, lock-align script tests) | 0 |
| `make check-matrix-anchors` | 0 (88 rows anchored) |
| `typos` | 0 |
| `cargo deny check --disable-fetch` | 0 (`advisories ok, bans ok, licenses ok, sources ok`) |
| `cargo check --workspace --no-default-features` | 0 |
| `git diff --check 529b6c1bd` | 0 |

`make check` ran as `make -o install-cargo-machete -o install-taplo-cli check`, so it did not run
`cargo install` (both tools are already installed); every check it runs is the same. `cargo deny` ran
with `--disable-fetch` on the local advisory database, because the unit allows no network but Maven
Central. All cargo commands ran with `CARGO_NET_OFFLINE=true`, `taskset -c 16-31`, `-j8` (or
`CARGO_BUILD_JOBS=8`), `CARGO_CACHE_AUTO_CLEAN_FREQUENCY=never`, and a scratch `CARGO_TARGET_DIR`
(`unit13/tgt-ws` and `unit13/r2/tgt-ws` for the worktree, `unit13/tgt-old` and `unit13/r2/tgt-old` for
the old trees). After this section was written,
`typos`, `make check-matrix-anchors`, `make check-agent-artifacts`, `make check-comment-blocks` and
`git diff --check 529b6c1bd` ran again, in the commit's own `&&` chain.

The crate's integration targets need Docker and do not touch Azure. They were not run. Not verified:
a live Azure account, and Java itself (decoded, not run).

## 8. Behaviour changes (for RePark)

No public API changes. `AzureStoragePath` is `pub(crate)`.

- **Endpoint.** With no configured endpoint, a location with a port now sends its requests to that
  port: `https://<account>.dfs.<suffix>:<port>`, the port text as written. Before, every location went
  to 443. An empty port (`<host>:`) still goes to 443.
- **Per-host SAS key.** The lookup host keeps `:<port>` as written. `adls.sas-token.<host>:<port>` now
  applies; a portless key no longer applies to a location with a port; `:443`, `:08443` and `:` are
  each their own key.
- **Global `adls.sas-token`.** A location with a port (any, `:443` and `:` included) now fails
  `DataInvalid` (`adls.sas-token is not used for <host>:<port>. … It never goes to a location with a
  port. If this token is for <host>:<port>, set adls.sas-token.<host>:<port> instead.`). Before, the
  token went to port 443 of that account. With an endpoint in `AzdlsConfig` nothing changes.
- **`adls.account-key` without `adls.account-name`.** No change in kind: a location with a port signs
  with the shared key for the location's account exactly when its portless twin does (a known suffix,
  no configured endpoint). Round 1 (`699646ff1`) rejected this case; round 2 removes the rejection.
- **Cache.** Locations that differ only by port, or only by how the port is written, get separate
  operators.
- **A tab, LF or CR inside the port** now fails `DataInvalid`. Before, `url` removed it and the port
  was dropped.
- **Error precedence.** A location with a non-exact scheme now reports the scheme before an account
  mismatch (§3).

## 9. Found, not fixed

- **(R131) Ports Java accepts and `url` rejects.** `:+443`, `:-1` and ports above 65535 fail
  `DataInvalid` in the fork. Java reads `+443` as 443, `-1` as no port, and fails `99999` only when it
  connects (§2.5, §2.6). Fail-closed by the ruling.
- **(R131) IPv6 literals.** `abfss://fs@[::1]:8443/a` fails "No account name" in the fork. Java builds
  an IP-style client for it. Older than this unit.
- **(R131) Several `@`.** Unchanged: Java's host is the text after the first `@`, the fork's after the
  last. The port comes from the fork's host, so the divergence now also covers the port text.
- **Host header for an explicit default port.** reqwest drops `:443` from the `Host` header of an
  `https` URL; the decrypted probe for `:18443` shows `host: …:18443`. Java's Host header for an
  IP-style endpoint was not decoded. The destination is the same either way.
- **Configured endpoint with a port.** `match_path_with_config` requires a configured endpoint to end
  with the location's suffix, so `https://<host>:8443` as a configured endpoint fails. Older than this
  unit, and not reachable from properties.
- **`shared_key_account_name` and a configured `adls.account-name`.** Mutant N3 (§6) is equivalent on
  every production path: `match_path_with_config` rejects a location whose account differs from the
  configured one, so the inferred and the configured name are always equal. Only the seam test
  `test_location_port_never_replaces_a_configured_account_name` kills it.
- **The suffix list copies OpenDAL's.** If OpenDAL adds a suffix, a portless location on it infers an
  account and its ported twin does not, until `ACCOUNT_INFERENCE_ENDPOINT_SUFFIXES` follows.

## 10. Open for the Critic

- Decision 11 (round 2) sets the account only for a non-empty port. For an empty port the portless
  endpoint lets OpenDAL infer the same account, so the narrower condition changes no output; it keeps
  the fork out of the portless path.
- Decision 10 refuses the global token for `:443`, which is the same origin as the portless host. It
  follows Java's exact-string key, not the destination.
- The wire tests strip TLS in the forwarder; TLS on a non-443 port is shown only by the scratch probe
  (§5.2).

## 11. Round 2: the coordinator's ruling on decision 11

### 11.1 The change

The coordinator replaced round 1's decision 11, a `DataInvalid` rejection, with the ruling now in §3,
decision 11: a location with a port behaves like its portless twin for shared-key account inference.

- `properties.rs`: `ensure_account_key_has_account_name` and its call are gone.
  `ACCOUNT_INFERENCE_ENDPOINT_SUFFIXES` (beside `PUBLIC_CLOUD_ENDPOINT_SUFFIX`) and
  `shared_key_account_name` are new. `config_for_location` sets `account_name` from it. The global-SAS
  pin (decision 10) is unchanged.
- `location_port_tests.rs`: the round-1 rejection test is gone; the four round-2 tests of §5.3 are new.
- `azdls.rs` is unchanged in round 2.

### 11.2 The M10 incident, and how the tests avoid it

In round 1, mutant M10 made the `:` endpoint `https://myaccount.dfs.core.windows.net:`. OpenDAL then
inferred no account, and the run took 55 s where the others took 7 s (§6, round 1). That fits reqsign
trying IMDS at the link-local address `169.254.169.254` and timing out. It was the unit's only network
attempt outside Maven Central. Nothing answered.

reqsign fetches IMDS and client-secret tokens with its own `reqwest::Client::new()`, not with OpenDAL's
HTTP client, so the recorder cannot catch them. reqsign tries, in order: the SAS token and the shared key,
then the client secret, then workload identity, then IMDS (`loader.rs` 45-62). So every round-2 test in
which a mutant can drop the shared key also sets `adls.tenant-id`, `adls.client-id`,
`adls.client-secret` and `adls.authority-host = http://127.0.0.1:<port>` of a local `WireListener`:

- that listener answers the token request with `{"expires_in":3600,"access_token":"local-bearer-token"}`,
  so the chain stops at a local bearer token, and the storage request carries
  `Authorization: Bearer local-bearer-token`. A test asserts that header, or asserts that it is absent;
- if the listener answered an error, `get_client_secret_token` returns `Err`
  (`client_secret_credential.rs` 47-52) and the chain stops there too.

So no test can reach workload identity or IMDS. The token request goes to `127.0.0.1` only. reqsign's
client reads proxy variables; this shell sets none. On `699646ff1` the two red tests fail in
`create_operator`, at the round-1 rejection, before any request. The harness prints each mutant run's
wall time (§6): 10 s for every one of the 17 runs, compile included.

### 11.3 Red on `699646ff1`

The tree is `git archive 699646ff1` (`unit13/r2/oldtree`) with the round-2 test file in place of the
round-1 one. A script compared every file of `crates/storage/opendal` with `699646ff1`: only that test
file differs. It was built in its own target directory (`unit13/r2/tgt-old`), and the run printed
`Compiling iceberg-storage-opendal v0.9.1 (…/unit13/r2/oldtree/crates/storage/opendal)`.

Population **189**, result **2 red out of 189**, in 7.03 s:

```
test_location_port_keeps_the_shared_key_account_of_its_portless_twin
  resolve "abfss://myfs@myaccount.dfs.core.windows.net:43003/a.parquet": DataInvalid => Storage::Azdls:
  adls.account-key needs adls.account-name for myaccount.dfs.core.windows.net:43003, because the location has a port.
test_location_port_on_an_unknown_suffix_infers_no_account_as_its_portless_twin
  resolve "abfss://myfs@myaccount.dfs.example.invalid:8443/a.parquet": DataInvalid => Storage::Azdls:
  adls.account-key needs adls.account-name for myaccount.dfs.example.invalid:8443, because the location has a port.
```

The configured-endpoint test and the configured-account-name seam test are green on `699646ff1` by
design: round 1 exempted both cases from its rejection and passed the config through. Their evidence is
mutants N4 and N3 (§6).

Green on the fix: **189 passed** (186 − 1 + 4).
