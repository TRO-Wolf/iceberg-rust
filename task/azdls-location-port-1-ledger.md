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
unit as `git diff 529b6c1bd..HEAD`. Round 1 is `699646ff1`. Round 2 (§11, `12e1ef56f`) replaces
decision 11 by the coordinator's ruling. Round 3 (§12) is the commit after it: it corrects the Java
port claims after the Critic's offline Java run, and adds tests the Critic asked for. Round 4 (§13) is
the commit after `b7a84f13c`: IPv6 and trailing-character records, and a host guard in the test HTTP
client.
**Matrix:** row R131 (FileIO), status unchanged (✅). Residue (e) of AZDLS-OPERATOR-CACHE-KEY-1 is fixed.
**Files:**

| File | Lines at `529b6c1bd` → now | Change |
|---|---|---|
| `crates/storage/opendal/src/azdls.rs` | 966 → 775 | `AzureStoragePath.port`; `as_endpoint` adds the port; `split_raw_authority` and `raw_location_port`; two test literals get `port: None`; the endpoint and cache tests move out (below) |
| `crates/storage/opendal/src/azdls/endpoint_tests.rs` | new → 254 | the 228 test lines that followed `test_azure_storage_path_endpoint` in `azdls.rs`, moved verbatim (4-space dedent, checked by script), plus header and imports |
| `crates/storage/opendal/src/azdls/properties.rs` | 893 → 933 (round 1) → 926 | `host()` adds the port; the global-token pin needs no port; one advice branch; declares the test module; round 2 replaces the account-key rejection with `shared_key_account_name` |
| `crates/storage/opendal/src/azdls/properties/location_port_tests.rs` | new → 529 (round 1) → 637 (round 2) → 726 (round 3) → 737 | the 15 tests of §5.3 (round 2 removes one and adds four; round 3 splits one and adds two; round 4 moves and adds rows) |
| `crates/storage/opendal/src/utils/wire_test_support.rs` | 809 → 842 (round 4) | test-only: `plain_http_client` refuses every host but its own and loopback addresses, and follows no redirect |
| `docs/parity/GAP_MATRIX.md`, this ledger | | one dated R131 sentence; this record |
| `task/azdls-sas-token-scope-1-ledger.md` | | round 3: one dated correction line under §8 "Corrected in round 2" |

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
- Offsets 9-24, before that parse: the builder hands its blob client the endpoint rewritten the other
  way, `endpointToDesiredEndpoint(endpoint, "blob", "dfs")`, so `.dfs.` becomes `.blob.`. A bad port
  first fails in `BlobContainerClientBuilder.endpoint` (offset 21). Round 3: the Critic's offline Java
  run (§12.2) shows that throw for `:abc`: `IllegalArgumentException("The Azure Storage Blob endpoint
  url is malformed.")`, caused by `MalformedURLException: Error at index 0 in: "abc"`.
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
99999, and `:abc` throws `NumberFormatException`.

**Corrected in round 3.** Before that, `java.net.URL(String)` trims every leading and trailing
character at or below U+0020 from the whole spec. Java's endpoint is `"https://" + host`, so a
space or C0 control character right after the port digits is the last character of the spec, and
`URL` drops it before the port is read. Round 4: only those characters. A trailing NBSP or DEL is above
U+0020, and Java fails it (`Error at index 4`, Critic run). The Critic's offline Java run (§12.2) shows it: for
`:8443` followed by a tab, LF, CR, space or U+0001, Java sends the request to port 8443, and looks up
the SAS key with that character kept in the host text. Only a character between or before the digits
reaches `parseInt`: `:84\t43` and `:84\n43` fail with `MalformedURLException: Error at index 2`, and
`:\t8443` at index 0. The wrapping is now known: `URL` turns the `NumberFormatException` into a
`MalformedURLException` with the same message, and the blob builder turns that into
`IllegalArgumentException` (§2.4).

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
| `<h>:99999` | `<h>:99999` | IP style; the client builds and the request reaches the HTTP client with port 99999 (Critic run); no real connection can use it |
| `<h>:8443` + tab, LF, CR, space or U+0001 | `<h>:8443` + that character | `URL` trims the character (§2.5); IP style; port 8443 (Critic run) |
| `<h>:84\t43`, `<h>:84\n43`, `<h>:\t8443` | the raw text | `IllegalArgumentException` at client build (Critic run, §2.5) |
| `<h>:abc` | `<h>:abc` (looked up before the endpoint) | `IllegalArgumentException` at client build, from the blob builder (§2.4) |
| `<h>:` + tab | `<h>:` + tab | `URL` trims the tab; port -1, not IP style; port 443 (Critic run, round 4) |
| `<h>:8443` + NBSP or DEL | the raw text | `IllegalArgumentException` at client build, `Error at index 4` (Critic run, round 4) |
| `<h>` + tab + `:8443` | the raw text | `IllegalArgumentException("The Azure Storage Blob endpoint url is malformed.")`; its `MalformedURLException` cause says "Illegal character found in host: control char (code=9)" (Critic run) |
| `[::1]:8443` | `[::1]:8443` | the client builds (`fs url: https://[::1]:8443//myfs`), but every request fails before it is sent: `getProperties` and `delete` with `NumberFormatException: For input string: ":1]:8443"` in azure-core `UrlBuilder.with`, `listPaths` in `StorageImplUtils.sendRequest` (Critic run, round 4) |
| any of the four schemes | the same | the same: no class reads the scheme (AZDLS-HTTPS-ENDPOINT-1 §2.3) |

The IP-style account name `""` does not change the request path (§2.4, `RestProxyBase`). The shared key
signs with its own configured account name. The Host header Java sends for an explicit port was not
decoded.

**Which host gets the request (round 3).** The Data Lake client uses the `.dfs.` endpoint and its blob
client the `.blob.` endpoint (§2.4, offsets 0-24). Java's stat, `getProperties`, goes through the blob
client. So for `abfss://myfs@myaccount.dfs.core.windows.net:8443/a.parquet` Java sends
`HEAD https://myaccount.blob.core.windows.net:8443/myfs/a.parquet` (Critic run). The fork sends every
request to the `.dfs.` host. Account, port and token are the same, so nothing leaks (§9).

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
7. **Fail closed** (corrected in round 3). The fork now checks that the raw port text is ASCII digits
   only and fails `DataInvalid` ("Port has a character that is not an ASCII digit") otherwise. `url`
   rejects some other shapes first ("Failed to parse url"), as before. Two groups:
   - **Java fails too.** `:abc`; a tab or line break between or before the digits (`:84\t43`,
     `:84\n43`, `:\t8443`); a trailing NBSP or DEL; and an IPv6 literal (decision 8). `url` removes
     the tab or line break and reads 8443; Java's `parseInt` fails (§2.5). The fork's digit check is new
     for these.
   - **Java accepts; the fork fails closed (named divergence).** `:+443`, `:-1`, ports above 65535,
     and a port followed by a space or a C0 control character (`:8443` plus a tab, LF, CR, space or
     U+0001), also when the port is empty (`<h>:` plus a tab: Java goes to 443 with the key `<h>:` plus
     the tab). Java trims that last character, connects to the port and keys the SAS token on the host
     text with the character. For a tab, LF or CR, `url` also reads the same port, so Java and `url`
     agree, and only the fork's digit check refuses it. A space or U+0001 fails inside `url`. Round 1
     said Java fails on all of these; that was wrong for a trailing character. Round 3 said "whitespace";
     round 4 narrows it to a space or a C0 control character.
8. **IPv6 literal.** Unchanged: `[::1]` has no `.`, so `parse_azure_storage_endpoint` fails with
   "No account name" before the port is read. Corrected in round 4: Java builds the client, but every
   request fails before it is sent (§2.6). So both refuse it; there is no divergence to name.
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
- **Host guard (round 4).** `plain_http_client` sends a request only when its host is one of the hosts
  it resolves to the listener, or a loopback IP address. Any other host fails at once with a permanent
  error that starts `the test HTTP client refuses host`, so it is never looked up in DNS and never
  retried. `stat_each` fails on that error with its text. §13 has the proof.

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
| `test_location_port_that_java_also_rejects_is_data_invalid` (round 3; was half of the round-1 `…_that_java_and_the_url_crate_read_differently_…`) | `:84\t43`, `:84\n43` and `:\t8443` fail the digit check (new); `:abc`, `:8443` plus NBSP and `:8443` plus DEL stay `DataInvalid` in `url`; `[::1]:8443` fails "No account name" (round 4 moves the last three rows here) |
| `test_location_port_that_java_accepts_is_data_invalid_in_the_fork` (round 3; the other half) | named divergence, decision 7: `:8443` plus a tab, LF or CR, and `:` plus a tab (round 4), fail the digit check (new); `:8443` plus a space or U+0001, `:+443`, `:-1`, `:65536`, `:99999` fail in `url` |
| `test_location_port_error_redacts_the_location` (round 3) | the digit-check message for `abfss://fs:pw-secret@…:84\t43/a?sig=sig-secret#frag-secret` holds none of the three secrets, in `{}` or `{:?}` |
| `test_location_port_routes_the_request_to_that_port_with_its_sas_token` | wire: the port listener gets `sig=port-token`; the decoy gets the portless location with `sig=portless-token` |
| `test_portless_sas_token_is_not_sent_to_a_location_with_a_port` | wire: the port listener gets no `sig`, and the head carries `Authorization: SharedKey myaccount:`; the decoy gets the portless token for the portless location |
| `test_two_ports_on_one_host_get_two_operators` | two ports, two operators (`Arc::ptr_eq` both ways, 2 cache entries); each listener gets only its own requests; the decoy gets none |
| `test_leading_zero_port_reaches_the_port_with_its_own_sas_token` | wire: `:0<port>` reaches `<port>` with the `:0<port>` key, `:<port>` with its own key; two cache entries |
| `test_global_sas_token_never_goes_to_a_location_with_a_port` | `:8443`, `:443` and `:` fail `DataInvalid` with the port advice and no token text; the portless location still gets the global token |
| `test_location_port_keeps_the_shared_key_account_of_its_portless_twin` (round 2; round 3 runs it for `abfss` on `core.windows.net`, `abfs` on `core.usgovcloudapi.net` and `wasbs` on `core.chinacloudapi.cn`) | wire: with `adls.account-key` and no `adls.account-name`, the `:<port>` location reaches the port listener, and its portless and `:` twins reach the decoy; all three heads carry `Authorization: SharedKey myaccount:`; the local token listener gets nothing |
| `test_global_sas_token_with_a_configured_endpoint_still_reaches_a_location_with_a_port` (round 3) | decision 10, configured-endpoint half: with an endpoint in `AzdlsConfig` and the account pin, a `:8443` location sends the global token to the configured endpoint |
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
rejects them (§6). Round 3 splits this test in two (§12); its round-1 row `:8443\n` was wrongly listed
as a shape Java rejects.

### 5.4 Green on the fix

`cargo test -p iceberg-storage-opendal --all-features --lib`: **192 passed** after round 3 (177 + 15).
Round 1 gave 186 (177 + 9); round 2 gave 189.

## 6. Mutants

The scratch harness applies one mutant at a time (`unit13/scripts/mutate.py` in round 1,
`unit13/r2/mutate_r2.py` in round 2, `unit13/r3/mutate_r3.py` in round 3):

- Each mutant is an exact text anchor. The harness hard-fails when the anchor does not occur exactly
  once.
- It runs the suite, then writes the original text back (a plain write, so a new mtime), and checks the
  file's md5 against the pre-run value. It hard-fails when a run prints no `Compiling
  iceberg-storage-opendal` line.
- After the last mutant it runs the suite once more. Rounds 2 and 3 also print each run's wall time.

The table is round 3, on the round-3 code: every earlier mutant again, plus the Critic's C3, C7 and
C11. Every run printed `Compiling iceberg-storage-opendal v0.9.1 (…/iceberg-rust-ws/crates/storage/opendal)`
and took 10 to 12 s of wall time, compile included. The final restore run printed the same line and
gave **192 passed**. `azdls.rs`, `properties.rs`, `lib.rs` and the test file matched their pre-run md5
after all runs. All cargo calls had `CARGO_NET_OFFLINE=true`.

Population: the full `cargo test -p iceberg-storage-opendal --all-features --lib` suite, **192**. Short
names drop the module prefix and the `test_` prefix.

| Mutant | Result | Red tests |
|---|---|---|
| M1 the port dropped from the endpoint (`as_endpoint` filters `endpoint_port()` to `None`) | 8 red out of 192 | `leading_zero_port_reaches_the_port…`, `location_port_keeps_the_shared_key_account…`, `location_port_on_an_unknown_suffix…`, `location_port_reaches_the_endpoint_and_the_sas_host…`, `location_port_routes_the_request…`, `location_port_text_is_kept_as_written`, `portless_sas_token_is_not_sent…`, `two_ports_on_one_host…` |
| M2 the port dropped from the SAS host (`host()` filters `port` to `None`) | 6 red out of 192 | `global_sas_token_never_goes…`, `leading_zero_port…`, `location_port_reaches_the_endpoint…`, `location_port_routes_the_request…`, `location_port_text_is_kept_as_written`, `portless_sas_token_is_not_sent…` |
| M3 the port dropped from the cache key (key `AzureStoragePath { port: None, ..path }`, build unchanged) | 7 red out of 192 | `leading_zero_port…`, `location_port_keeps_the_shared_key_account…`, `location_port_on_an_unknown_suffix…`, `location_port_routes_the_request…`, `location_port_text_is_kept_as_written`, `portless_sas_token_is_not_sent…`, `two_ports_on_one_host…` |
| M4 the default port normalised away (`"443"` becomes no port) | 2 red out of 192 | `global_sas_token_never_goes…`, `location_port_text_is_kept_as_written` |
| M4b leading zeros normalised away (the text re-rendered as an integer) | 2 red out of 192 | `leading_zero_port…`, `location_port_text_is_kept_as_written` |
| M4c the empty port normalised away (`""` becomes no port) | 2 red out of 192 | `global_sas_token_never_goes…`, `location_port_text_is_kept_as_written` |
| M5 the wrong scheme for the endpoint (with a port, `as_endpoint` uses `as_http_scheme()`) | 1 red out of 192 | `location_port_reaches_the_endpoint_and_the_sas_host…` (its `abfs` row) |
| M6 the global-token pin ignores the port | 1 red out of 192 | `global_sas_token_never_goes…` |
| M8 the port digit check removed | 3 red out of 192 | `location_port_error_redacts_the_location`, `location_port_that_java_accepts_is_data_invalid_in_the_fork`, `location_port_that_java_also_rejects_is_data_invalid` |
| M10 the endpoint keeps an empty port as `:` | 2 red out of 192 | `location_port_keeps_the_shared_key_account…`, `location_port_text_is_kept_as_written` |
| M12 the port advice branch removed | 1 red out of 192 | `global_sas_token_never_goes…` |
| R1 refactor check: `split_raw_authority` ends the authority at 0 | 2 red out of 192 | `test_azdls_filesystem_root_resolves_to_empty_path`, `test_azdls_relative_path_filesystem_root_with_trailing_slash` (both older) |
| N1 the port-lost account inference removed (`if false`) | 1 red out of 192 | `location_port_keeps_the_shared_key_account…` |
| N2 the inference applied to unknown suffixes (suffix check removed) | 1 red out of 192 | `location_port_on_an_unknown_suffix…` |
| N3 the inference overrides a configured `adls.account-name` (account check removed) | 1 red out of 192 | `location_port_never_replaces_a_configured_account_name` (seam; equivalent on production paths, §9) |
| N4 the inference applied with a configured endpoint (endpoint check removed) | 1 red out of 192 | `location_port_leaves_a_configured_endpoint…` |
| C3 (Critic) a configured endpoint no longer exempts a ported location from the port pin | 1 red out of 192 (Critic: 0 of 189 in round 2) | `global_sas_token_with_a_configured_endpoint_still_reaches…` |
| C7 (Critic) the suffix list loses `core.usgovcloudapi.net` and `core.chinacloudapi.cn` (`.invalid` added) | 1 red out of 192 (Critic: 0 of 189) | `location_port_keeps_the_shared_key_account…` (its `abfs` usgov row) |
| C11 (Critic) the port error prints `location` in place of `redacted_location(location)` | 1 red out of 192 (Critic: 0 of 189) | `location_port_error_redacts_the_location` |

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
`unit13/r2/gates.sh` in round 2, `unit13/r3/gates.sh` in round 3, `unit13/r4/gates.sh` in round 4).
The table is rounds 3 and 4, which gave the same numbers; rounds 1 and 2 also passed every gate, with
186 and 111, then 189 and 114 tests.

| Gate | Exit |
|---|---|
| `cargo test -p iceberg-storage-opendal --all-features --lib` | 0 (192 passed) |
| `cargo test -p iceberg-storage-opendal --no-default-features --features opendal-azdls --lib` | 0 (117 passed; 1 warning, in an untouched file: `utils.rs` `is_truthy` unused) |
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
(`unit13/tgt-ws`, `unit13/r2/tgt-ws`, `unit13/r3/tgt-ws` and `unit13/r4/tgt-ws` for the worktree,
`unit13/tgt-old` and `unit13/r2/tgt-old` for the old trees). After this section was written,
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
- **A tab, LF or CR in the port text** now fails `DataInvalid`, also right after the digits. Before,
  `url` removed it and the port was dropped. Java fails such a character between or before the digits,
  and accepts one after them (§9).
- **Error precedence.** A location with a non-exact scheme now reports the scheme before an account
  mismatch (§3).

## 9. Found, not fixed

- **(R131) Ports Java accepts and the fork rejects.** `:+443`, `:-1`, ports above 65535, and a port
  followed by a space or a C0 control character (`:8443` plus a tab, LF, CR, space or U+0001, and the
  empty port `:` plus a tab) fail `DataInvalid` in the fork. Java reads `+443` as 443 and `-1` as no
  port, builds a client for `99999` that cannot connect, and trims a trailing space or C0 control
  character, connects to the port (443 for the empty port), and keys the SAS token on the host text with
  that character (§2.5, §2.6, corrected in rounds 3 and 4). Fail-closed by the ruling (decision 7). For a
  trailing tab, LF or CR, `url` and Java agree on the port; only the fork's digit check refuses it. A
  trailing NBSP or DEL fails in both.
- **(R131) A tab before the port's `:` (residue (b)).** `abfss://myfs@myaccount.dfs.core.windows.net\t:8443/a`
  resolves in the fork: `url` removes the tab, the endpoint gets `:8443` and the SAS key is
  `myaccount.dfs.core.windows.net:8443`. Java fails it ("Illegal character found in host: control char
  (code=9)", Critic run). This is residue (b) of AZDLS-RELATIVE-PATH-1, still deferred; it now also
  decides the port key.
- **(R131) Java's stat goes to the `.blob.` host (outside this diff).** Java's `getProperties` uses the
  blob client, whose endpoint the builder rewrites to `.blob.` (§2.4, offsets 9-24; §2.6). The fork
  sends every request to `.dfs.`. The account, the port and the token are the same either way, so
  nothing leaks. The AZDLS-SAS-TOKEN-SCOPE-1 ledger §8 now carries a dated correction line.
- **IPv6 literals (corrected in round 4).** `abfss://fs@[::1]:8443/a` fails "No account name" in the
  fork, which is older than this unit. Java builds an IP-style client for it, but every request fails
  before it is sent (§2.6). So both refuse it, and R131 no longer lists it as a divergence.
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
- **Advice order is not pinned (Critic S4-7).** For a sovereign-cloud location with a port, the port
  advice comes first. Swapping it with the suffix advice (Critic mutant C12) leaves 0 red: no test has
  both a port and a non-public suffix with the global token. Both texts are true for that location.
- **reqsign's token client reads proxy variables (Critic S4-8).** reqsign builds its client-secret
  request with `reqwest::Client::new()`, which honours `HTTP_PROXY` and `HTTPS_PROXY`. In a proxied
  environment the tests' dummy token request to `127.0.0.1` could go to the proxy, and carry the dummy
  client secret. No proxy is set in this shell or in CI.
- **The first `@` instead of the last (Critic S4-9).** Critic mutant C8 takes the port from the text
  after the first `@`. It survives: it can only turn an accepted location into `DataInvalid`, never move
  a request, because `url` has already split the authority at the last `@`. Near-equivalent.
## 10. Open for the Critic

- Decision 11 (round 2) sets the account only for a non-empty port. For an empty port the portless
  endpoint lets OpenDAL infer the same account, so the narrower condition changes no output; it keeps
  the fork out of the portless path.
- Decision 10 refuses the global token for `:443`, which is the same origin as the portless host. It
  follows Java's exact-string key, not the destination.
- The wire tests strip TLS in the forwarder; TLS on a non-443 port is shown only by the scratch probe
  (§5.2) and the Critic's two-server probe. The Critic accepted this (S4-6).
- Decision 7 refuses shapes Java accepts (§9). The ruling keeps that fail-closed; a later unit could
  trim a trailing space or C0 control character as Java's `URL` does.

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

## 12. Round 3: the Critic's review of `529b6c1bd..12e1ef56f`

### 12.1 Outcome

The independent Critic returned NOT CONVERGED on one ledger claim (S2-1); it found the code sound. It
reproduced 9 red of 186 (round 1) and 2 red of 189 (round 2), matched 14 of the mutants, saw every test
connect only to `127.0.0.1` under `strace`, and confirmed the port on both trees with two
`openssl s_server` probes. Its evidence is in scratch `u13critic/`. No production code changes in round
3; the code stays fail-closed.

### 12.2 S2-1: the Java port claim (ledger and R131)

The Critic ran Java offline: iceberg-azure 1.10.0 with its runtime dependencies, a recording HTTP
client, no network (`u13critic/logs/java-port-probe.txt`). For `:8443` followed by a tab, LF, CR, space or
U+0001, Java sent `HEAD https://myaccount.blob.core.windows.net:8443/myfs/a.parquet?sv=2024-01-01&sig=hostkey`,
with the SAS key looked up on the host text that keeps the character. Round 1's decision 7 said Java
fails a tab or line break in the port; that holds only between or before the digits (`:84\t43` and
`:84\n43` fail at index 2, `:\t8443` at index 0).

Changes: §2.4 (the blob builder's rewrite and its first throw, which also answers S4-4), §2.5 (the
`URL` trim), §2.6 (new rows and the `.blob.` stat), decision 7 (two groups), §9 (the divergence now
includes a trailing whitespace or C0 control character), and R131. The round-1 test
`test_location_port_that_java_and_the_url_crate_read_differently_is_data_invalid` is split:
`…_that_java_also_rejects_…` holds the shapes Java fails too, and `…_that_java_accepts_…_in_the_fork`
holds the named divergence, `:8443\n` included. New rows: `:84\n43`, `:\t8443`, `:8443\t`, `:8443\r`,
`:8443 ` and `:8443\u{1}`.

### 12.3 Tests for the Critic's surviving mutants

| Critic item | Mutant | Test | Result (population 192) |
|---|---|---|---|
| S3-1 | C11: the port error prints the raw location | new `test_location_port_error_redacts_the_location` | 1 red out of 192 |
| S4-1 | C3: a configured endpoint no longer exempts a ported location from the port pin | new `test_global_sas_token_with_a_configured_endpoint_still_reaches_a_location_with_a_port` | 1 red out of 192 |
| S4-2 | C7: the suffix list loses the usgov and china entries | `test_location_port_keeps_the_shared_key_account_of_its_portless_twin`, now over three suffixes with a `wasbs` row | 1 red out of 192 |

C11's failure shows the leak it guards: `pw-secret in DataInvalid => AzureStoragePath: Port has a
character that is not an ASCII digit: abfss://fs:pw-secret@…`. The twin test's new rows also start a
local token listener each, so C7 ends at the local bearer token, not at IMDS (10-12 s per run).

### 12.4 Records (no code)

- S4-3, S4-7, S4-8, S4-9 and the `.blob.` stat are in §9.
- S4-5: R131 now says the global token is refused for a location with a port only when no endpoint is
  configured.
- The AZDLS-SAS-TOKEN-SCOPE-1 ledger §8 carries a dated line: its "Corrected in round 2" note is
  incomplete, because Java's stat goes to the `.blob.` host.
- S4-6 (accepted, no change): TLS on a non-443 port stays shown by the scratch probes only; a committed
  TLS test would need a dev-dependency.

## 13. Round 4: the Critic's re-review of `b7a84f13c`

The Critic converged on `b7a84f13c`. It killed C3, C7 (and C7a, C7b, C7c), C11, C20 and C22 with
population 192 under `unshare -rn`, and confirmed that round 3 changed no production code. Its new Java
evidence is in scratch `u13critic/r3/logs/` (`java-ipv6-probe.txt`, `java-port-probe-r3.txt`). Round 4
changes records and test code only. No production code changes.

### 13.1 Records

- **S3, IPv6.** Java builds the client for `abfss://myfs@[::1]:8443/a.parquet`, but every request fails
  before it is sent (§2.6). Decision 8, §2.6, §9 and R131 are corrected, and IPv6 leaves R131's "Java
  accepts" list. The `[::1]:8443` row moves to `test_location_port_that_java_also_rejects_is_data_invalid`.
- **S4-1, "whitespace" was too wide.** Java's `URL` trims only characters at or below U+0020. A trailing
  NBSP or DEL fails in Java (`Error at index 4`) and in the fork. Decision 7, §2.5, §9 and R131 now say "a
  space or a C0 control character". The empty-port form joins the divergence: for `<h>:` plus a tab, Java
  goes to 443 with the key `<h>:` plus the tab, and the fork fails `DataInvalid`. New test rows: `:` plus a
  tab (accept group), `:8443` plus NBSP and `:8443` plus DEL (Java-also-rejects group).
- **S4-2.** The §2.6 row for a tab before `:8443` now names the thrown exception,
  `IllegalArgumentException("The Azure Storage Blob endpoint url is malformed.")`, and gives
  "Illegal character found in host: control char (code=9)" as its `MalformedURLException` cause.

### 13.2 S4-3: the test HTTP client cannot leave the box

The Critic's mutant H1 sends the `wasb[s]` endpoint to the `.blob.` host. On `b7a84f13c` it went red (5 of
192), but `plain_http_client` resolves only the hosts it names, so reqwest asked DNS for the `.blob.`
host: the Critic's `strace` showed 48 connects to `127.0.0.53:53` and 2 to the nscd socket. Outside a
network namespace that lookup leaves the box, and a signed request to a real Azure host could follow. The
pattern is older than this unit.

The fix is in `plain_http_client`, which every Azure, S3, GCS and OSS wire test shares:

- a `HostGuardedClient` wraps the reqwest client. It refuses any host that is not in the client's
  resolve list and is not a loopback IP address, with the permanent error above (no retry, no DNS);
- the reqwest client follows no redirect, so a listener cannot send it elsewhere;
- the recorders (`RequestRecorder`, the properties tests' `RecordingFetcher`, and `RequestForwarder`
  without a client) send nothing, so they need no guard. `RequestForwarder` with a client sends through
  `plain_http_client`, so the guard covers it.

The S3, GCS and OSS wire tests call `plain_http_client(&[], listener)` with a `127.0.0.1` endpoint, which
is why loopback addresses pass. All 192 tests stay green.

**Proof** (`unit13/r4/h1_strace.py`). The test binary ran under `strace -f -qq -e trace=connect`, in
scratch target directory `unit13/r4/tgt-ws`, with `CARGO_NET_OFFLINE=true`:

| Run | Build | Result | `connect` calls | Addresses |
|---|---|---|---|---|
| baseline (round-4 code) | the binary of the green run | 192 passed | 135 | `127.0.0.1` only; no `AF_UNIX`, no port 53 |
| H1 (the Critic's anchor, applied alone) | `Compiling iceberg-storage-opendal v0.9.1 (…/iceberg-rust-ws/crates/storage/opendal)` | **5 red out of 192** | 132, all `AF_INET` | `127.0.0.1` only; no `AF_UNIX`, no port 53 |
| restore | `Compiling iceberg-storage-opendal …` again; `azdls.rs` md5 matches | 192 passed | 135 | `127.0.0.1` only |

H1's red tests: `test_location_port_keeps_the_shared_key_account_of_its_portless_twin`,
`test_location_port_reaches_the_endpoint_and_the_sas_host_for_every_scheme`,
`test_location_endpoint_uses_https_for_every_scheme`, `test_per_host_sas_token_for_wasb_uses_the_blob_host_key`,
`test_azure_storage_path_endpoint`. The wire test fails on the guard, with its row named:

```
"wasbs://myfs@myaccount.blob.core.chinacloudapi.cn:38003/a.parquet": Unexpected => Failure in doing io
operation, source: Unexpected (persistent) at stat, context: { service: azdls, path: a.parquet } => the
test HTTP client refuses host "myaccount.blob.core.chinacloudapi.cn"; it routes only
["myaccount.dfs.core.chinacloudapi.cn"] and loopback addresses
```

`strace` was available. `unshare` was not needed: the trace shows no non-loopback connect and no DNS.
