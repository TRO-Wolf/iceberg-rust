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

# Ledger — AZDLS-SAS-TOKEN-SCOPE-1: an Azure SAS token goes only to the host it is for

**Ledger id:** `AZDLS-SAS-TOKEN-SCOPE-1-2026-11-30`
**Branch:** `fix/azdls-sas-token-scope`, cut from main `b2c8a8155` (#392 merged).
**Matrix:** row R131 (FileIO), status unchanged (✅). Residue (d) of AZDLS-OPERATOR-CACHE-KEY-1 is fixed
for SAS tokens. A dated sentence names the behaviour change and the remaining residue.
**Files:**

- `crates/storage/opendal/src/azdls/properties.rs` (new): `azdls_config_parse` and its test, moved
  verbatim from `azdls.rs`; the per-host SAS map; the SAS choice for one location; the storage
  constructor the factory calls; the new tests.
- `crates/storage/opendal/src/azdls.rs`: declares the child module, threads the per-host map into the
  operator build, drops the moved code.
- `crates/storage/opendal/src/lib.rs`: the `OpenDalStorage::Azdls` field, the factory arm, the
  `create_operator` arm, one test literal.
- `crates/iceberg/src/io/storage/config/mod.rs`: one row in the secret-key superset pin.
- `docs/parity/GAP_MATRIX.md`, this ledger.

No `Cargo.toml`, `Cargo.lock` or `deny.toml` change. `crates/storage/` has no `map.md`. The new
directory `crates/storage/opendal/src/azdls/` gets none, because the surrounding tree does not use the
convention.

**File sizes.** `azdls.rs` goes from 992 to 897 lines (default ceiling 1000). `lib.rs` stays at 1934,
its legacy ceiling. `properties.rs` is new, under 1000. No ceiling changes.

## 1. Defect

Three facts in `b2c8a8155` combine:

1. `azdls_config_parse` reads only the global `adls.sas-token` into `AzdlsConfig.sas_token`. It never
   reads `adls.sas-token.<host>`.
2. No code sets an Azure endpoint from properties. `iceberg::io` has no `adls.endpoint` constant, and
   `azdls_config_parse` never writes `AzdlsConfig.endpoint` (a grep of `crates/storage/opendal/src`
   finds `endpoint: Some(` only in test fixtures; OSS, GCS and S3 parse an endpoint, Azure does not).
   So in production `azdls_config_build` always takes the endpoint from the location:
   `AzureStoragePath::as_endpoint` gives `<http scheme>://<account>.dfs.<suffix>`.
3. `match_path_with_config` checks the account only when `adls.account-name` is set, and the endpoint
   suffix only when `config.endpoint` is set, which never happens in production.

`azdls_config_build` starts from `config.clone().into_builder()`, so every operator carries the one
global token. OpenDAL 0.55 passes `sas_token` to reqsign 0.16.5. reqsign tries the SAS before every
other credential (`azure/storage/loader.rs`, `load_via_config`) and appends it to the query of every
request (`azure/storage/signer.rs`, `query_append`).

So the fork sent the global token to any endpoint suffix a location named, and to any account when no
account was configured. Locations come from table metadata and catalog responses. A location such as
`abfss://fs@victim.dfs.attacker.example/x` sent the token to a host the operator never chose.

### 1.1 Proof on the unfixed code

The red-on-old run in §5.2 shows it on the wire. `test_per_host_sas_token_is_used_where_the_global_token_is_not_pinned`
configures only a global token (no account) and a per-host token for `otheraccount.dfs.core.windows.net`.
On `b2c8a8155` the recorded request was:

```
HEAD http://otheraccount.dfs.core.windows.net/myfs/a.parquet?action=getStatus&sv=2024-01-01&sig=global-token HTTP/1.1
```

`test_global_sas_token_without_account_name_fails_closed_for_any_host` shows the old code building an
operator for `abfss://myfs@victim.dfs.attacker.invalid/a.parquet`, with endpoint
`https://victim.dfs.attacker.invalid` (from the operator's `Debug`). The old build copies the global
token into that operator's config (§1).

## 2. Java oracle

### 2.1 Artifacts

Copied into this unit's scratch directory. The three `iceberg-azure` jars came from the scratch
directory the orchestrator named (`unit7-critic/jars/`); their sha256 values match
AZDLS-OPERATOR-CACHE-KEY-1 §2.1. The two
`iceberg-core` jars came from the local Maven repository, for `PropertyUtil`.

| Artifact | sha256 |
|---|---|
| `iceberg-azure-1.10.0.jar` | `52ed0d2c1c784840eee4874afe827086770b92d6111aee39eabf2485bd3f5062` |
| `iceberg-azure-1.11.0.jar` | `4b42a12f522bbb95053f6b4a7b06d724a51f3b9b4e988edc310148080ef05347` |
| `iceberg-azure-1.12.0.jar` | `62be437a171d7def2805e8cb33d6c9a70ea7fa93cfaf8d6390479a41d3981057` |
| `iceberg-core-1.10.0.jar` | `54091489dbdcb31b5a4514372abfc908a7b0be69f76e785f1e82279be4fbd6cc` |
| `iceberg-core-1.11.0.jar` | `53b9eb7a8c34fb9958ea7d9a4d19ba5bc96f592d0f05e8625b0778c70b1f0090` |

Decoded with JDK 11 `javap -c -p -constants`, and `javap -v -p` for bootstrap arguments. Classes:
`AzureProperties`, `AzureProperties$1`, `adlsv2.ADLSFileIO`, `adlsv2.ADLSLocation`,
`adlsv2.VendedAdlsCredentialProvider`, `adlsv2.VendedAzureSasCredentialPolicy`, and core
`util.PropertyUtil`. No `iceberg-core-1.12.0.jar` was on disk, so `PropertyUtil` 1.12.0 is not
decoded. The 1.12.0 `AzureProperties` call site is the same as 1.11.0 (§2.6).

### 2.2 `AzureProperties`: keys and maps

Constants (1.10.0; the same values in 1.11.0 and 1.12.0):

| Constant | Value |
|---|---|
| `ADLS_SAS_TOKEN_PREFIX` | `adls.sas-token.` |
| `ADLS_SAS_TOKEN_EXPIRES_AT_MS_PREFIX` | `adls.sas-token-expires-at-ms.` |
| `ADLS_CONNECTION_STRING_PREFIX` | `adls.connection-string.` |
| `ADLS_SHARED_KEY_ACCOUNT_NAME` / `_KEY` | `adls.auth.shared-key.account.name` / `.key` |
| `ADLS_TOKEN` | `adls.token` |
| `ADLS_REFRESH_CREDENTIALS_ENDPOINT` | `adls.refresh-credentials-endpoint` |
| `ADLS_REFRESH_CREDENTIALS_ENABLED` | `adls.refresh-credentials-enabled` |

No class in the three jars has the bare string `adls.sas-token`. A scan of the `Utf8` constants of
every class (11 in 1.10.0, 16 in 1.11.0 and 1.12.0) finds only `adls.sas-token.` and
`adls.sas-token-expires-at-ms.` in `AzureProperties`, and the two recipes in
`VendedAdlsCredentialProvider` (§2.6). The global key is fork-only.

Constructor `AzureProperties(Map)`, 1.10.0:

```
18: aload_0 ; 19: aload_1 ; 20: ldc "adls.sas-token."
22: invokestatic PropertyUtil.propertiesWithPrefix(Map, String)
25: putfield adlsSasTokens
28-35: the same with "adls.connection-string." -> adlsConnectionStrings
38-98: shared key needs both name and key (checkArgument), else neither
205-217: token = props.get("adls.token")
```

1.11.0 and 1.12.0 make the same two calls at offsets 25-32 and 35-42.

`PropertyUtil.propertiesWithPrefix(Map, String)` (core 1.10.0, offsets 0-75): a null or empty map
gives an empty map. Otherwise `entrySet().stream().filter(lambda$0).collect(toMap(lambda$1,
Entry::getValue))`. `lambda$0` is `key.startsWith(prefix)`. `lambda$1` is
`key.replaceFirst(prefix, "")` in 1.10.0 and `key.substring(prefix.length())` in 1.11.0. After the
`startsWith` filter both remove the leading prefix: the regex `adls.sas-token.` matches at index 0,
and that is the leftmost match. So the map key is the text after `adls.sas-token.`, and the value is
the raw property value. Nothing is trimmed, and an empty value stays in the map.

Consequences for keys that look like a per-host SAS key:

- `adls.sas-token-expires-at-ms.<host>` does not start with `adls.sas-token.` (the next character is
  `-`), so it never enters the SAS map.
- `ADLS.SAS-TOKEN.<host>` does not enter it either: `startsWith` is case-sensitive.
- `adls.sas-token` (the bare key) does not enter it.

### 2.3 `AzureProperties.applyClientConfiguration(String host, DataLakeFileSystemClientBuilder)`

1.10.0:

```
  0-14: if refreshEnabled && !isNullOrEmpty(refreshEndpoint) -> goto 149 (skip the credential chain)
 17-30: sas = adlsSasTokens.get(host)
 31-48: sas != null && !sas.isEmpty() -> builder.sasToken(sas) ; goto 149
 51-94: else namedKeyCreds != null -> builder.credential(StorageSharedKeyCredential(name, key))
 97-131: else token != null && !token.isEmpty() -> builder.credential(AzureProperties$1)
134-148: else builder.credential(DefaultAzureCredentialBuilder().build())
149-180: cs = adlsConnectionStrings.get(host) ; non-null and non-empty -> builder.endpoint(cs)
183-193: else builder.endpoint("https://" + host)       // recipe "https://\u0001"
```

1.11.0 and 1.12.0 are the same, except offsets 134-154: the default credential is
`AdlsTokenCredentialProviders.from(allProperties).credential()`. The connection-string step moves to
155-200.

So the precedence is: per-host SAS, then shared key, then `adls.token`, then the default credential.
An empty per-host value counts as absent (offsets 35-39), and so does an empty connection string
(offsets 167-171).

### 2.4 `ADLSFileIO`: the lookup key is `location.host()`

1.10.0 `client(ADLSLocation)`, offsets 62-71: `azureProperties.applyClientConfiguration(location.host(),
builder)`. The vended policy (offsets 32-59, `lambda$client$0` offsets 0-9) is
`new VendedAzureSasCredentialPolicy(location.host(), provider)`. 1.11.0 and 1.12.0 `buildClient`
offsets 83-92 and `lambda$buildClient$1` do the same.

### 2.5 `ADLSLocation.host()`

Identical bytecode in all three versions. The pattern is `^(abfss?|wasbs?)://([^/?#]+)(.*)?$`.

```
43-48: authority = group(2)
49-56: parts = authority.split("@", -1)
58-78: parts.length > 1 -> container = parts[0] ; host = parts[1]
81-94: storageAccount = host.split("\\.")[0]
100-107: else container = null ; host = authority
```

- **Port.** Group 2 stops only at `/`, `?` or `#`, so `host` keeps `:port`.
- **Case.** `host` is the raw text. Java's `HashMap` lookup is case-sensitive.
- **`wasb[s]`.** `host` keeps `.blob.`. Nothing rewrites it to `.dfs.`. A `wasbs` location looks up
  `adls.sas-token.<account>.blob.<suffix>`.
- **Several `@`.** `host` is the text between the first and the second `@`.

### 2.6 Vended credentials and version differences

`VendedAdlsCredentialProvider` reads keys built from the host the policy holds (bootstrap recipes
`adls.sas-token.\u0001` and `adls.sas-token-expires-at-ms.\u0001`, all three versions):

- 1.10.0 `sasTokenForAccount(host)` (offsets 0-194) fetches the catalog credentials. It keeps the
  credentials whose prefix contains the host, requires exactly one, and reads both keys from it. The
  expiry is `Long.parseLong` epoch milliseconds.
- 1.11.0 and 1.12.0 first call `sasTokenFromProperties(host)` (offsets 0-89). It reads both keys from
  the FileIO properties. If either is null or empty, or the expiry is less than 5 minutes away, it
  fetches instead. The two versions differ only in `javap` column alignment.

So `adls.sas-token-expires-at-ms.<host>` is an expiry, never a token. REST catalogs vend
`adls.sas-token.<host>` keyed by the same host string.

Other differences: 1.11.0 adds `adls.token-credential-provider`, `adls.token-credential-provider.`,
`azure.keyvault.url` and `azure.keyvault.key-wrap-algorithm`, and the client cache. `AzureProperties`
and `ADLSFileIO` are identical in 1.11.0 and 1.12.0 after constant-pool indexes are removed.
`VendedAzureSasCredentialPolicy` and `ADLSLocation` are identical in all three.

### 2.7 What the fork must do

- A SAS token reaches a client only through the map entry for that location's own host. With no
  per-host connection string, the endpoint is `https://<host>`. So Java sends the token for host H only
  to H.
- The key semantics are exact: the prefix `adls.sas-token.`, then the raw host.
- An empty value counts as absent.
- Java has no global SAS key.
- Java sends the shared key, `adls.token` and the default or provider credential to any host a
  location names. Those are not per host (§8).

## 3. Design

All new production code is in `azdls/properties.rs`, a child module of `azdls`. A child module can read
the private fields of `AzureStoragePath`.

1. **`AzureSasTokens`**, a `BTreeMap<String, String>` from host to token.
   - `from_props` keeps each property whose key starts with `adls.sas-token.` and stores the key with
     that prefix removed. This is `startsWith` plus prefix removal, as in §2.2.
   - `token_for(host)` returns the value only when it is not empty (§2.3, offsets 35-39).
   - `Debug` prints each host with `***`. `Serialize` and `Deserialize` are `transparent` over the map.
2. **`AzureStoragePath::host()`** gives `<account>.<dfs|blob>.<suffix>`: `dfs` for `abfs[s]`, `blob` for
   `wasb[s]`.
3. **`config_for_location(config, sas_tokens_by_host, path)`** returns a copy of the config with
   `sas_token` set to the one token this location may receive:
   1. the per-host token for `path.host()`, when the config has no endpoint;
   2. else the global token, when pinned: `adls.account-name` equals the location's account, and the
      suffix is `core.windows.net` or the config has an endpoint;
   3. else no SAS, when there is no global token or it is empty;
   4. else `DataInvalid`. The message starts `adls.sas-token is not used for <host>.` and never
      contains the token. Its advice depends on the case (round 2, §9.1):
      - a configured endpoint: the global token needs `adls.account-name`, and per-host keys do not
        apply;
      - an endpoint suffix other than `core.windows.net`: set `adls.sas-token.<host>`;
      - a `core.windows.net` host and no account: set `adls.sas-token.<host>`, or set
        `adls.account-name` to the location's account. The message also says that
        `adls.account-name` limits the storage to that one account.
4. **`azdls_config_build`** now takes the map and starts from `config_for_location(...)` in place of
   `config.clone()`. It is the only operator build, and every caller goes through it.
5. **`azdls_storage(configured_scheme, storage_config)`** builds the `OpenDalStorage::Azdls` value from
   FileIO properties. The factory arm calls it. The tests build their storage with it.

### 3.1 Why the host is Java's host

`AzureStoragePath::from_str` splits `url.host_str()` on the first two dots into account, service and
suffix (`parse_azure_storage_endpoint`). It accepts the location only when the service is `dfs` for
`abfs[s]` and `blob` for `wasb[s]` (`validate_storage_and_scheme`). So `host()` rebuilds `host_str()`
exactly. For `abfs[s]` and `wasb[s]` the `url` crate treats the host as opaque and keeps its case.
`test_location_host_is_the_raw_authority_host_for_every_scheme` pins `host()`, `host_str()` and
the literal Java host for all four schemes with a mixed-case account.

Java's host also keeps a port, and the fork's does not. That is residue (e), still owed (§8).

### 3.2 Why the cache stays sound

`AzdlsResolved::cached_operator` still passes one `AzureStoragePath` value as both the cache key and
the build input. The build now reads three things:

- `config` and `sas_tokens_by_host`, which are fixed for one `OpenDalStorage`;
- `path`, which is the key.

`config_for_location` reads `path.account_name`, `path.endpoint_suffix` and `path.host()`. `host()` is
a function of `scheme`, `account_name` and `endpoint_suffix`, which are all key fields. So the key
determines the SAS, and the key does not need to grow.

An error from `config_for_location` returns from `get_or_insert_with` before the insert, so nothing is
cached. Every later request for that location fails the same way.

### 3.3 Points where the design goes past the ruling

- **A configured endpoint disables per-host tokens.** `AzdlsConfig.endpoint` cannot come from
  properties. It is set only when code builds the variant directly or deserializes one. Such an
  endpoint is global, but a per-host token is keyed by the location's host. If the fork paired them,
  host B's token would go to configured endpoint A. Java pairs a host's token only with that host's own
  endpoint (`adls.connection-string.<host>`, same key). So with a configured endpoint the fork skips
  the per-host map, and only the pinned global token applies. Pinned by
  `test_per_host_sas_token_is_not_sent_to_a_configured_endpoint`.
- **The suffix pin with a configured endpoint is the existing guard.** The ruling says the suffix must
  equal the configured endpoint's. `match_path_with_config` checks that the endpoint *ends with* the
  location suffix, not that they are equal. I kept the guard unchanged, because every request then goes
  to the configured endpoint. The token cannot reach a host that the location names. Strict equality
  would only add a new rejection, with no change in where a token goes. The Critic may want this
  tightened.
- **An empty global token counts as absent.** Before, `adls.sas-token=""` became an OpenDAL SAS
  credential with an empty value. reqsign then sent requests with no credential, and the shared key
  was never tried (§5.2 shows `?action=getStatus&` with no `authorization`). Java treats an empty
  per-host value as absent, so the fork now treats an empty global value the same way. Without this, an
  empty global token on an unpinned location would fail closed for a token that holds no secret.

### 3.4 What did not change

- With no global token and no per-host keys, the operator config is the same as before
  (`sas_token: None`).
- `adls.connection-string` is still `FeatureUnsupported`. `adls.connection-string.<host>` keys are still
  ignored.
- Account, scheme and endpoint checks in `match_path_with_config` are unchanged.

## 4. Public surface and behaviour changes

### 4.1 Public API

- **`OpenDalStorage::Azdls` gains `sas_tokens_by_host: AzureSasTokens`**, with `#[serde(default)]`.
  This is **breaking** for code that builds the variant with a struct literal or matches it without
  `..`.
  - `AzureSasTokens` is `pub(crate)`. The variant already carries `#[allow(private_interfaces)]` for
    `OperatorCache<AzureStoragePath>`. Outside code can fill the field only with `Default::default()`,
    which means "no per-host tokens". Use `OpenDalStorageFactory` to get per-host tokens.
- `OpenDalStorageFactory` is unchanged.
- **Serialized form.** The variant gains the key `sas_tokens_by_host`, a map from host to token in
  plain text. `config.sas_token` and `config.account_key` are already serialized in plain text, so this
  adds no new class of exposure.
  - A blob without the key deserializes with an empty map.
  - Probe evidence is in §5.4.
- **`Debug`.** `OpenDalStorage` now prints `sas_tokens_by_host: {"<host>": "***"}`. `AzdlsConfig`'s
  OpenDAL `Debug` already omits `sas_token` and `account_key`.
- **Raw-props view.** `StorageConfig`'s `Debug` redacts every key that contains `token`
  (`is_secret_prop_key`), so `adls.sas-token.<host>` is redacted. One row in
  `test_secret_prop_key_is_superset_of_typed_config_secrets` now pins that.

### 4.2 Behaviour changes

1. The global `adls.sas-token` now needs `adls.account-name`. It works only for that account on
   `core.windows.net`. Any other location fails `DataInvalid` when its operator is built: the first
   I/O call on that location fails. Sovereign clouds (`core.chinacloudapi.cn`,
   `core.usgovcloudapi.net`, …) need `adls.sas-token.<host>`.
2. `adls.sas-token.<host>` keys now take effect, including keys a REST catalog vends (row R160 overlays
   them onto the FileIO properties). A per-host token wins over the global token.
3. An empty `adls.sas-token` counts as absent (§3.3).
4. **Migration trap.** `adls.account-name` limits the storage to that one account:
   `match_path_with_config` rejects every location for another account (`Account name mismatch`),
   before any SAS choice. So a user who sets `adls.account-name` to pin the global token also loses
   every other account, including accounts with their own `adls.sas-token.<host>`. A storage that
   reads several accounts must use per-host tokens and leave `adls.account-name` unset. The error
   message says this when it offers `adls.account-name` (round 2, §9.1).

## 5. Evidence

### 5.1 The observable: the request on the wire

OpenDAL 0.55 `AzdlsCore`'s `Debug` prints only filesystem, root and endpoint, and `AzdlsConfig`'s
`Debug` omits `sas_token`. So the operator's `Debug` cannot show the SAS. The tests therefore watch the
request itself:

1. The storage resolves the location through `OpenDalStorage::create_operator`, the production entry.
2. The test layers `opendal::layers::HttpClientLayer` over the returned operator, with a
   `reqwest::Client` whose only proxy is a local `TcpListener`. The layer replaces the HTTP client in
   the shared `AccessorInfo`, which `AzdlsCore` uses to send.
3. The test calls `stat`. For an `http` endpoint the proxy receives the absolute request line, for
   example
   `HEAD http://myaccount.dfs.core.windows.net/myfs/a.parquet?action=getStatus&sv=2024-01-01&sig=public-token HTTP/1.1`,
   and answers `404`.
4. The test asserts the destination host, and the presence or absence of each token marker. With no
   SAS it asserts an `authorization: SharedKey` header. Every such test sets `adls.account-key`, so the
   credential chain never reaches IMDS.

The proxy thread accepts with a 20-second deadline, so a missing request fails the test and does not
hang it. Tests use `abfs` and `wasb` locations, whose endpoints are `http`, so the query is visible.
The SAS choice does not depend on the scheme, except `dfs` versus `blob` in the host, which
`test_per_host_sas_token_for_wasb_uses_the_blob_host_key` covers. Since round 2 that test also asserts
the request goes to `myaccount.dfs.core.windows.net`, which is parity (§8). Only the fail-closed tests use
`abfss`; they assert the error from `create_operator`, before any request.

A one-off probe printed the recorded heads and was then removed (§5.3).

### 5.2 Tests and red on old

The new tests are in `azdls/properties.rs` `mod tests`.

| Test | Risk pinned | On `b2c8a8155` |
|---|---|---|
| `test_global_sas_token_without_account_name_fails_closed_for_any_host` | no account: `victim.dfs.attacker.invalid` and `otheraccount.dfs.core.windows.net` must fail closed; since round 2 also the advice for each case | **red**: `create_operator` returned an operator, endpoint `https://victim.dfs.attacker.invalid` |
| `test_global_sas_token_with_account_name_fails_closed_off_the_public_cloud` | account set: `core.chinacloudapi.cn`, `attacker.invalid`, `notcore.windows.net` must fail closed, with per-host advice only (round 2) | **red**: operator with endpoint `https://myaccount.dfs.core.chinacloudapi.cn` |
| `test_global_sas_token_reaches_the_pinned_public_cloud_account` | the pinned global token still works | green by design (unchanged behaviour) |
| `test_per_host_sas_token_is_sent_to_its_host` | `adls.sas-token.<host>` goes to its own host, public and sovereign | **red**: request had no `sig=` (shared key) |
| `test_per_host_sas_token_for_wasb_uses_the_blob_host_key` | `wasb` looks up the `.blob.` host, not `.dfs.`; since round 2 also that the request goes to the `.dfs.` host | **red**: request had no `sig=` |
| `test_per_host_sas_token_value_is_sent_unchanged` (round 2) | the per-host value reaches the wire byte for byte (`%3A`, `%2B`, `+`, `/`, `%3D`) | **red** (§9.2) |
| `test_per_host_sas_token_is_not_sent_to_another_host` | keys for another host, the account only, the host without its service, or another case never match | green by design (old code read no per-host key) |
| `test_per_host_sas_token_takes_precedence_over_the_global_token` | per-host wins over a pinned global token | **red**: `…&sig=global-token` |
| `test_per_host_sas_token_is_used_where_the_global_token_is_not_pinned` | per-host is chosen before the pin check | **red**: `HEAD http://otheraccount.dfs.core.windows.net/…&sig=global-token` |
| `test_empty_per_host_sas_token_falls_through_as_in_java` | an empty per-host value falls through to the global token, or to the shared key | green by design (old code read no per-host key) |
| `test_sas_token_look_alike_properties_are_never_sent_as_a_token` | `adls.sas-token-expires-at-ms.<host>`, `ADLS.SAS-TOKEN.<host>`, `adls.sas-token<host>` are never tokens | green by design (old code read none of them) |
| `test_empty_global_sas_token_counts_as_absent` | an empty global token is no token | **red**: `expected the shared key credential: HEAD http://otheraccount…?action=getStatus& HTTP/1.1` |
| `test_factory_storage_debug_names_sas_token_hosts_and_redacts_the_tokens` | the real factory wires the per-host map; `Debug` shows the host, never a token | **red** on the host assertion; the two no-secret assertions passed on old code too |
| `test_per_host_sas_token_is_not_sent_to_a_configured_endpoint` | host B's token never goes to configured endpoint A | not runnable on old code (needs the new field) |
| `test_global_sas_token_with_configured_endpoint_needs_only_the_account_pin` | with a configured endpoint the global token needs the account pin, not the suffix; since round 2 also the configured-endpoint advice | not runnable on old code (needs the new field) |
| `test_per_host_sas_token_value_reaches_the_operator_config_unchanged` (round 2) | a value with surrounding spaces and tabs reaches the operator config untrimmed | not runnable on old code (`config_for_location` is new) |
| `test_location_host_is_the_raw_authority_host_for_every_scheme` | `host()` equals the url host and Java's host, case kept, all four schemes | not runnable on old code (`host()` is new) |

`test_azdls_config_parse` moved from `azdls.rs` unchanged. A byte comparison against the block cut from
`azdls.rs` found it exactly once in `properties.rs`, and the same holds for `azdls_config_parse`.

**How red on old was run.** `b2c8a8155` has no `azdls_storage`. So the run used an export of
`b2c8a8155` (`git archive`) in scratch. It appended the twelve tests that use only old APIs to
`azdls.rs` as `mod sas_scope_tests`, plus a test-only `azdls_storage` whose body is the old factory arm:

```rust
Ok(OpenDalStorage::Azdls {
    configured_scheme: configured_scheme.clone(),
    config: azdls_config_parse(storage_config.props().clone())?.into(),
    operator_cache: crate::operator_cache_from_config(storage_config),
})
```

A script checked that each appended item is a verbatim substring of `properties.rs`. The run printed
`Compiling iceberg-storage-opendal v0.9.1 (…/oldtree/crates/storage/opendal)`.

Population: the old crate's full `--all-features --lib` suite plus the twelve tests, **90**. Result:
**8 red out of 90**. They are the eight tests marked red above. The 78 old tests passed.

### 5.3 Green on the fix

- `cargo test -p iceberg-storage-opendal --all-features --lib`: **93 passed**. That is the 78 old tests
  (one of them moved) plus 15 new.
- `--no-default-features --features opendal-azdls`: see §7.

**Build-cache trap, found and fixed during this unit.** The red-on-old export was built with
`CARGO_TARGET_DIR` set to this worktree's `target/`. Cargo hashes workspace members by their
workspace-relative path. So the export and the worktree wrote the same artifact
(`iceberg_storage_opendal-8233de4ab5fe3bf9`), and the next worktree runs reused the export's binary
without compiling: the first mutant run and its restore run both printed `82 passed; 8 failed` and no
`Compiling` line. The harness caught this through its restore check and stopped. The fix was to
`touch` every `.rs` file in `crates/storage/opendal/src`, `crates/iceberg/src` and
`crates/test_utils/src`. The next run printed `Compiling iceberg …`, `Compiling iceberg_test_utils …`
and `Compiling iceberg-storage-opendal …` with the worktree paths, and gave 93 passed. `strings` on the
linked binary found `is not sent to` (2 hits), a string that exists only in the new code. From then on
the harness counts a run as compiled only when its `Compiling` line names the worktree path. The serde
probe (§5.4) shares the same `target/`, and it ran before the `touch`.

### 5.4 Serde round trip (scratch probe, not committed)

The crate has no serde format in its dev-dependencies, and this unit may not change `Cargo.toml`. So
the probe ran in a scratch copy of the changed tree, with `serde_json = { workspace = true }` added
there as a dev-dependency. It used one extra test. Result: 1 passed.

- `serde_json::to_string(&storage)` gives
  `{"Azdls":{"configured_scheme":"Abfs","config":{…,"sas_token":null,…},"sas_tokens_by_host":{"myaccount.dfs.core.windows.net":"sv=2024-01-01&sig=public-token"}}}`.
- The deserialized storage sent `…?action=getStatus&sv=2024-01-01&sig=public-token` through the
  recording proxy.
- `Box<dyn Storage>` through typetag (`{"type":"OpenDalStorage","Azdls":{…}}`) round-trips. Its
  `Debug` is `sas_tokens_by_host: {"myaccount.dfs.core.windows.net": "***"}`.
- The same JSON with `sas_tokens_by_host` removed, which is the shape `b2c8a8155` writes,
  deserializes with an empty map.

## 6. Mutants

Applied one at a time by a scratch harness (`mutate.py`):

- Each mutant is an exact text anchor. The harness hard-fails when an anchor does not match exactly
  once.
- Before each mutant it takes a plain `cp` backup. After the run it restores the file with a plain copy
  and a fresh mtime, and checks the restore with a byte compare.
- It then re-runs the suite. The restore run must print a `Compiling iceberg-storage-opendal` line with
  the worktree path, and give 93 passed, before the next mutant starts (§5.3 has why).

Population: the full `cargo test -p iceberg-storage-opendal --all-features --lib` suite, **93**. Every
restore run rebuilt and gave 93 passed. Short test names drop the `azdls::properties::tests::` prefix.

| Mutant | Result | Red tests |
|---|---|---|
| M1 global token sent unconditionally (`if true`), the old behaviour | 3 red out of 93 | `…without_account_name_fails_closed_for_any_host`, `…with_account_name_fails_closed_off_the_public_cloud`, `…with_configured_endpoint_needs_only_the_account_pin` |
| M2 account pin dropped (`is_account_pinned = true`) | 2 red out of 93 | `…without_account_name_fails_closed_for_any_host`, `…with_configured_endpoint_needs_only_the_account_pin` |
| M2b account pin weakened to "an account is configured" (`config.account_name.is_some()`) | **0 red out of 93 (survived)** | equivalent; see below |
| M3 suffix pin dropped (`is_endpoint_pinned = true`) | 1 red out of 93 | `…with_account_name_fails_closed_off_the_public_cloud` |
| M3b suffix pin by `ends_with("core.windows.net")` | 1 red out of 93 | `…with_account_name_fails_closed_off_the_public_cloud` (the `notcore.windows.net` row) |
| M4a per-host lookup by the account only | 5 red out of 93 | `…is_sent_to_its_host`, `…for_wasb_uses_the_blob_host_key`, `…is_not_sent_to_another_host`, `…takes_precedence_over_the_global_token`, `…is_used_where_the_global_token_is_not_pinned` |
| M4b per-host lookup by the host without its service (`<account>.<suffix>`) | 9 red out of 93 | the five per-host tests above, `…raw_authority_host_for_every_scheme`, and the three fail-closed tests (their message names the host) |
| M4c `wasb[s]` looked up by the `dfs` host | 2 red out of 93 | `…for_wasb_uses_the_blob_host_key`, `…raw_authority_host_for_every_scheme` |
| M4d per-host keys case-folded | 1 red out of 93 | `…is_not_sent_to_another_host` (the `MYACCOUNT` key) |
| M5 precedence inverted (pinned global before per-host) | 1 red out of 93 | `…takes_precedence_over_the_global_token` |
| M5b global pin checked before the per-host lookup | 1 red out of 93 | `…is_used_where_the_global_token_is_not_pinned` |
| M6 expires-at look-alike read as a token (`strip_prefix("adls.sas-token")?.split_once('.')?.1`) | 1 red out of 93 | `…look_alike_properties_are_never_sent_as_a_token` |
| M7a empty per-host value used as a token (no empty filter) | 1 red out of 93 | `…empty_per_host_sas_token_falls_through_as_in_java` |
| M7b empty per-host value blocks the fall-through (`None` when the host key exists) | 1 red out of 93 | `…empty_per_host_sas_token_falls_through_as_in_java` |
| M8 per-host token sent to a configured endpoint (guard removed) | 1 red out of 93 | `…is_not_sent_to_a_configured_endpoint` |
| M9 a configured endpoint does not satisfy the suffix pin | 1 red out of 93 | `…with_configured_endpoint_needs_only_the_account_pin` |
| M10 storage constructor drops the per-host map (`AzureSasTokens::default()`) | 5 red out of 93 | the four per-host positive tests, and `test_factory_storage_debug_names_sas_token_hosts_and_redacts_the_tokens` |
| M11 operator build bypasses the SAS choice (`config.clone()`, in `azdls.rs`) | 8 red out of 93 | the three fail-closed tests, four per-host positive tests, `…empty_global_sas_token_counts_as_absent` |
| M12 `Debug` prints the tokens (`.entries(self.0.iter())`) | 1 red out of 93 | `test_factory_storage_debug_names_sas_token_hosts_and_redacts_the_tokens` |
| M13 empty global token treated as a token (no empty filter) | 1 red out of 93 | `…empty_global_sas_token_counts_as_absent` |
| M14 factory arm swaps in an empty per-host map (in `lib.rs`) | 1 red out of 93 | `test_factory_storage_debug_names_sas_token_hosts_and_redacts_the_tokens` |

The ruling's named mutants map as follows:

- global token unconditional: M1;
- account pin dropped: M2;
- suffix pin dropped: M3;
- lookup by the wrong key: M4a, M4b, M4c, M4d;
- precedence inverted: M5, M5b;
- the expires-at look-alike read as a token: M6;
- empty per-host value handled unlike Java: M7a, M7b.

**M2b is equivalent.** `azdls_resolve` runs `match_path_with_config` before the build. When
`adls.account-name` is set, that guard rejects any location whose account differs
(`Account name mismatch`). So whenever the build runs with an account configured, the location's
account equals it, and `is_some()` and `== Some(path.account_name)` give the same answer. No input that
reaches `config_for_location` through `create_operator` can tell them apart. The equality stays because
`config_for_location` must not depend on a check in another function. It costs nothing, and this
record says why it looks redundant.

**The superset-pin row** in `crates/iceberg/src/io/storage/config/mod.rs` was not mutated on its own.
It is green on old code by design: `is_secret_prop_key` already matched the key through the `token`
needle. It pins the raw-props redaction of the new key family against a future narrowing of the needle
match.

## 7. Gates

| Gate | Exit |
|---|---|
| `cargo test -p iceberg-storage-opendal --all-features --lib` | 0 (93 passed) |
| `cargo test -p iceberg-storage-opendal --no-default-features --features opendal-azdls --lib` | 0 (50 passed; 2 warnings, both in untouched files: `storage_impl.rs` unused `use super::*`, `utils.rs` unused `is_truthy`) |
| `cargo test -p iceberg --lib io::storage::config` | 0 (36 passed) |
| `make check` (fmt, clippy `--all-targets --all-features --workspace -D warnings`, taplo, machete, agent-artifact, matrix-anchor, comment-block, file-size, lock-align script tests) | 0 |
| `make check-matrix-anchors` | 0 |
| `typos` | 0 |
| `cargo check --workspace --no-default-features` | 0 |
| `git diff --check` (new files added with `git add -N`) | 0 |

Every cargo command ran under `taskset -c 16-31` with `-j8` (or `CARGO_BUILD_JOBS=8` for `make`) and
`CARGO_CACHE_AUTO_CLEAN_FREQUENCY=never`, in this worktree's `target/`.

Extra check, not a gate: `cargo clippy -p iceberg-storage-opendal --no-default-features --features
opendal-azdls --all-targets -- -D warnings` exits 101. It reports the three findings that
AZDLS-OPERATOR-CACHE-KEY-1 §7 recorded, all in untouched files: `storage_impl.rs:206`, and
`utils.rs:18` and `utils.rs:31`. None is in a changed file.

The crate's integration targets need Docker and do not touch Azure. They were not run.

Not verified: any live Azure account, and what a real Azure endpoint does with the request. The tests
stop at a local proxy that records the request and answers `404`.

## 8. Found, not fixed

Items marked **(R131)** are named in row R131. The others are recorded here only.

- **(R131) (d) per-host connection strings.** Java reads `adls.connection-string.<host>` and uses it as
  that host's endpoint (§2.3, offsets 149-180). The fork still rejects the global
  `adls.connection-string` with `FeatureUnsupported`, and ignores the per-host keys.
- **(R131) Parity-shared exposure.** Java sends the shared key (`adls.auth.shared-key.account.*`),
  `adls.token`, and the default or provider bearer credential to any host a location names (§2.3,
  offsets 51-154). The fork does the same with `adls.account-key` and with the reqsign client-secret,
  workload-identity and IMDS bearer tokens. This unit scopes only SAS tokens.
- **(R131) SAS tokens in error text (Critic S3-1, round 2).** When a request fails to send (a transport
  error), the fork's error text holds the full request URL, with the SAS `sig`. Two places put it there:
  - OpenDAL 0.55 `raw/http_util/client.rs:194` adds the context `url = <full URI>` on a send failure;
  - the wrapped reqwest error prints `error sending request for url (<full URI>)`.

  `from_opendal_error` keeps both. OpenDAL removes `sig` only on the Azure error-response path
  (`raw/azure.rs:289`, `censor_sas_uri`). The Critic's probe (`unit9-critic/probe-error-leak.log`)
  printed `context: { url: http://myaccount.dfs.core.windows.net/myfs/a.parquet?action=getStatus&sv=2024-01-01&sig=…`
  and `error sending request for url (…&sig=…)` from a per-host token. In round 2 the Critic confirmed
  that the Java SDK's HTTP logging redacts `sig`: azure-core 1.55.5 `HttpLoggingPolicy` runs URLs
  through `UrlSanitizer`, and `sig` is not on the 12.24.1 `DataLakeHeadersAndQueryParameters`
  allowlist. What Java puts in the exception text when a send fails is not decoded, so whether this
  leak is shared with Java is open. The leak predates this unit and applies to
  the global token too, but this unit makes per-host and vended tokens live. Not fixed here: it needs
  an OpenDAL change or an error rewrite in the fork.
- **(R131) (e) the port, for the SAS key too.** Java's lookup host keeps `:port` (§2.5). The fork's host
  and endpoint drop it. So:
  - a key `adls.sas-token.<host>:<port>` never matches in the fork (no SAS; fail-safe);
  - a portless key matches a location with a port, where Java would not.

  The token still goes only to the host its key names, because the fork's endpoint drops the port too.
- **(R131) Several `@` in the authority (same family as residue (b)).** For `abfss://a@b@host/x` Java's
  host is `b` (`split("@", -1)`, then `parts[1]`, §2.5), and the fork's is `host` (`url` takes the last
  `@`). The fork's token for `host` still goes only to `host`, but the key differs from Java's. Not
  tested.
- **(R131, through row R160) Vended refresh.** Java skips the static credential chain when
  `adls.refresh-credentials-enabled` (default true) and `adls.refresh-credentials-endpoint` are set. It
  then fetches the SAS per host, and 1.11.0+ uses the static `adls.sas-token.<host>` until 5 minutes
  before `adls.sas-token-expires-at-ms.<host>`. The fork reads neither refresh key. A static per-host
  token never refreshes, and the fork ignores the expiry. Row R160 owns this residue.
- **`#[serde(default)]` on `sas_tokens_by_host` is unpinned (Critic S4(a)).** A committed test needs a
  serde format, which needs a `serde_json` dev-dependency, which is a `Cargo.toml` change and
  owner-gated. The scratch probe (§5.4) shows the default works today. The Critic's mutant X3, which
  removes the attribute, survives 0 red out of 93.
- **Exact suffix match.** `core.windows.net` must match exactly, case included. An uppercase suffix or
  a trailing dot fails closed, which is the safe direction.
- **Not examined.** Non-ASCII hosts: `url` may percent-encode an opaque host where Java keeps the raw
  text, so such a key may not match (fail-safe).
- **Shared `target/` with a scratch export (lesson candidate, not filed).** See §5.3.

**Corrected in round 2: `wasb[s]` is parity, not a gap.** Round 1 listed the `wasb[s]` endpoint
(`<account>.dfs.<suffix>`) under "not examined", because the `.blob.` key's token goes to the `.dfs.`
endpoint. The Critic decoded `azure-storage-file-datalake` 12.24.1
(`unit9-critic/sdk-DLFSCB.txt`). `DataLakeFileSystemClientBuilder.endpoint(String)` calls
`DataLakeImplUtils.endpointToDesiredEndpoint(endpoint, "dfs", "blob")` (offsets 0-8), which turns a
`.blob.` endpoint into `.dfs.`. So Java also sends the `.blob.`-keyed token to the `.dfs.` host. The
fork matches. `test_per_host_sas_token_for_wasb_uses_the_blob_host_key` now asserts the `.dfs.`
destination.

**Corrected by AZDLS-LOCATION-PORT-1 (2026-11-30).** The note above is incomplete. Java also sends the
`.blob.`-keyed token to the `.dfs.` host, but the same `endpoint(String)` call also hands the builder's
blob client an endpoint rewritten from `.dfs.` to `.blob.` (offsets 9-24), and Java's stat
(`getProperties`) goes through that client. So Java sends a stat to the `.blob.` host, whichever host
keyed the token, and the fork sends every request to `.dfs.`. The account, port and token are the same
either way, so nothing leaks. Evidence: the AZDLS-LOCATION-PORT-1 Critic's offline Java run
(`HEAD https://myaccount.blob.core.windows.net/myfs/a.parquet` for an `abfss` `.dfs.` location), and
[the AZDLS-LOCATION-PORT-1 ledger](azdls-location-port-1-ledger.md) §2.6.

## 9. Round 2: Critic follow-ups

The independent Critic converged on `b6f08b92c` with no S1 or S2, and accepted departures A, B and C
(§3.3). Round 2 is a new commit. It applies the Critic's S3 and S4 items.

### 9.1 Changes

| Item | Change |
|---|---|
| S3-1 | Recorded only: SAS `sig` in transport-error text (§8, row R131). |
| S3-2 | The several-`@` divergence is now in the R131 sentence (§8). |
| S3-3, S4(d) | The fail-closed message is now accurate for each case where it can fire (§3, design list item 3, its step 4). The migration trap is in §4.2 and in R131. |
| S4(b) | Two tests pin that a per-host value is never rewritten (§9.2). |
| S4(c) | `wasb[s]` corrected to parity, with the Critic's SDK evidence (§8). The `wasb` test now asserts the `.dfs.` destination. |
| S4(e), S4(f) | R131 names departures A and B in one sentence. The earlier (d) clause is marked "SAS part fixed 2026-11-30". |
| S4(g) | `PartialEq` and `Eq` removed from `AzureSasTokens`; nothing used them. `host()` stays where it is. |
| S4(a) | `#[serde(default)]` stays unpinned and owner-gated (§8). No dependency change. |

**The message cases.** The message starts `Storage::Azdls: adls.sas-token is not used for <host>.` It can
fire in three cases. The guard in `match_path_with_config` makes a fourth case impossible: an account
is set, the suffix is public, and the account differs.

| Case | Advice | Pinned by |
|---|---|---|
| endpoint set in `AzdlsConfig`, no account | `With a configured endpoint it needs adls.account-name, and adls.sas-token.<host> keys do not apply.` No `Set adls.sas-token.`, no `core.windows.net`. | `test_global_sas_token_with_configured_endpoint_needs_only_the_account_pin` |
| no endpoint, suffix not `core.windows.net` (account set or not) | `It goes only to the adls.account-name account on core.windows.net. If this token is for <host>, set adls.sas-token.<host> instead.` No account advice. | `…with_account_name_fails_closed_off_the_public_cloud` (3 hosts), the `attacker.invalid` row of `…without_account_name_fails_closed_for_any_host` |
| no endpoint, `core.windows.net`, no account | `… If this token is for <host>, set adls.sas-token.<host> instead, or set adls.account-name to <account>. adls.account-name limits this storage to that one account.` | the `otheraccount.dfs.core.windows.net` row of `…without_account_name_fails_closed_for_any_host` |

### 9.2 New tests

| Test | Risk pinned | On `b2c8a8155` |
|---|---|---|
| `test_per_host_sas_token_value_is_sent_unchanged` | the value `sv=2024-01-01&se=2026-12-01T00%3A00%3A00Z&sp=rl&sig=a%2Bb+c/d%3D` reaches the wire byte for byte, right after `?action=getStatus&` | **red**: `HEAD http://myaccount.dfs.core.windows.net/myfs/a.parquet?action=getStatus HTTP/1.1` (no SAS) |
| `test_per_host_sas_token_value_reaches_the_operator_config_unchanged` | a value with leading and trailing spaces and tabs reaches `config_for_location`'s output untrimmed | not runnable on old code (`config_for_location` is new) |

**Why two tests.** A space or a tab cannot reach the wire: it is not legal in a URI. So the trim
mutant cannot be observed in a request, and the seam test catches it at the config the operator is
built from. The wire test covers every rewrite that a legal URI can show. The value has no leading
`?`, because the Java SDK may strip one; that was not decoded here.

**Red on old, round 2.** The same method as §5.2, regenerated from the current test text. This time
it used a separate target directory (`tgt-old-r2` in scratch), so the worktree's artifacts were not
touched. The run printed `Compiling iceberg-storage-opendal … oldtree/…`. 13 new tests run on old
code. Four need new APIs: the two configured-endpoint tests, the `host()` test and the seam test.

- Population: 78 + 13 = **91**. Result: **9 red out of 91**.
- The red set is the 8 red tests of §5.2, plus `test_per_host_sas_token_value_is_sent_unchanged`.
- The `wasb` test fails on its `sig=blob-token` assertion. Its new destination assertion holds on old
  code too, because the old `wasb` endpoint was also `.dfs.`.

**Green on the fix:** 95 passed (93 + 2).

### 9.3 Mutants, round 2

The same harness as §6 (`mutate_r2.py`). Population **95**. Every restore run printed `Compiling
iceberg-storage-opendal` with the worktree path and gave 95 passed. After the run the three source
files matched their pre-run md5.

| Mutant | Result | Red tests |
|---|---|---|
| X2 (Critic) per-host value trimmed in `from_props` | 1 red out of 95 (survived round 1, 0 of 93) | `…value_reaches_the_operator_config_unchanged` |
| M1 global token sent unconditionally (spot check) | 3 red out of 95 | the three fail-closed tests |
| M11 operator build bypasses the SAS choice (spot check) | 9 red out of 95 | the round-1 eight, plus `…value_is_sent_unchanged` |
| M15 configured-endpoint advice dropped | 1 red out of 95 | `…with_configured_endpoint_needs_only_the_account_pin` |
| M16 account advice offered off the public cloud | 2 red out of 95 | `…with_account_name_fails_closed_off_the_public_cloud`, `…without_account_name_fails_closed_for_any_host` |
| M17 account advice never offered | 1 red out of 95 | `…without_account_name_fails_closed_for_any_host` |
| M18 the error message carries the token | 3 red out of 95 | the three fail-closed tests |

The Critic's X3 (`#[serde(default)]` removed) still survives; §8 records why.

### 9.4 Gates, round 2

| Gate | Exit |
|---|---|
| `cargo test -p iceberg-storage-opendal --all-features --lib` | 0 (95 passed) |
| `cargo test -p iceberg-storage-opendal --no-default-features --features opendal-azdls --lib` | 0 (52 passed; the same 2 warnings in untouched files as §7) |
| `cargo test -p iceberg --lib io::storage::config` | 0 (36 passed) |
| `make check` | 0 |
| `make check-matrix-anchors` | 0 |
| `typos` | 0 |
| `cargo check --workspace --no-default-features` | 0 |
| `git diff --check` | 0 |

Same CPU, job and cache settings as §7. `properties.rs` is 857 lines, under the default ceiling.

## 10. Critic round 2 follow-ups (orchestrator)

The Critic converged in round 2 with three S4 notes. The orchestrator applied all three:

- **S4-1.** The refusal advice took the account and host from the location text and told the user to
  configure them. A crafted location could then lead a user to point the global token at an
  attacker's account. The advice is now conditional: "If this token is for <host>, set
  adls.sas-token.<host> instead, or set adls.account-name to <account>." The tests pin the new text,
  and the configured-endpoint test now checks that branch never gives the conditional advice.
- **S4-2.** The §9.1 cross-reference now reads "§3, design list item 3, its step 4".
- **S4-3.** §8 and R131 now say only what was checked: Java's SDK logging redacts `sig`, and the
  Java exception text on a send failure is not decoded.
