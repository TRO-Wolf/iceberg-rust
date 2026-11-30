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

# Ledger — STORAGE-ERROR-URL-REDACT-1: OpenDAL error text carries no URL query secret

**Ledger id:** `STORAGE-ERROR-URL-REDACT-1-2026-11-30`
**Branch:** `fix/storage-error-url-redact`, cut from `e727957fe`. That commit is the head of
`fix/azdls-https-endpoint` (PR #394), which is stacked on `fix/azdls-sas-token-scope` (PR #393). Neither
is merged. Review the unit as `git diff e727957fe..HEAD`. Round 1 is `6540d0961`. Round 2 (§9) is the
commit after it.
**Matrix:** row R131 (FileIO), status unchanged (✅). The residue "SAS `sig` in send-failure error text"
is fixed.
**Files:**

| File | Lines at `e727957fe` → round 1 → round 2 | Change |
|---|---|---|
| `crates/storage/opendal/src/utils/redact.rs` | new → 489 → 614 | `RedactedError`, `redact_url_query_values`, the allowlist, `RedactingRetryInterceptor`; unit tests |
| `crates/storage/opendal/src/utils/test_support.rs` | new in round 2 → 138 | test-only: closed port, renderings, chain texts, a global `tracing` event capture |
| `crates/storage/opendal/src/utils.rs` | 95 → 172 → 158 | `from_opendal_error` sets a `RedactedError` as the source; one conversion test |
| `crates/storage/opendal/src/storage_impl.rs` | 237 → 237 → 237 | the `write_new` conflict arm sets a `RedactedError` as the source |
| `crates/storage/opendal/src/lib.rs` | 1934 → 1934 → 1934 | round 2: `finish_operator` installs `RedactingRetryInterceptor` (2 lines changed, net 0) |
| `crates/storage/opendal/src/s3.rs` | 332 → 332 → 408 | round 2: one real-path user-info test |
| `crates/storage/opendal/src/azdls/properties.rs` | 890 → 893 → 893 | declares the test module below |
| `crates/storage/opendal/src/azdls/properties/error_text_tests.rs` | new → 182 → 216 | three tests on the production `Storage` path |
| `crates/storage/opendal/Cargo.toml`, `Cargo.lock` | +1 line each in round 2 | `tracing`, owner-approved (below) |
| `docs/parity/GAP_MATRIX.md`, this ledger | | dated R131 sentence; this record |

`lib.rs` stays at its 1934 ceiling. Every other changed `.rs` file is under the default ceiling of 1000.
No ceiling changes. `deny.toml` is not changed. `crates/storage/` has no `map.md`.

**Dependency approval.** The owner approved this on 2026-11-30, for round 2, scoped to exactly two
changes:

- `tracing = { workspace = true }` under `[dependencies]` in `crates/storage/opendal/Cargo.toml`;
- the resulting `Cargo.lock` line, `"tracing",` in the `iceberg-storage-opendal` dependency list.

`git diff 6540d0961 -- Cargo.lock` is that one added line. The lock already held `tracing` 0.1.x through
`iceberg`, so no package was added. `git diff 6540d0961 -- deny.toml` is empty. `cargo machete` (in
`make check`) passes, because `redact.rs` uses `tracing::warn!` in production code. Round 1 changed no
manifest or lock.

## 1. Defect

When an HTTP send fails (connection refused, DNS, TLS, timeout), the fork's error text holds the full
request URL, so an Azure SAS `sig` reaches `Display`, `Debug` and the `source()` chain.

- OpenDAL 0.55 `raw/http_util/client.rs`, `impl HttpFetch for reqwest::Client`: the send failure adds
  `.with_context("url", uri.to_string())` (line 194) and sets the `reqwest::Error` as the source. The
  same file adds the `url` context on a bad URL (line 167) and on a body read failure (line 231).
- reqwest 0.12.28 `Display` for `Error` prints `error sending request for url (<URL>)`.
- The fork's `from_opendal_error` (`crates/storage/opendal/src/utils.rs`) set the `opendal::Error` as the
  source of the `iceberg::Error`, so both texts reached every rendering.
- OpenDAL removes `sig` only on the Azure error-response path (`raw/azure.rs:289`, `censor_sas_uri`).
  That filter matches `sig=` with case. It does not run on a send failure.
- `storage_impl.rs` `write_new` also set a raw `opendal::Error` as the source, in its conflict arm. That
  arm sees error responses. On Azure the `uri` there is censored for `sig=` only. On the other backends
  OpenDAL's `with_error_response_context` (`raw/http_util/error.rs:57`) adds the full `uri`.

Red on old (§5.2) shows the leak on the production path:

```
Unexpected => Failure in doing io operation, source: Unexpected (persistent) at stat, context: { url: https://myaccount.dfs.core.windows.net/myfs/a.parquet?action=getStatus&sv=2024-01-01&sig=SasSignatureSecret%2Bvalue%3D, called: http_util::Client::send, service: azdls, path: a.parquet } => send http request, source: error sending request for url (https://myaccount.dfs.core.windows.net/myfs/a.parquet?action=getStatus&sv=2024-01-01&sig=SasSignatureSecret%2Bvalue%3D)
```

PRs #393 and #394 make per-host and REST-vended SAS tokens live, so more tokens reach this path.

The same leak exists for credentials that other backends put in a query. reqsign 0.16.5
`aws/credential.rs:201` builds the STS URL with `WebIdentityToken=<token>` in the query. A send failure
there reaches the fork through OpenDAL's `new_request_credential_error`, with the reqwest text as its
source.

## 2. Java oracle

### 2.1 Artifacts

Copied from `unit6-critic/jars/` into this unit's scratch directory. No jar was downloaded. The sha1 of
each jar matches the `.sha1` file Maven Central publishes for it (fetched 2026-11-30 from
`https://repo1.maven.org/maven2/com/azure/<artifact>/<version>/<jar>.sha1`).

| Artifact | sha256 | sha1 (= Maven Central) |
|---|---|---|
| `azure-core-1.55.5.jar` | `cbab4d86b7c5017c97bf6c634568f55585478cfad7509fa8cf89acc6de7f82cf` | `93227034496e2a0dc0b7babcbba57f5a6bb8b4cb` |
| `azure-storage-file-datalake-12.24.1.jar` | `3169687b835d2136b8ca890f5f3631a72ec0fbf2c48aeba62ef1609b32d3bbb4` | `1c5cadfb75af9d10e4a2b0e045a754f77ec8adaf` |
| `azure-storage-blob-12.31.1.jar` | `6f6a550489fc6b7a0647c827f3a65ff6bd017d42757f0c2189507caa50ee1a55` | `254d6433a7f159094e943219617230c861933942` |
| `azure-storage-common-12.30.1.jar` | `727e5ba21de9bdde5e8780313cc37163f1b64837185f7cf87467b78cce6e3105` | `e94e0c1e780e479bc328ccaf35f10fd2c76c9778` |

The versions come from `azure-sdk-bom` 1.2.37, which Iceberg 1.10.0 pins (AZDLS-RELATIVE-PATH-1 §2.1).
The BOM pins `azure-core` 1.55.5. Decoder: JDK 11 `javap -c -p -constants`, and `javap -v -p` for the
bootstrap methods.

### 2.2 `UrlSanitizer` (azure-core 1.55.5, `com.azure.core.implementation.http.UrlSanitizer`)

- `<init>(Collection)`, offsets 4-22: a null or empty collection gives the predicate
  `"api-version"::equalsIgnoreCase` (bootstrap #0 is `String.equalsIgnoreCase`).
- Offsets 25-69: otherwise each name goes through `lambda$new$0` (`toLowerCase(Locale.ROOT)`) into a
  `Set`, `api-version` is added (offset 54), and the predicate is `lambda$new$1`:
  `set.contains(name.toLowerCase(Locale.ROOT))`. So the match ignores case.
- `getRedactedUrl(URL)`, offsets 0-16: an empty query returns `url.toString()` unchanged, with its user
  info and fragment.
- Offsets 19-43: `ImplUtils.parseUrl(url, false)`, then each pair from
  `CoreUtils.parseQueryParameters(query)` goes to `lambda$getRedactedUrl$2`, then `UrlBuilder.toString()`.
- `lambda$getRedactedUrl$2`: an allowed name keeps its value (offsets 13-40). Any other name gets the
  value `REDACTED` (offsets 47-59). The name itself is always kept.

Helpers, same jar:

- `ImplUtils.parseUrl(URL, boolean)` copies the protocol (offsets 13-30), host (35-56), port (61-75) and
  path (80-101). It copies the query only when the flag is true (124-131). It never reads the user info
  or the fragment. So when the query is non-empty, Java's sanitized URL has neither. When the query is
  empty, `getRedactedUrl` never calls it (offsets 0-16), and both stay.
- `ImplUtils$QueryParameterIterator.next()` splits on `&` (`indexOf(38)`, offset 153). The name ends at the
  first `=` (offset 38). A pair with no `=` gets the value `""` (offsets 77 and 117). Nothing is
  percent-decoded.
- `UrlBuilder.addQueryParameter` puts values in a `LinkedHashMap` by name (`Map.compute`,
  `QueryParameter.addValue`). `writeQueryValues` writes `name=value` for each value (offsets 34-56). So
  Java groups a repeated name in first-seen order and always writes `=`.

### 2.3 The query allowlists

`DataLakeHeadersAndQueryParameters` (datalake 12.24.1) and `BlobHeadersAndQueryParameters` (blob 12.31.1)
build `DATALAKE_QUERY_PARAMETERS` and `BLOB_QUERY_PARAMETERS` in `<clinit>` from 33 `String` constants
into a `HashSet` (bootstrap #0, `HashSet::new`). The two sorted lists are identical (0 diff lines):

`blockid blocklisttype comp copyid delimiter include marker maxresults prefix prevsnapshot restype rscc
rscd rsce rscl rsct se si sip ske skoid sks skt sktid skv snapshot sp spr sr srt ss st sv`

- `HttpLogOptions` `<clinit>` (offsets 226-231) sets `DEFAULT_QUERY_PARAMS_ALLOWLIST` to `api-version`.
- DataLake `BuilderHelper.getDefaultHttpLogOptions()` adds every DataLake query name through
  `addAllowedQueryParamName` (offsets 27-36, bootstrap #1).
- `HttpLoggingPolicy.<init>(HttpLogOptions)` builds `new UrlSanitizer(options.getAllowedQueryParamNames())`
  (offsets 141-153), or `new UrlSanitizer(null)` with no options (48-57).

So Java's DataLake log allowlist is these 33 names plus `api-version`, 34 in all, matched without case.

**Not on it:** `sig`, and also `action`, `resource`, `recursive`, `directory`, `continuation`, `upn`,
`timeout`, `position`, `flush`, `close` and `mode`. Java logs `action=getStatus` as `action=REDACTED`.
The brief expected `action` and the other operation names on the list. The bytecode does not have them.
`maxResults` is on it, as `maxresults`.

### 2.4 Where Java uses the sanitizer, and what a send failure throws

- `HttpLoggingPolicy$DefaultHttpRequestLogger.log` (offset 57) and
  `HttpLoggingPolicy$DefaultHttpResponseLogger.addBasicResponseProperties` (offset 28) log
  `getRedactedUrl`. `InstrumentationPolicy.startSpan` sets the span attribute `http.url` from
  `getRedactedUrl` (offsets 29-39).
- Send failure, `HttpLoggingPolicy.processSync`: the exception table (43-77 → 78, `RuntimeException`)
  catches it, logs `HTTP FAILED` at WARNING with the throwable, and rethrows the same object (`athrow`,
  offset 108). `createBasicLoggingContext` adds only `x-ms-client-request-id` and `traceparent`. The async
  path (`lambda$process$1`) logs the same message. So azure-core neither adds the URL to the exception
  nor removes it. The exception text is what the HTTP client threw.
- `AzureSasCredentialPolicy$1.beforeSendingRequest` builds only
  `IllegalStateException("Shared access signature credentials require HTTPS to prevent leaking the shared access signature.")`.
- The `String` constants and the exception sites of azure-core `RetryPolicy` and storage-common
  `RequestRetryPolicy` are fixed messages (`Retry attempts have been exhausted.`, the replayable-data
  messages, `'url' must be a valid URL`). Neither class puts the request URL in an exception text. Its
  only `getUrl` call routes to the secondary host.

### 2.5 Not on disk

The HTTP client jars are not on disk: `azure-core-http-netty` 1.15.13, `azure-core-http-okhttp` 1.12.12
and `azure-core-http-jdk-httpclient` 1.0.5 (BOM 1.2.37), and reactor-netty and netty under them. So the
text of the exception Java throws when a connection fails is **not decoded**. Whether that text holds
the full URL, and so whether the old fork leak was shared with Java, stays open. Nothing was downloaded.

### 2.6 What the fork must do

Java removes every query value outside its 34-name allowlist from the URLs it logs and traces, and
matches names without case. The fork's error text is what reaches its logs. So the fork applies the
same rule to its error text.

## 3. Design

### 3.1 Where

Every place the crate turns an `opendal::Error` into an `iceberg::Error`:

- `utils.rs` `from_opendal_error`. All `Storage` methods, `OpenDalReader`, `OpenDalWriter`, the list
  `stat` fan-out (`stat_incomplete_list_entries`) and the operator builds use it. Sweep:
  `git grep -n "from_opendal_error\|with_source(error)\|opendal::Error" crates/`.
- `storage_impl.rs` `write_new`, the `AlreadyExists | ConditionNotMatch` arm. It kept its own
  `.with_source(error)`.

No other crate holds an `opendal::Error`. `git grep -n "opendal::" crates/` outside
`crates/storage/opendal` finds only `use iceberg_storage_opendal::OpenDalStorageFactory`. No code in
`crates/` downcasts to `opendal::Error`. The two `downcast_ref::<std::io::Error>` calls (glue
`error.rs:81`, s3tables `commit_transport.rs:127`) walk AWS SDK errors, not FileIO errors.

### 3.2 What the source becomes

`RedactedError` (`utils/redact.rs`, crate-private) holds one redacted message per level of the original
chain, nested the same way:

- `RedactedError::new` walks `source()` from the `opendal::Error`, at most 16 levels
  (`MAX_SOURCE_DEPTH`). The walk is iterative, so a deep chain cannot overflow the stack.
- Each level keeps `redact_url_query_values(level.to_string())`.
- `Display` writes that level's message. `source()` returns the next level. `Debug` is derived, so it
  prints only the redacted messages.

The redaction runs on the rendered text of each level, not on known context keys. A new OpenDAL
context key, a new source type, or a URL in a response header is covered when its `Display` prints
the URL. The original error objects are dropped at conversion. No later rendering can reach them.

### 3.3 The redaction rule (`redact_url_query_values`)

- **A URL** starts at each `://`. It ends at the first whitespace or control character, `"`, `<` or `>`.
  `url::Url` and `http::Uri` never leave these raw in a URL. A run of `)`, `,` and `:` at the end is
  text after the URL: reqwest writes `(<URL>)`, the context list writes `, `, and anyhow writes `: `.
- **The query** runs from the first `?` to the first `#`. Pairs split on `&`. A name ends at the first
  `=`. Nothing is decoded, as in Java.
- **A name on the allowlist** keeps its pair as written. The allowlist is Java's 34 names (§2.3),
  matched with ASCII case folding.
- **Any other name** keeps the name and gets the value `REDACTED`, as in Java. An empty value is also
  `REDACTED`.
- **User info** (round 2): the part before the last `@` of the authority. A password, the text after its
  first `:`, becomes `REDACTED`, so `user:secret@` reads `user:REDACTED@`. A user name with no `:` is
  kept, so `abfss://myfs@…` stays readable.
- **The scheme, user name, host, port and path** are kept.

### 3.4 Differences from `UrlSanitizer`

- A pair with no `=` and a name not on the list becomes `REDACTED`. Java writes `name=REDACTED`, so it
  keeps a bare value such as `?SECRET` as a name.
- A fragment becomes `#REDACTED`. Java drops it when the query is non-empty, and keeps it when the query
  is empty.
- Case folding is ASCII. Java uses `toLowerCase(Locale.ROOT)`. A non-ASCII name that Java folds onto an
  allowed name (for example with U+212A KELVIN SIGN) stays redacted here.
- The fork keeps pair order and repeated names in place. Java groups them. This changes no value.
- The fork keeps the user name and redacts a password, with or without a query. Java drops the user info
  when the query is non-empty, and keeps all of it, password included, when the query is empty.
- A value whose last characters are `)`, `,` or `:` shows those characters after `REDACTED`. The
  secrets on these paths (a SAS `sig`, an S3 or GCS signature, an STS token) are base64,
  percent-encoded or hex. None of those forms ends with `)`, `,` or `:`.

### 3.5 Error semantics kept

- `iceberg::ErrorKind`: `Unexpected` from `from_opendal_error`, and `PreconditionFailed` from the
  `write_new` conflict arm, as before.
- `retryable()`: `false`, as before. The fork never copied OpenDAL's temporary flag. OpenDAL's
  `RetryLayer` reads it on the original error, before the conversion.
- The message `Failure in doing io operation` and the `write_new` message are unchanged.
- `write_new` still reads `error.kind()` on the original error to pick its arm.
- OpenDAL's `RetryLayer` keeps its policy: 3 retries after 1 s, 2 s and 4 s. Round 2 changes only its
  notify hook (§3.6).

### 3.6 The retry warning (round 2)

OpenDAL 0.55 `RetryLayer::new()` installs `DefaultRetryInterceptor` (`layers/retry.rs:265-273`). It logs
`will retry after {}s because: {err}` at WARN, target `opendal::layers::retry`, through the `log` crate.
`err` is the original error, before any conversion, so the line holds the full URL and the SAS `sig`.
`client.rs:244-251` marks a reqwest `is_request()` error temporary, so every send failure is retried and
logged three times.

`finish_operator` (`lib.rs`) now uses `RetryLayer::new().with_notify(RedactingRetryInterceptor)`.
`RedactingRetryInterceptor` (`utils/redact.rs`) emits one `tracing::warn!` per retry:

- target `iceberg_storage_opendal::utils::redact`;
- field `retry_after_seconds`, the delay as `f64`;
- field `error`, `redact_url_query_values(&error.to_string())`, the same function as the error text;
- message `retrying a storage operation`.

The level stays WARN. The fork logs through `tracing`, as AGENTS.md asks.

## 4. What changed in error rendering

| Rendering | Before | After |
|---|---|---|
| `format!("{err}")` | kind, message, then the OpenDAL `Display` | the same text, with each non-allowed query value, each fragment and each user-info password `REDACTED` (see the over-redaction note below) |
| `format!("{err:?}")` | `Source:` line = every level's `Display`, joined by `: ` | the same text, with the same parts `REDACTED` |
| `format!("{err:#?}")` | the OpenDAL `Debug` struct, then `reqwest::Error`, then hyper-util's `Debug` | nested `RedactedError { message, source }`, one per level |
| `err.source()` and below | `opendal::Error`, `reqwest::Error`, hyper-util errors, `std::io::Error` | `RedactedError`, same number of levels (16 at most) |

**Proof that only secret values changed on the real renderings.**

- `test_converted_error_renders_as_the_original_with_only_query_values_redacted` builds the old error
  and the new one from the same OpenDAL chain. It asserts `{new}` equals `redact({old})`, `{new:?}`
  equals `redact({old:?})` (backtrace section cut), and the chain length is the same (4).
- On the real send failure, a scratch probe printed every rendering on the old tree and on this tree.
  In the old text, `action=getStatus` → `action=REDACTED` and `sig=SasSignatureSecret%2Bvalue%3D` →
  `sig=REDACTED` gives exactly the new text, for the top `Display`, the top `Debug`, and the `Display`
  of each of the five source levels (`unit11/probe-old.log`, `unit11/probe-new.log`).

**Over-redaction (round 2 correction).** Round 1 said every other character is unchanged. That holds
for the renderings above, not for every text. The rule reads any character after a URL as part of it,
up to whitespace, a control character, `"`, `<` or `>`, less a trailing run of `)`, `,` and `:`. So a
`}`, `]`, `'`, `;`, `\`, `.` or `!` written directly after a redacted value, with no space, becomes part
of `REDACTED` and is not shown. For example `{url: https://h/p?sig=x}` reads
`{url: https://h/p?sig=REDACTED`. This drops text. It never shows a secret. No rendering in this
section puts such a character directly after a URL: OpenDAL writes ` }` and `, `, reqwest writes `)`,
and anyhow writes `: `.

**What is lost.**

- Downcasts. `downcast_ref::<opendal::Error>()`, `::<reqwest::Error>()` and `::<std::io::Error>()` on the
  chain return `None`. So `opendal::Error::kind()`, `is_temporary()`, `backtrace()`, reqwest's
  `is_connect()`, `is_timeout()`, `url()`, and `io::Error::kind()` are gone. No code in `crates/` uses
  them (§3.1). The `Display` text still names the OpenDAL kind and status, the operation, the reqwest
  failure and the OS error.
- Fields printed only by `{:#?}`. Before, the hyper-util `ConnectError` `Debug` held the peer address
  (`127.0.0.1:46251` in the probe) and `Os { code: 111, kind: ConnectionRefused }`. The `Display` chain
  has `tcp connect error` and `Connection refused (os error 111)`, but not the peer address. The
  OpenDAL fields (status, operation, context list) were already in its `Display`.
- Levels past 16. No real chain here comes near it. The send failure has 5 levels below the iceberg
  error.
- Query values that are not secret but are not on Java's list, such as `action=getStatus` and
  `resource=file`, now read `REDACTED`. That is Java's rule.

### 4.1 Retry warnings (round 2)

| | Before | After |
|---|---|---|
| Emitter | OpenDAL `DefaultRetryInterceptor` | the fork's `RedactingRetryInterceptor` |
| Facade | `log` | `tracing` |
| Target | `opendal::layers::retry` | `iceberg_storage_opendal::utils::redact` |
| Level | WARN | WARN |
| Text | `will retry after {d}s because: {err}`, raw | message `retrying a storage operation`, fields `retry_after_seconds` and `error` (redacted as in §3.3) |
| Count | one per retry (3 for a refused connection) | the same |

A `log` filter or subscriber that matched `opendal::layers::retry` no longer sees these lines. A
`tracing` subscriber sees them under the new target. Whether an application that installs only a `log`
logger still sees them depends on `tracing`'s `log` feature in that application's build. It is off for
`iceberg-storage-opendal` alone; in this workspace `sqlx-core` and `sqlx-sqlite` turn it on. With the
feature on and no `tracing` subscriber set, `tracing` forwards the event to `log`, so a log-only
application still sees the warning, redacted, under target `iceberg_storage_opendal::utils::redact`.
With the feature off, it does not see it.

## 5. Evidence

### 5.1 Tests

| Test | Risk pinned | On `e727957fe` production code |
|---|---|---|
| `azdls/properties/error_text_tests.rs` `test_send_failure_error_text_redacts_the_sas_signature` | a real send failure through `Storage::metadata` puts no SAS signature in any rendering of the error or its chain; the text still holds `url: https://myaccount.dfs.core.windows.net/myfs/a.parquet?action=REDACTED&sv=2024-01-01&sig=REDACTED, ` and `error sending request for url (…same…)`; kind `Unexpected`, not retryable | **red** |
| `azdls/properties/error_text_tests.rs` `test_write_new_conflict_error_text_redacts_the_sas_signature` | the `write_new` conflict arm puts no SAS signature in any rendering; the text holds `uri: …?resource=REDACTED&sv=2024-01-01&sig=REDACTED, ` and starts `PreconditionFailed => Cannot create … source: ConditionNotMatch`; kind `PreconditionFailed` | **red** |
| `utils.rs` `test_from_opendal_error_redacts_non_azure_secrets_in_every_rendering_of_the_chain` | S3 presign (`X-Amz-Credential`, `X-Amz-Security-Token`, `X-Amz-Signature`) and GCS `X-Goog-Signature` values are in none of the 12 renderings; the redacted URLs are exact; kind `Unexpected`; not retryable although the OpenDAL error is temporary | **red** |
| `azdls/properties/error_text_tests.rs` `test_send_failure_retry_warnings_redact_the_sas_signature` (round 2) | the same real send failure emits exactly three retry warnings, at WARN, with `retry_after_seconds` `1.0`, `2.0`, `4.0`, each `error` starting `Unexpected (temporary) at stat, context: { url: <redacted stat URL>, `; no captured `tracing` event holds the signature | **red** (no fork warning; §5.5 shows the old `log` lines) |
| `s3.rs` `test_send_failure_error_text_redacts_an_endpoint_user_info_password` (round 2) | an S3 endpoint `http://user:<password>@127.0.0.1:<closed port>` puts the password in no rendering; the text holds `url: http://user:REDACTED@127.0.0.1:<port>/bucket/key.parquet, `; kind `Unexpected` | **red** |
| `utils/redact.rs`, 21 tests | the rule of §3.3 and §3.4, user info, punctuation inside a value, the chain shape, the depth bound of 16 (a literal), the interceptor's event, and old-versus-new equality (§4) | not on the old tree (new module) |

Round 2 also made the send-failure test assert the chain: 6 levels (the iceberg error and 5 sources),
and the last level's text holds `Connection refused`.

**The real path.** `error_text_tests.rs` builds `OpenDalStorage::Azdls` with the production
`azdls_config_parse` and `AzureSasTokens::from_props`, as `azdls_storage` does, but keeps a handle on the
operator cache. `route_requests_through` resolves the location through `create_operator`, then
replaces the one cached operator with the same operator layered with `HttpClientLayer`. The test then
calls the `Storage` trait (`metadata`, `write_new`). The S3 test does the same with
`s3_config_parse` and a plain `.no_proxy()` client. So `create_operator`, the cache, the operator's
retry and concurrency layers, OpenDAL's azdls service and reqsign signing, `stat`, and
`from_opendal_error` are all production code. Only the HTTP client is the test's.

- **Send failure.** A `reqwest::Client` with `.resolve("myaccount.dfs.core.windows.net", 127.0.0.1:<port>)`
  and `.no_proxy()`. The port came from a listener that was bound and dropped, so nothing listens. No
  network, no DNS. TLS is never reached. OpenDAL's `RetryLayer` retries the temporary error three times,
  so the test takes about 7 seconds.
- **Conflict.** A `ConflictFetcher` (`HttpFetch`) answers the create with an OpenDAL
  `ConditionNotMatch` error whose `uri` context is the request URI. That mirrors
  `with_error_response_context`.
- **Non-vacuity.** A test that never reached the failure has no URL in its text, so the exact redacted
  URL assertions fail. The host, the path, `sv=2024-01-01` and the key names must survive.
- **Event capture** (`utils/test_support.rs`, round 2). `ThreadEventCapture::start` installs one global
  `tracing` subscriber for the test binary, once, and keeps the events of the calling thread.
  `#[tokio::test]` runs on one thread, so the retry interceptor reports on the test's thread. A first
  version used `tracing::subscriber::set_default`. It lost the first warning in 2 of 9 runs. The cause
  was not proven. The likely cause: with one scoped dispatcher, `tracing-core` computes a callsite's
  interest from the thread that hits it first, and another test thread has no subscriber. With the
  global subscriber, 15 runs in a row passed. `tracing-subscriber` is not a
  dependency of this crate and is not used.

### 5.2 Red on old (re-run in round 2)

- The tree is `git archive e727957fe` in scratch (`unit11/oldtree`), built by
  `unit11/scripts/make_oldtree_r2.py`. It adds this unit's test code: `error_text_tests.rs` and its
  declaration in `properties.rs`, `utils/test_support.rs` and its declaration in `utils.rs`, and the new
  test modules of `utils.rs` and `s3.rs`. It also takes the approved `Cargo.toml` and `Cargo.lock` lines,
  because the event capture needs `tracing`.
- The script asserts that the production text of `utils.rs`, `s3.rs` and `properties.rs`, and all of
  `storage_impl.rs`, `lib.rs` and `azdls.rs`, equals `e727957fe`, and that `redact.rs` is absent.
- It was built in its own target directory (`unit11/tgt-old`). The run printed
  `Compiling iceberg-storage-opendal v0.9.1 (…/unit11/oldtree/crates/storage/opendal)`. The log
  (`unit11/old-red-r2.log`) is newer than every test file it ran.

Population **103** (the 98 tests of `e727957fe` plus the 5 new tests that compile there). Result:
**5 red out of 103**: the five tests of §5.1 marked red. Failure text:

```
test_send_failure_error_text_redacts_the_sas_signature … panicked at crates/storage/opendal/src/azdls/properties/error_text_tests.rs:94:9:
the SAS signature is in the error text: Unexpected => Failure in doing io operation, source: Unexpected (persistent) at stat, context: { url: https://myaccount.dfs.core.windows.net/myfs/a.parquet?action=getStatus&sv=2024-01-01&sig=SasSignatureSecret%2Bvalue%3D, called: http_util::Client::send, service: azdls, path: a.parquet } => send http request, source: error sending request for url (https://myaccount.dfs.core.windows.net/myfs/a.parquet?action=getStatus&sv=2024-01-01&sig=SasSignatureSecret%2Bvalue%3D)

test_write_new_conflict_error_text_redacts_the_sas_signature … panicked at crates/storage/opendal/src/azdls/properties/error_text_tests.rs:94:9:
the SAS signature is in the error text: PreconditionFailed => Cannot create abfss://myfs@myaccount.dfs.core.windows.net/a.parquet: file already exists, source: ConditionNotMatch (persistent) at write, context: { uri: https://myaccount.dfs.core.windows.net/myfs/a.parquet?resource=file&sv=2024-01-01&sig=SasSignatureSecret%2Bvalue%3D, service: azdls, path: a.parquet, written: 3 } => the conflict fetcher answers every request with a conflict

test_from_opendal_error_redacts_non_azure_secrets_in_every_rendering_of_the_chain … panicked at crates/storage/opendal/src/utils.rs:97:17:
AKIDEXAMPLESECRET is in the error text: Unexpected => Failure in doing io operation, source: Unexpected (temporary) at http_util::Client::send, context: { url: https://bucket.s3.us-east-1.amazonaws.com/dir/k.parquet?X-Amz-Credential=AKIDEXAMPLESECRET%2F20240101&X-Amz-Security-Token=S3SESSIONSECRET&X-Amz-Signature=S3SIGNATURESECRET&prefix=dir } => send http request, source: error sending request for url (https://bucket.s3.us-east-1.amazonaws.com/dir/k.parquet?X-Amz-Credential=AKIDEXAMPLESECRET%2F20240101&X-Amz-Security-Token=S3SESSIONSECRET&X-Amz-Signature=S3SIGNATURESECRET&prefix=dir)

test_send_failure_retry_warnings_redact_the_sas_signature … panicked at crates/storage/opendal/src/azdls/properties/error_text_tests.rs:173:5:
assertion `left == right` failed: [ …hyper_util trace and debug events only… ]
  left: []
 right: [Some("1.0"), Some("2.0"), Some("4.0")]

test_send_failure_error_text_redacts_an_endpoint_user_info_password … panicked at crates/storage/opendal/src/s3.rs:394:13:
the endpoint password is in the error text: Unexpected => Failure in doing io operation, source: Unexpected (persistent) at stat, context: { url: http://user:UserInfoPasswordSecret@127.0.0.1:40121/bucket/key.parquet, called: http_util::Client::send, service: s3, path: key.parquet } => send http request, source: error sending request for url (http://127.0.0.1:40121/bucket/key.parquet)
```

The round-1 log cited `:105:9` and `:110:17`. Those lines moved when round 2 moved the helpers to
`test_support.rs`. The citations above come from the round-2 run.

**Why the retry test is red on old for a missing warning, not a leak.** The old warnings go through
`log`. This crate cannot name `log` without a new manifest line, which is not approved. So the
committed test cannot capture them. It fails on old because the fork's `tracing` warning is absent.
Two more pieces of evidence close the gap:

- Mutant R1 (§6) restores `RetryLayer::new()` on the round-2 tree. The test goes red.
- §5.5 captures the old `log` lines in scratch.

### 5.3 Green on the fix

- `cargo test -p iceberg-storage-opendal --all-features --lib`: **124 passed**, that is 98 base tests plus
  26 new (21 in round 1, 5 in round 2).
- `--no-default-features --features opendal-azdls`: **80 passed**, that is 55 plus 25.
- `--no-default-features --features opendal-s3`: **46 passed**. The 22 `utils.rs` and `redact.rs` tests
  and the S3 test run here. The three Azure tests need `opendal-azdls`.

### 5.4 Header credentials are not in error text

A scratch probe on the old tree (production identical for this) used a shared key
(`adls.account-name` + `adls.account-key`) and the same send failure. Across all 18 renderings, none
held `SharedKey`, `authorization`, `Authorization`, `x-ms-date`, `x-ms-version` or the key text
(`unit11/probe-headers-old.log`). From the source:

- OpenDAL's error contexts hold the URL (`client.rs`), the response URI and the response `Parts`
  (`error.rs:57-65`, `azure.rs:289-297`), and a header *name* (`header.rs:142`). The response `Parts`
  are response headers, with `Set-Cookie`, `WWW-Authenticate` and `Proxy-Authenticate` removed. No
  context holds a request header.
- `build_header_value` sets the `InvalidHeaderValue` as its source. That `Display` has no value.
- reqwest's `Display` prints the kind and the URL. hyper-util's prints the connect stage and the OS
  error.

Not checked: bearer-token paths (client secret, workload identity, IMDS), which need a token endpoint.

### 5.5 The retry `log` lines, old and new (scratch only)

`unit11/scripts/log_probe.rs` installs a `log::Log` and the event capture, then runs the real send
failure. `unit11/scripts/add_log_probe.sh` adds it with a **scratch-only** `log = "0.4"` dev-dependency.
That line was never in the worktree.

- Old tree (`e727957fe` production, `unit11/log-probe-old.log`): 15 `log` records. Three are
  `WARN opendal::layers::retry will retry after 1s|2s|4s because: Unexpected (temporary) at stat,
  context: { url: https://myaccount.dfs.core.windows.net/myfs/a.parquet?action=getStatus&sv=2024-01-01&sig=SasSignatureSecret%2Bvalue%3D, … }`.
  So 3 records hold the signature. No `tracing` event holds it.
- Round-2 tree (a copy of the worktree, `unit11/log-probe-new.log`): 12 `log` records, none from
  `opendal::layers::retry`, none with the signature. Three `tracing` events at WARN, target
  `iceberg_storage_opendal::utils::redact`, `error` field with `action=REDACTED&sv=2024-01-01&sig=REDACTED`.
  No event holds the signature.

## 6. Mutants

The scratch harness (`unit11/scripts/mutate.py`, mutants in `unit11/scripts/mutants.py`) applies one
mutant at a time:

- Each edit is an exact text anchor. The harness hard-fails when an anchor does not match exactly once.
- It copies each file first, restores it after the run, checks the restore by text compare, and
  refreshes the mtime.
- It then re-runs the suite. The mutant run must print the `Compiling iceberg-storage-opendal` line with
  the worktree path. The restore run must print it too and give 119 passed, or the harness stops.

Every mutant compiled, every mutant and restore run printed that `Compiling` line, and every restore run
gave 119 passed. After all runs, `redact.rs`, `utils.rs` and `storage_impl.rs` matched their pre-run md5.

Population: the full `cargo test -p iceberg-storage-opendal --all-features --lib` suite, **119**. Short
names drop the module prefix. `send_failure` and `write_new_conflict` are the two real-path tests,
`non_azure` is the `utils.rs` conversion test, and `old_vs_new` is
`test_converted_error_renders_as_the_original_with_only_query_values_redacted`.

| Mutant | Result | Red tests |
|---|---|---|
| M1 `sig` added to the allowlist | 15 red out of 119 | `send_failure`, `write_new_conflict`, and 13 `redact.rs` tests |
| M2 Display only: `Debug` prints each level's unredacted `{:?}` | 4 red out of 119 | `send_failure`, `write_new_conflict`, `non_azure`, `test_redacted_error_keeps_one_redacted_level_per_source` |
| M3 top level only: levels below the first keep their raw text | 5 red out of 119 | `send_failure`, `non_azure`, `old_vs_new`, `…keeps_one_redacted_level_per_source`, `…stops_at_the_source_depth_bound` |
| M4 denylist holding only `sig` (case ignored) | 9 red out of 119 | `send_failure`, `write_new_conflict`, `non_azure`, `test_secrets_of_other_backends_are_redacted_by_default`, and 5 more `redact.rs` tests |
| M5a `from_opendal_error` kind `DataInvalid` | 3 red out of 119 | `send_failure`, `non_azure`, `old_vs_new` |
| M5b OpenDAL temporary flag copied to `with_retryable` | 1 red out of 119 | `non_azure` |
| M5c `write_new` conflict kind `Unexpected` | 1 red out of 119 | `write_new_conflict` |
| M6 host and path redacted (`push_str(REDACTED)` for the part before `?`) | 18 red out of 119 | `send_failure`, `write_new_conflict`, `non_azure`, and 15 `redact.rs` tests |
| M7 `from_opendal_error` keeps the raw OpenDAL error (the defect) | 3 red out of 119 | `send_failure`, `non_azure`, `old_vs_new` |
| M8 `write_new` conflict arm keeps the raw OpenDAL error | 1 red out of 119 | `write_new_conflict` |
| M9 allowlist match with case | 1 red out of 119 | `test_parameter_names_match_the_allowlist_without_regard_to_case` |
| M10 no trailing `)`, `,`, `:` handling | 6 red out of 119 | `send_failure`, `write_new_conflict`, `old_vs_new`, and 3 `redact.rs` tests |
| M11 fragment kept | 1 red out of 119 | `test_a_fragment_is_redacted` |
| M12 a pair without `=` kept | 1 red out of 119 | `test_a_parameter_without_a_value_is_redacted_unless_allowed` |
| M13 whitespace does not end a URL | 8 red out of 119 | `send_failure`, `write_new_conflict`, `old_vs_new`, and 5 `redact.rs` tests |
| M14 no depth bound | 1 red out of 119 | `test_redacted_error_stops_at_the_source_depth_bound` |
| M15 chain cut to one level (`take(1)`) | 4 red out of 119 | `non_azure`, `old_vs_new`, `…keeps_one_redacted_level_per_source`, `…stops_at_the_source_depth_bound` |

Full red lists are in `unit11/mutlogs/results.json`.

- **M4 is the denylist mutant.** The real Azure tests go red only because `action=getStatus` and
  `resource=file` stay visible. The non-Azure secrets (`non_azure`, `…other_backends…`) leak.
- **M5b** is caught only by `non_azure`. The real send failure ends `persistent` after OpenDAL's
  retries, so copying the temporary flag would change nothing there.
- **M3 leaves `write_new_conflict` green.** Its OpenDAL error has the URL in level 0 and no source.
- **M6 breaks the non-vacuity check.** The exact-URL assertions of both real-path tests go red.

### 6.1 Round 2 mutants

Same harness, run on a copy of the round-2 worktree (`unit11/newtree`) in its own target directory
(`unit11/tgt-new2`). Mutants in `unit11/scripts/mutants_r2.py`, logs in `unit11/mutlogs-r2/`. Every
mutant compiled. Every mutant and restore run printed
`Compiling iceberg-storage-opendal v0.9.1 (…/unit11/newtree/crates/storage/opendal)`. Every restore run
gave 124 passed, and the three mutated files matched their pre-run md5 after the runs.

Population: the full `--all-features --lib` suite, **124**. `retry_warnings` is
`test_send_failure_retry_warnings_redact_the_sas_signature`, `interceptor` is
`test_retry_interceptor_warns_with_the_delay_and_the_redacted_error`, `s3_user_info` is the S3 real-path
test, and `user_info` is `test_a_user_info_password_is_redacted_and_the_user_is_kept`.

| Mutant | Result | Red tests |
|---|---|---|
| M1 `sig` added to the allowlist (re-run) | 19 red out of 124 | `send_failure`, `retry_warnings`, `write_new_conflict`, `interceptor`, and 15 more `redact.rs` tests |
| M7 `from_opendal_error` keeps the raw OpenDAL error (re-run) | 4 red out of 124 | `send_failure`, `s3_user_info`, `non_azure`, `old_vs_new` |
| K1 `MAX_SOURCE_DEPTH` 16 → 3 (Critic) | 2 red out of 124 | `send_failure` (chain depth 6), `test_redacted_error_stops_at_sixteen_levels` |
| K2 `)`, `,`, `;`, `'`, `]`, `}` end a URL (Critic) | 1 red out of 124 | `test_punctuation_inside_a_value_stays_redacted` |
| R1 `RetryLayer::new()` without `with_notify` (round-1 code) | 1 red out of 124 | `retry_warnings` |
| R2 the interceptor logs the raw error (`error = %error`) | 2 red out of 124 | `retry_warnings`, `interceptor` |
| R3 the interceptor drops `retry_after_seconds` | 2 red out of 124 | `retry_warnings`, `interceptor` |
| R4 the interceptor logs at INFO | 2 red out of 124 | `retry_warnings`, `interceptor` |
| U1 a user-info password is kept | 2 red out of 124 | `s3_user_info`, `user_info` |
| U2 a bare user (`myfs@`) is redacted | 2 red out of 124 | `test_a_url_without_a_query_is_unchanged`, `user_info` |
| M6 host and path redacted (re-anchored for `push_redacted_location`) | 22 red out of 124 | `send_failure`, `retry_warnings`, `write_new_conflict`, `non_azure`, and 18 `redact.rs` tests |

In round 1, K1 and K2 survived 0 out of 119 (the Critic's run). Round 2 kills both. The other round-1
mutants (M2-M5c, M8-M15) target code that round 2 did not change. They were not re-run.

## 7. Gates

Round 2 re-ran every gate on the round-2 worktree. Round 1 gave the same exits with 119, 76 and 42
passed.

| Gate | Exit |
|---|---|
| `cargo test -p iceberg-storage-opendal --all-features --lib` | 0 (124 passed) |
| `cargo test -p iceberg-storage-opendal --no-default-features --features opendal-azdls --lib` | 0 (80 passed; 2 warnings, both in untouched code: `storage_impl.rs:206` unused `use super::*`, `utils.rs:25` unused `is_truthy`) |
| `cargo test -p iceberg-storage-opendal --no-default-features --features opendal-s3 --lib` | 0 (46 passed; 1 warning, `storage_impl.rs:206`, untouched) |
| `make check` (fmt, clippy `--all-targets --all-features --workspace -D warnings`, taplo, machete, agent-artifact, matrix-anchor, comment-block, file-size, lock-align script tests) | 0 (`cargo-machete didn't find any unused dependencies`) |
| `make check-matrix-anchors` | 0 |
| `typos` | 0 |
| `cargo deny check` (not part of `make check`) | 0 (`advisories ok, bans ok, licenses ok, sources ok`) |
| `cargo check --workspace --no-default-features` | 0 |
| `git diff --check`, and `git diff --cached --check` with the new files staged | 0 |
| `git diff 6540d0961 -- Cargo.lock` | the one added line `"tracing",` |

Every cargo command ran under `taskset -c 16-31` with `-j8` (or `CARGO_BUILD_JOBS=8` for `make`) and
`CARGO_CACHE_AUTO_CLEAN_FREQUENCY=never`. The worktree's runs used its own `target/`. The old tree used
`unit11/tgt-old`. The round-2 mutants used `unit11/tgt-new2`.

The crate's integration targets need Docker and do not touch this path. They were not run.

Not verified: a live Azure account, a TLS failure, a timeout, and a DNS failure. The tests cover a
refused connection (reqwest) and an error from the HTTP client (the conflict fetcher).

## 8. Found, not fixed

- **Fixed in round 2** (kept here for the record): OpenDAL's retry warning logged the raw error through
  `log` (§3.6, §4.1), and a user-info password escaped the redaction (§3.3).
- **Java's send-failure exception text is not decoded** (§2.5). The HTTP client jars are not on disk.
- **Leak shapes no current renderer produces.** The redactor does not cover these. Each is unreachable
  today for the reason given.
  - Shared with Java, whose `QueryParameterIterator` also splits only on `&` (§2.2):
    - `?sv=1;sig=S`: the value of the allowed name `sv` is `1;sig=S`, so it is kept.
    - `?sv=1?sig=S`: the second `?` is inside the value of `sv`, so it is kept.
    - `?prefix=https://b/?sig=S`: `prefix` is allowed, and a URL inside a value is not scanned again.

    The first two need a SAS string with `;` or a second `?`. Azure issues SAS strings joined by `&`, and
    reqsign appends the configured string as is (`azure/storage/signer.rs:61`). So only a malformed,
    user-supplied token reaches them, and Java keeps them too. The third needs `://` in a `prefix`
    value. OpenDAL builds the S3 `prefix` and the azdls `directory` with `percent_encode_path`
    (`raw/http_util/uri.rs:36-55`; `services/s3/core.rs:723`, `services/azdls/core.rs:345`). That set
    encodes `:`, `?` and `=`, so the value holds `%3A//`, not `://`.
  - Text without `://`: a bare query string, or a `url::Url` `Debug` struct (`query: Some("…")`). No
    `Display` in the chains of §4 prints either.
  - `https:\/\/`, a JSON-escaped URL. No rendering in §4 holds one.
  - A raw `"` in the path ends the URL early, so a query after it is not redacted. `http::Uri` accepts a
    raw `"` in a path (http 1.5 `uri/path.rs:435`), but OpenDAL percent-encodes `"` in every path it
    builds.
  - Whitespace inside a value ends the URL early, so the rest of the value shows. `http::Uri` rejects
    whitespace in a query (`uri/path.rs`, `build_query_map`), and `url::Url` percent-encodes it.
  - **Correction (STORAGE-DOT-SEGMENT-1 round 2, 2026-11-30).** The two items above are reachable
    through location text. A location is raw text, so a `"`, a space, `<` or `>` in a user-info password,
    a query value or a fragment reaches an error message unencoded. STORAGE-DOT-SEGMENT-1 round 1 passed
    locations through `redact_url_query_values`, and its Critic showed `abfs://myfs:Pass"Secret1@…` and
    `?sig=Sig"Secret7` leak. Location text in error messages now goes through `redacted_location`
    (`utils/redact.rs`), which does not depend on these terminators. See
    `task/storage-dot-segment-1-ledger.md` §12.2.
- **Over-redaction** (§4): a `}`, `]`, `'`, `;`, `\`, `.` or `!` directly after a redacted value is
  dropped with it. Recorded, not changed.
- **OpenDAL's `censor_sas_uri` matches `sig=` with case** (`raw/azure.rs`, `starts_with("sig=")`). This
  unit covers its output in error text. Recorded only.
- **Other HTTP clients in the workspace.** The REST, Glue and S3 Tables catalogs build their own errors.
  This unit covers only errors converted from OpenDAL. They were not swept.

## 9. Round 2 (Critic follow-ups)

The independent Critic converged on `6540d0961` with no S1 or S2. Round 2 is a new commit on top.

| Item | Done |
|---|---|
| S3-1 retry log leaks `sig` | `RedactingRetryInterceptor` via `RetryLayer::with_notify` (§3.6); `lib.rs` net 0 lines; `tracing` approved (header); real-path test `retry_warnings` and unit test `interceptor`; red on old (§5.2), scratch `log` proof (§5.5), mutants R1-R4 (§6.1) |
| S3-2 user-info password | `push_redacted_location` writes `user:REDACTED@`, keeps a bare user (§3.3); S3 real-path test red on old (§5.2); unit test; mutants U1, U2 |
| S3-3 punctuation inside a value | `test_punctuation_inside_a_value_stays_redacted`, with `sig=a,b)c;d'e]f}g`, `sig=SEC,RETI, next` and two context cases; K2 now 1 red out of 124 |
| S3-4 depth bound and real chain depth | `test_redacted_error_stops_at_sixteen_levels` uses literals 20, 16 and `level 15`; the send-failure test asserts 6 levels and `Connection refused` in the last; K1 now 2 red out of 124 |
| S4-1 stale red-on-old | re-run on a fresh old tree; citations `:94:9`, `:97:17`, `:173:5`, `:394:13` (§5.2) |
| S4-2 Java statements | §2.2 and §3.4 now say Java drops user info and the fragment only when the query is non-empty |
| S4-3 "all other text unchanged" | corrected: over-redaction note in §4, and in R131 |
| S4-4 unreachable leak shapes | listed with reasons in §8 |

## 10. Critic round 2 follow-ups (orchestrator)

The Critic converged in round 2 with two S3 and two S4 notes. All four are about what this ledger
records; the orchestrator applied them here and in R131, with no code change.

- **N1 (S3), reachable residue: an S3 endpoint password with a raw `/`, `?` or `#`.** `http::Uri` ends
  the authority at the first `/`, `?` or `#`, so `push_redacted_location` sees no `@` in the authority.
  On the production S3 path, with a refused connection, the Critic's probe printed:
  - `s3.endpoint=http://user:Mz1/Mz1b@127.0.0.1:<port>` gives `url: http://user:Mz1/Mz1b@127.0.0.1:…`
    and OpenDAL's `request url is invalid` (`client.rs`, about lines 164-168): the whole password
    shows;
  - `user:Mq1?Mq1b` gives `url: http://user:Mq1/?REDACTED`: `Mq1` shows;
  - `user:Mh1#Mh1b` gives `url: http://user:Mh1/`: `Mh1` shows.

  It needs a misconfigured endpoint, and such a request can never succeed. Every other user-info shape
  the Critic tried is redacted (raw `@` or `:` in the password, `%40`, `%2F`, an empty user, an encoded
  user). A fix would validate or encode the user info of `s3.endpoint` when the config is parsed, which
  is a behaviour change. Recorded, not fixed.
- **N2 (S3), dependency DEBUG logs the fork cannot intercept.**
  - reqsign 0.16.5 `aws/credential.rs:148` logs
    `debug!("load credential via assume_role_with_web_identity failed: {err:?}")` through `log`. When
    the STS send fails, that error holds the STS URL with `WebIdentityToken=<JWT>`. It is reachable when
    config loading is on and the web-identity environment variables are set (EKS IRSA).
  - OpenDAL 0.55 `services/s3/backend.rs` logs `backend build started: {:?}` and `backend use endpoint`
    at DEBUG, and `S3Config`'s `Debug` includes `endpoint`. So an endpoint password, including N1's
    shapes, appears at DEBUG when the operator is built. The Critic captured 2 such lines per S3 case.

  Both are at DEBUG, through `log`, inside dependencies. Recorded, not fixed.
- **N3 (S4):** §4.1 now says the `log`-only case depends on `tracing`'s `log` feature.
- **N4 (S4), future hazard:** `utils/test_support.rs` calls `set_global_default(...).expect(...)`. If
  another test in this lib binary later installs a global subscriber, the second install panics.
  Nothing does today.
