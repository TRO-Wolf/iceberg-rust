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

# Ledger — STORAGE-DOT-SEGMENT-1: no request path changes between OpenDAL and the wire

**Ledger id:** `STORAGE-DOT-SEGMENT-1-2026-11-30`
**Branch:** `fix/storage-dot-segment-escape`, cut from `699d22be9`. That commit is the head of
`fix/storage-error-url-redact` (PR #396), stacked on #394 and #393. None is merged. Review the unit as
`git diff 699d22be9..HEAD`.
**Matrix:** row R131 (FileIO), status unchanged (✅). The residue "dot segments escape the container"
(AZDLS-HTTPS-ENDPOINT-1) is fixed.
**Files:**

| File | Lines at `699d22be9` → now | Change |
|---|---|---|
| `crates/storage/opendal/src/utils/wire_path.rs` | new → 293 | `HttpBackend`, `reject_dot_segments`, `checked_relative_path`; 6 unit tests |
| `crates/storage/opendal/src/utils/wire_test_support.rs` | new → 600 | test-only: request recorder, local wire listener, the per-method runner, the differential |
| `crates/storage/opendal/src/utils/wire_path_tests.rs` | new → 442 | S3, GCS and OSS tests (15) |
| `crates/storage/opendal/src/azdls/wire_path_tests.rs` | new → 167 | Azure tests (4) |
| `crates/storage/opendal/src/utils.rs` | 158 → 199 | module declarations and re-exports, behind backend features |
| `crates/storage/opendal/src/azdls.rs` | 958 → 966 | `azdls_resolve` calls the check; declares the test module |
| `crates/storage/opendal/src/s3.rs` | 408 → 411 | `s3_relative_path` returns `Result<Option<&str>>` and checks; its 4 tests add `.expect` |
| `crates/storage/opendal/src/gcs.rs` | 134 → 138 | new `gcs_relative_path` |
| `crates/storage/opendal/src/oss.rs` | 91 → 95 | new `oss_relative_path` |
| `crates/storage/opendal/src/lib.rs` | 1934 → 1932 | `create_operator` calls the three helpers with `?` |
| `scripts/check_rust_file_size.py` | | `lib.rs` ceiling 1934 → 1932, because the file shrank |
| `docs/parity/GAP_MATRIX.md`, this ledger | | dated R131 sentence; this record |

No `Cargo.toml`, `Cargo.lock` or `deny.toml` change. `url`, `opendal`, `http` (dev) and `reqwest` were
already dependencies. `crates/storage/` has no `map.md`. The new code has no comments; the doc comments
in the diff are unchanged lines.

## 1. Defect

- The fork takes the object key from the location text. For Azure it is the raw text after the
  authority (AZDLS-RELATIVE-PATH-1). For S3, GCS and OSS it is the raw text after `<scheme>://<bucket>/`
  (`utils.rs` `scheme_relative_path`). So a key can hold `.` and `..` segments.
- OpenDAL 0.55 builds the request URI. `Operator` runs `normalize_path` first (`raw/path.rs:97`): trim
  whitespace, strip leading `/`, drop empty segments. It does not touch `.` or `..`.
- `percent_encode_path` (`raw/http_util/uri.rs:36-55`) encodes every byte except `A-Z a-z 0-9` and
  `/ - _ . ! ~ * ' ( )`. So `%`, `\`, tab, CR, LF and `?` in a key are encoded, and `.` is not.
- OpenDAL signs that URI (reqsign), then `impl HttpFetch for reqwest::Client` runs
  `reqwest::Url::from_str(&uri.to_string())` (`raw/http_util/client.rs:164`). `url` 2.5.9 resolves dot
  segments in a special-scheme path (`parser.rs`, the `".." | "%2e%2e" | …` and `"." | "%2e" | "%2E"`
  arms). reqwest sends `url.path()`.
- The container or bucket goes into the path raw on three backends:
  - Azure: `{endpoint}/{filesystem}/{key}` (`services/azdls/core.rs`), filesystem = `url.username()`.
  - S3 path style: `{endpoint}/{bucket}/{key}` (`services/s3/backend.rs:533`), bucket = `url.host_str()`.
    The fork's default is path style (`S3Config::enable_virtual_host_style` is false unless
    `s3.path-style-access=false`).
  - GCS: `/storage/v1/b/{bucket}/o/…` and `/upload/storage/v1/b/{bucket}/o` (`services/gcs/core.rs`).
  - OSS puts the bucket in the host (`services/oss/backend.rs` `parse_endpoint`, virtual addressing; the
    fork never sets OpenDAL's path addressing). S3 virtual host style does the same.

Impact: the request goes to a path the location does not name. A check that trusts a location prefix can
be bypassed into another container, bucket or prefix. The previous Critic showed it over TLS
(`unit10-critic/logs/tls-dotdot.*`): `abfs://myfs@…/../otherfs/a.parquet` sent `HEAD /otherfs/a.parquet`.

## 2. Differential findings per backend

### 2.1 The harness

The observable is OpenDAL's `HttpFetch`. A recorder takes the `http::Request` OpenDAL built and signed,
records `uri.path()` ("built"), and returns a permanent `NotFound`, so `RetryLayer` does not retry. The
"sent" path is `url::Url::parse(uri.to_string()).path()`, the same parse reqwest runs. The recorder is
layered on the operator that the production `create_operator` caches, so the cache, the retry and
concurrency layers, the OpenDAL service and reqsign are production code. Each location runs every
`Storage` method: `exists`, `metadata`, `read`, `reader` + `read(0..1)`, `write`, `write_new`, `writer`
with two small writes, `writer` with three 6 MiB writes (this crosses OpenDAL's 5 MiB multipart threshold
on S3 and GCS and 100 KiB on OSS), `delete`, `delete_prefix`, `list`.

**Scratch exploration (old code, `699d22be9` production).** `unit12/scripts/wire_explore.rs` (scratch
only, never committed) ran 34 segment tokens: `a . .. ... %2e %2E .%2e %2e. %2e%2e %2E%2E .%2E %2E.
a..b .hidden x. \ ..\ \.. " .." ".. " <TAB> %5c %2f ? # "a b" .<TAB>. % %2 %2e%2 ..%2f %2e%2e%2f
<TAB>.. ..<TAB>`. Keys are each token and each pair `t1/t2`, each as `k`, `k/` and `a/k/b` (3570 keys).
Containers are the 34 tokens plus two plain names (36). Backends: azdls (shared key), S3 path style,
S3 virtual host, GCS (no auth), OSS. Output: `unit12/explore/old3.tsv` (215 678 rows).

No request changed its host or its query. Only paths changed.

### 2.2 Keys

| Backend | Keys whose path changed (of 3570) | Methods that sent a changed path |
|---|---|---|
| azdls | 468 | all that put the key in the path: `exists`, `metadata`, `read`, `reader`, `write`, `write_new`, `writer`, `delete`, `delete_prefix` (`list` puts it in `directory=`) |
| S3 path style | 596 | the same, plus `writer` multipart (`POST …?uploads`); `delete` also for `k/` keys |
| S3 virtual host | 596 | the same |
| OSS | 596 | the same |
| GCS | 392 | `exists`, `metadata`, `read`, `reader`, `delete` only for `.` and `..` (the JSON API encodes `/` in the object name); `writer` multipart for any segment, because `GcsWriter::initiate_part` uses the generic `percent_encode_path`, which keeps `/`, in the XML API path `/{bucket}/{key}?uploads` |

The rule that predicts every row, checked by `unit12/scripts/model.py` over all 3570 keys with 0
mismatches: take the key as OpenDAL normalizes it. The path changes when one `/`-separated segment is
exactly `.` or `..`. On GCS, a key that ends with `/` never changes: `writer` refuses a directory path
before any request, and every other GCS request encodes `/`.

What does **not** change a key's path, on any backend:
- `%2e`, `%2E`, `.%2e`, `%2e.`, `%2e%2e` in a key: OpenDAL encodes `%` as `%25`, so the URL holds
  `%252e`, which is not a dot segment.
- `\`: OpenDAL encodes it as `%5C`. The `url` crate turns only a raw `\` into `/`.
- Tab, CR, LF inside a key: OpenDAL encodes them. At the ends of a key, `normalize_path` trims them, so
  `a/..<TAB>` becomes `a/..`, which does change. The rule therefore runs on the normalized key.
- `a..b`, `...`, `.hidden`, `x.`, ` ..`, `.. ` as inner segments.

### 2.3 Containers and buckets

| Backend | Containers whose path changed (of 36) | Which |
|---|---|---|
| azdls | 13 | `.`, `..`, `%2e`, `%2E`, `.%2e`, `.%2E`, `%2e.`, `%2E.`, `%2e%2e`, `%2E%2E`, and `..<TAB>`, `.<TAB>.`, `<TAB>..` (the `url` parser removes the tab before the fork reads the user name) |
| S3 path style | 10 | the ten `.`/`%2e` forms (a host with a tab fails the fork's bucket match) |
| GCS | 10 | the same ten |
| S3 virtual host | 0 | OpenDAL refuses a bucket that holds `.` (`is_bucket_valid`); `%2e` forms fail to parse as a host, so no request is sent |
| OSS | 0 | the bucket is in the host; `..` gives host `...oss-cn-hangzhou.aliyuncs.com`, unchanged by `url` |

`url` matches the dot forms with `%2e` and `%2E` only (the parser lists each case). In a container the
percent forms do change the path, because OpenDAL inserts the container raw.

### 2.4 The reject set

- **Key, every HTTP backend:** after `opendal::raw::normalize_path`, a `/`-separated segment is exactly
  `.` or `..`. **GCS only:** a normalized key that ends with `/` is exempt.
- **Container or bucket, on Azure, S3 and GCS:** it equals `.`, `%2e`, `..`, `.%2e`, `%2e.` or `%2e%2e`,
  ASCII case ignored. OSS is exempt.
- Exact against §2.2 and §2.3 with one exception: on S3 virtual host the four `%2e` bucket forms are
  rejected although they send no request on the old code. The S3 check does not depend on the
  addressing style. The old code sent nothing for any of the rejected virtual-host buckets
  (`test_s3_virtual_host_dot_segment_buckets_send_no_request_without_the_check`), so no request that
  worked before is lost.

Scratch check of exactness on the fixed code: the same exploration on the fixed tree
(`unit12/explore/new3.tsv`) against the old one (`unit12/explore/compare-old3-new3.txt`). Every location
whose path changed on old is rejected now (azdls 468 + 13, S3 path 596 + 10, S3 virtual 596, GCS 392 +
10, OSS 596). Every other location is still accepted, except the four S3 virtual-host buckets above. No
request on the fixed tree changes its path.

## 3. Signing analysis

What reaches the wire is proven by the four wire tests (§6.1): real reqwest, plain HTTP to a local
listener, through the production `Storage` path. What a server does with the signature is reasoned from
the signing code; no real service was called.

| Backend and credential | What is signed | Old code, path that reached the wire | Outcome at a real server (reasoned) |
|---|---|---|---|
| S3, SigV4 (keys, session, web identity) | reqsign `aws/v4.rs` `canonical_request_string`: `ctx.path` (the built path, percent-decoded and re-encoded; no dot removal) | `HEAD /otherbucket/key.parquet` for `s3://bucket/../otherbucket/key.parquet` | S3 computes the canonical URI from the received path, so the signature does not match: 403. Fails safe. |
| S3, anonymous (`s3.allow-anonymous`) | nothing | same | **escapes** to `otherbucket` where it is readable |
| Azure, shared key | reqsign `azure/storage/signer.rs` `canonicalize_resource`: `/{account}{ctx.path}`, raw | `HEAD /otherfs/a.parquet?action=getStatus` | signature mismatch: 403. Fails safe. |
| Azure, service or user-delegation SAS (container scope) | the SAS `sig` covers the container `myfs` | same | 403 (outside the SAS scope). Fails safe. |
| Azure, account SAS | the SAS covers services, resource types and permissions, not a container | same | **escapes** to `otherfs` |
| Azure, bearer token (client secret, workload identity) | no path in the token | same | **escapes** wherever RBAC allows |
| GCS, bearer token or no auth | no path in the token | `POST /otherbucket/key.parquet?uploads` for `gs://bucket/../otherbucket/key.parquet` (multipart write) | **escapes**: the multipart upload starts in `otherbucket` wherever IAM allows. The parts then go to the encoded path in `bucket` with that upload id, so the write as a whole fails. |
| OSS, signed | reqsign `aliyun/oss.rs` `canonicalize_resource`: `/{bucket}/{decoded ctx.path}` | `HEAD /secret/key.parquet` for `oss://bucket/warehouse/../secret/key.parquet` | 403. Fails safe. The bucket cannot change (host). |

The Critic's earlier TLS probe also showed the signed-one-path, sent-another case for a `/./` path with a
shared key (`unit10-critic/logs/tls-sk.*`).

## 4. Java oracle

### 4.1 Artifacts

Downloaded from Maven Central into `unit12/jars-dl/` and `unit12/jars-hadoop/` (new directories). The
local sha1 of each equals the published `.sha1`. Decoder: `javap` only (JDK 11.0.33). Nothing was run.

| Artifact | URL | sha256 |
|---|---|---|
| `iceberg-aws-1.10.0.jar` | `https://repo1.maven.org/maven2/org/apache/iceberg/iceberg-aws/1.10.0/iceberg-aws-1.10.0.jar` | `fe9b8980fb79f6a89e94c6c8f61453f723403fdf00a9813e92d4a5954587c22a` |
| `iceberg-aws-bundle-1.10.0.jar` | `https://repo1.maven.org/maven2/org/apache/iceberg/iceberg-aws-bundle/1.10.0/iceberg-aws-bundle-1.10.0.jar` | `172370cfc32a5f1ae5399b210e86fc04a366dc29a112d97ac8ffc74df7525596` |
| `azure-core-http-netty-1.15.13.jar` | `https://repo1.maven.org/maven2/com/azure/azure-core-http-netty/1.15.13/azure-core-http-netty-1.15.13.jar` | `0020541e76bc203514eeb1c66c37a8c05b3066e27c2606f08e2db85b7a70ec19` |
| `reactor-netty-http-1.0.48.jar` | `https://repo1.maven.org/maven2/io/projectreactor/netty/reactor-netty-http/1.0.48/reactor-netty-http-1.0.48.jar` | `dcc612f4f98978815a293b3941ac286583eb7476129cabf0dbc24c660f74575e` |
| `hadoop-common-3.4.1.jar` | `https://repo1.maven.org/maven2/org/apache/hadoop/hadoop-common/3.4.1/hadoop-common-3.4.1.jar` | `85ab34eb0efc42651290991473341fc77491de2e0cfa7f2d02d20c57abed3aeb` |

Also used, from earlier units: `iceberg-azure-1.10.0.jar`, `iceberg-core-1.10.0.jar` (sha256
`54091489dbdcb31b5a4514372abfc908a7b0be69f76e785f1e82279be4fbd6cc`), and the Azure SDK jars of
STORAGE-ERROR-URL-REDACT-1 §2.1. Versions: azure-core-http-netty 1.15.13 is the BOM 1.2.37 pin, and its
pom pins reactor-netty-http 1.0.48. The bundle's `pom.properties` give AWS SDK v2 2.33.0 and httpclient
4.5.13. A sub-agent ran most of the decode; dumps are in `unit12/javap-decode/`. The Actor re-read the
`UrlEscapers`, `ApacheUtils.disableNormalizeUri`, `ApacheHttpRequestFactory`, `S3URI` and
`DefaultS3AuthSchemeProvider` dumps.

### 4.2 Azure

- `ADLSFileIO` passes `ADLSLocation.path()` unchanged to `getFileClient` (offset 18), to
  `ListPathsOptions.setPath` in `listPrefix` (19-22), and to `deleteDirectoryWithResponse` in
  `deletePrefix` (15-24).
- The datalake and blob clients store the raw name (`DataLakePathAsyncClient.<init>` `putfield pathName`,
  `BlobAsyncClientBase.<init>` 97-100). The REST interfaces declare `@PathParam("path")` and
  `@PathParam("blob")` without `encoded`.
- azure-core `SwaggerMethodParser.applySubstitutions` (114-127) applies `UrlEscapers.PATH_ESCAPER`, a
  `PercentEscaper("-._~!$&'()*+,;=:@", false)`. So `.` stays and **`/` becomes `%2F`**. The key
  `../otherfs/a.parquet` goes out as one segment, `/myfs/..%2Fotherfs%2Fa.parquet`.
- `UrlBuilder` and `java.net.URL` do not resolve dot segments for absolute URLs (JDK 11
  `URLStreamHandler.parseURL` resolves only relative specs, 918-920). azure-core-http-netty passes
  `URL.toString()` to reactor-netty (`attemptAsync` 15-21). reactor-netty 1.0.48 `UriEndpointFactory`
  only strips `#` and writes the stored path as the request line (`requestWithBody` 21-29); no
  `URI.normalize` in the client classes. The netty encoder was decoded from the 4.1.124 copy in the AWS
  bundle, not from the netty jar Azure runs with.
- Shared key signs `"/" + account + URL.getPath()`, the same percent-encoded path.

So Java sends an Azure key with a dot segment literally, inside one encoded segment, and it never leaves
the container. A literal dot segment reaches Java's wire only when the whole key is `.` or `..`, or the
container is. What Azure does with those is not decodable.

### 4.3 S3

- `S3URI(String, Map)` takes the text after the bucket (`split("/", 2)`, 58-61), cuts it at the first
  `?` (118-125) and then `#` (130-137), and stores it (143). No other change.
- `S3InputStream`, `BaseS3File`, `S3OutputStream` and `S3FileIO.deleteFile`/`deleteFiles`/`listPrefix`
  pass the key to the SDK request builders unchanged.
- The default client is Apache (`HttpClientProperties.CLIENT_TYPE_DEFAULT = "apache"`).
- SDK 2.33.0 marshals `Key` with `GreedyLeadingSlashPathMarshaller`: `SdkHttpUtils.urlEncodeIgnoreSlashes`
  leaves `.` and keeps `/`. No interceptor in the bundle encodes, rejects or resolves dot segments (byte
  grep for `/../`, `/./`, `%2e`).
- `ApacheHttpRequestFactory.addRequestConfig` (61) calls `ApacheUtils.disableNormalizeUri`, which calls
  `RequestConfig.Builder.setNormalizeUri(false)` (19-24). httpclient 4.5.13 removes dot segments only
  on redirects.
- `DefaultS3AuthSchemeProvider` sets `AwsV4HttpSigner.NORMALIZE_PATH` to false (121-128, 173-180), so
  SigV4 signs the literal path.

So Java S3FileIO sends `/bucket/a/../b.parquet` literally and signs it. S3 keys are flat strings, so
Java can read and write the literal key `a/../b.parquet`. Not decoded: the UrlConnection client (not in
the bundle) and S3's server side.

### 4.4 GCS

Not decoded. No GCS jar was downloaded.

### 4.5 Local files

`ResolvingFileIO.<clinit>` (iceberg-core 1.10.0, 8-41) maps `s3`/`s3a`/`s3n`, `gs`, `abfs`/`abfss` to the
cloud FileIOs; every other scheme, `file` included, falls back to `HadoopFileIO`. hadoop-common 3.4.1
`Path(String)` ends in `initialize` (185), which builds `new URI(…).normalize()` (`initialize` 1-21). So
Java resolves `.` and `..` of a local path lexically, before the file system sees it.

### 4.6 The departure

Java sends dot-segment keys literally on S3, and on Azure inside one encoded segment. The fork cannot.
OpenDAL keeps `/` in every key path, and reqwest resolves every dot segment of an http(s) path, even
percent-encoded ones; neither can be turned off from the fork. Sending such a key would read, write or
delete a different object. So the fork rejects it. This is a deliberate divergence, named in R131: a
table whose files have such keys works in Java and fails `DataInvalid` in the fork.

## 5. Design

- **One rule, one module.** `utils/wire_path.rs` `reject_dot_segments(backend, location, bucket,
  relative_path)` applies §2.4. `HttpBackend` (`Azdls`, `S3`, `Gcs`, `Oss`, each behind its feature)
  carries the two facts that differ: whether the bucket is in the path, and whether a directory key is.
  The key segments come from `opendal::raw::normalize_path`, the function every `Operator` method runs.
- **One choke point per backend, on the resolve path.** Every `Storage` method calls
  `OpenDalStorage::create_operator` first (`storage_impl.rs`), and `create_operator` resolves the location
  before it touches the operator cache:
  - Azure: `azdls_resolve`, after `raw_path_after_authority`, with `path.filesystem`.
  - S3: `s3_relative_path`, now `Result<Option<&str>>`, through `checked_relative_path`.
  - GCS, OSS: new `gcs_relative_path`, `oss_relative_path`, the same way.
  So a rejected location builds no operator and sends no request. `new_input` and `new_output` only wrap
  the location; their reads and writes go through the same methods.
- **No normalization.** The key extraction of AZDLS-RELATIVE-PATH-1 is unchanged. The check only reads
  the key.
- **The error.** `DataInvalid`, message `Location <location> has the dot segment "<segment>" in its
  request path. The HTTP client resolves dot segments, so the request goes to a different path.` The
  location is escaped (`escape_debug`) and then passed through `redact_url_query_values`, so a control
  character cannot split the message and a user-info password or a query value never shows.
- `fs` and `memory` are unchanged (§9).

## 6. Evidence

### 6.1 Tests

Population: `cargo test -p iceberg-storage-opendal --all-features --lib`, **149** (124 at `699d22be9`
plus 25 new).

| Test | Risk pinned |
|---|---|
| `azdls/wire_path_tests.rs` `test_azdls_dot_segment_key_is_rejected_before_it_reaches_another_container` | wire: `abfs://myfs@…/../otherfs/a.parquet` through `metadata`; the local listener must see 0 requests; the error is the dot rejection naming the location |
| `wire_path_tests.rs` `s3::test_s3_path_style_dot_segment_key_is_rejected_before_it_reaches_another_bucket` | wire: `s3://bucket/../otherbucket/key.parquet`, endpoint `http://127.0.0.1:<port>`, path style |
| `wire_path_tests.rs` `gcs::test_gcs_dot_segment_key_is_rejected_before_a_multipart_upload_reaches_another_bucket` | wire: `gs://bucket/../otherbucket/key.parquet`, three 6 MiB writes |
| `wire_path_tests.rs` `oss::test_oss_dot_segment_key_is_rejected_before_it_leaves_its_prefix` | wire: `oss://bucket/warehouse/../secret/key.parquet` |
| `…_every_storage_method_rejects_dot_segments_before_any_request` (azdls 8 locations, S3 6 locations × both styles, GCS 5, OSS 3) | every `Storage` method returns the dot rejection, with the exact message prefix, and the recorder sees 0 requests; covers key `.`/`..`, a trailing-space key, a directory key, and `%2e%2e`, `.`, `..<TAB>` containers |
| `…_generated_keys_are_rejected_exactly_when_the_path_changes` (azdls, S3 path, S3 virtual, GCS, OSS) | the differential: 19 tokens (`a . .. ... %2e %2E%2e .%2e a..b .hidden x. \ ..\ \.. " .." ".. " <TAB> ? # ..<NBSP>`), each token and each pair `t1/t2`, each as `k`, `k/` and `a/k/b.parquet`: 1140 keys; for each, either every method is rejected with 0 requests, or every request is sent with its built path byte for byte; a rejected key must change a path when replayed on the unchecked operator; an accepted key must send at least one request; some but not all keys are rejected |
| `…_generated_buckets_are_rejected_exactly_when_the_path_changes` (azdls, S3 path, GCS) | the same over 17 container tokens; the unchecked operator comes from the backend builder; at least one accepted container sends a request |
| `oss::test_oss_generated_buckets_are_never_rejected_because_the_bucket_is_in_the_host` | no OSS bucket token is rejected, and accepted ones send their path unchanged |
| `s3::test_s3_virtual_host_dot_segment_buckets_send_no_request_without_the_check` | the exact list of rejected virtual-host buckets, and that the unchecked operator sends no request for any of them |
| `gcs::test_gcs_directory_location_with_a_dot_segment_is_listed_unchanged` | `gs://bucket/warehouse/../` is accepted and lists with `prefix=warehouse%2F..%2F` at `/storage/v1/b/bucket/o` |
| `wire_path.rs` 6 unit tests | file keys and directory keys per backend, the negative controls `a..b`, `.hidden`, `x.`, `...`, `v1.2/part-0.parquet`, `a/ ../b`, `a/.. /b`, `a/%2e%2e/b`, `%2E/b`, `a\..\b`, `""`, `/`; trailing space and NBSP trimmed; bucket forms in both cases; bucket names `...`, `a..b`, `%2e%2`, `%2e%2e%2f`, `my.bucket`; the message redacts `user:PasswordSecret@` and `?sig=` and escapes LF |

The listener (`wire_test_support.rs` `WireListener`) is a `std::net::TcpListener` thread. It records each
request line and answers `404`. The test client is `reqwest` with `.no_proxy()` and, for Azure and OSS,
`.resolve(<host>, <listener>)`; it replaces the client of the cached production operator, as #394 and
#396 did. Azure uses a configured endpoint `http://myaccount.dfs.core.windows.net`, so the request is
plain HTTP; the path the fork builds does not depend on the endpoint.

### 6.2 Red on old

- `unit12/scripts/make_oldtree.py` extracts `git archive 699d22be9` to `unit12/oldtree`, copies the three
  new test files, and adds their `mod` lines to `utils.rs` and `azdls.rs`. It asserts that those two files
  gain only those lines, that `lib.rs`, `s3.rs`, `gcs.rs`, `oss.rs`, `storage_impl.rs` and
  `azdls/properties.rs` equal `699d22be9`, and that `wire_path.rs` is absent. The 6 `wire_path.rs` unit
  tests need the new module, so they do not run there.
- Built in its own target directory (`unit12/tgt-old`); the log shows
  `Compiling iceberg-storage-opendal v0.9.1 (…/unit12/oldtree/crates/storage/opendal)`.

Population **143** (124 tests of `699d22be9` plus the 19 new tests that compile there). Result: **17 red
out of 143** (`unit12/old-red.log`). The two new tests that stay green on old are green by design:
`gcs::test_gcs_directory_location_with_a_dot_segment_is_listed_unchanged` (the old code also accepts that
location) and `oss::test_oss_generated_buckets_are_never_rejected_because_the_bucket_is_in_the_host`
(the old code rejects nothing).

The four wire tests (real reqwest, plain HTTP, the request line the listener received):

```
test_azdls_dot_segment_key_is_rejected_before_it_reaches_another_container … panicked at crates/storage/opendal/src/azdls/wire_path_tests.rs:87:5:
the request for abfs://myfs@myaccount.dfs.core.windows.net/../otherfs/a.parquet left container `myfs`: ["HEAD /otherfs/a.parquet?action=getStatus HTTP/1.1"]

test_s3_path_style_dot_segment_key_is_rejected_before_it_reaches_another_bucket … panicked at crates/storage/opendal/src/utils/wire_path_tests.rs:97:9:
the request for s3://bucket/../otherbucket/key.parquet left bucket `bucket`: ["HEAD /otherbucket/key.parquet HTTP/1.1"]

test_gcs_dot_segment_key_is_rejected_before_a_multipart_upload_reaches_another_bucket … panicked at crates/storage/opendal/src/utils/wire_path_tests.rs:260:9:
the upload for gs://bucket/../otherbucket/key.parquet left bucket `bucket`: ["POST /otherbucket/key.parquet?uploads HTTP/1.1"]

test_oss_dot_segment_key_is_rejected_before_it_leaves_its_prefix … panicked at crates/storage/opendal/src/utils/wire_path_tests.rs:391:9:
the request for oss://bucket/warehouse/../secret/key.parquet left prefix `warehouse/`: ["HEAD /secret/key.parquet HTTP/1.1"]
```

The per-method tests fail at their first method, for example:

```
test_s3_every_storage_method_rejects_dot_segments_before_any_request … panicked at crates/storage/opendal/src/utils/wire_test_support.rs:494:9:
Exists sent a request for "s3://bucket/../otherbucket/key.parquet": HEAD https://s3.us-east-1.amazonaws.com/bucket/../otherbucket/key.parquet built "/bucket/../otherbucket/key.parquet" sent "/otherbucket/key.parquet"
```

The GCS per-method test fails because `exists` sends a request at all; that request keeps its path
(`/storage/v1/b/bucket/o/..%2Fotherbucket%2Fkey.parquet`), as §2.2 says.

The differential tests on old (`wire_test_support.rs:371:5`): keys, of 1140 each, azdls 1724 changed
requests, S3 path style 1868, S3 virtual host 1868, OSS 1868, GCS 242; containers, of 17 each, azdls 81,
S3 path style 88, GCS 88. `test_s3_virtual_host_dot_segment_buckets_send_no_request_without_the_check`
fails with `left: []` against the eight expected bucket tokens.

### 6.3 Green on the fix

- `cargo test -p iceberg-storage-opendal --all-features --lib`: **149 passed** (124 + 25), about 7 s
  (the retry tests of STORAGE-ERROR-URL-REDACT-1 set the floor).
- `--no-default-features --features opendal-azdls`: **90 passed** (80 + 10: 6 unit tests with the Azure
  backend only, 4 Azure tests).
- `--no-default-features --features opendal-s3`: **58 passed** (46 + 12: 6 unit tests, 6 S3 tests).

## 7. Mutants

Harness: `unit12/scripts/mutate.py`, mutants in `unit12/scripts/mutants.py`, logs in `unit12/mutlogs/`.
It runs on a copy of the worktree (`unit12/newtree`) in `unit12/tgt-old`, one mutant at a time:

- Each edit is an exact text anchor. The harness stops when an anchor does not match exactly once.
- Before and after each mutant it copies the pristine file from the worktree with a new mtime and checks
  the md5.
- Each run must print `Compiling iceberg-storage-opendal v0.9.1 (…/unit12/newtree/crates/storage/opendal)`.
- After all mutants, a restore run gave **149 passed, 0 failed**, with that `Compiling` line.

Population: the full `--all-features --lib` suite, **149**. "every_method" is the per-method test,
"keys" and "buckets" the differentials, "wire" the local-listener test, "unit" the `wire_path.rs` tests.

| Mutant | Result | Red tests |
|---|---|---|
| M1 the check removed (`reject_dot_segments` returns `Ok`) | 21 red out of 149 | every new test that expects a rejection, all four backends |
| M2 `..` rejected but not `.` (key and bucket lists) | 16 red out of 149 | every_method ×4, keys ×5, buckets (azdls, S3, GCS), S3 virtual-host buckets, unit ×3 |
| M2a `.` dropped from the key list only | 11 red out of 149 | every_method ×4, keys ×5, unit ×2 |
| M2b `.` and `%2e` dropped from the bucket list only | 8 red out of 149 | every_method (azdls, S3, GCS), buckets ×3, S3 virtual-host buckets, unit ×1 |
| M3 percent-encoded forms not rejected (bucket list `.`, `..` only) | 8 red out of 149 | every_method (azdls, S3, GCS), buckets ×3, S3 virtual-host buckets, unit ×1 |
| M4 `\` treated as a segment separator in the key | 6 red out of 149 | keys ×5, unit `…not_dot_segments_are_accepted` |
| M5 the check applied to `read` only (M1 plus a `read`-only dot check in `storage_impl.rs`) | 22 red out of 149 | M1's 21, plus `oss…buckets_are_never_rejected` (the `read` check rejects `oss://../…`) |
| M6a Azure skipped (`azdls_resolve` drops the error) | 4 red out of 149 | the four Azure tests |
| M6b S3 skipped | 6 red out of 149 | the six S3 tests |
| M6c GCS skipped | 4 red out of 149 | GCS wire, every_method, keys, buckets |
| M6d OSS skipped | 3 red out of 149 | OSS wire, every_method, keys |
| M7 a non-segment dot rejected (`segment.contains("..")` added) | 6 red out of 149 | keys ×5, unit `…not_dot_segments_are_accepted` |
| M8 GCS directory keys checked too | 3 red out of 149 | GCS keys, GCS directory listing, unit directory test |
| M9 directory keys exempt on every backend | 8 red out of 149 | every_method (azdls, S3, OSS), keys (azdls, S3 ×2, OSS), unit directory test |
| M10 OSS bucket checked | 2 red out of 149 | `oss…buckets_are_never_rejected`, unit bucket test |
| M11 `normalize_path` not applied | 8 red out of 149 | every_method azdls (`a/.. `), keys ×5, unit ×2 |
| M12 bucket check removed | 8 red out of 149 | every_method (azdls, S3, GCS), buckets ×3, S3 virtual-host buckets, unit ×1 |
| M13 message not redacted | 1 red out of 149 | unit message test |
| M14 bucket match with case | 6 red out of 149 | buckets ×3, every_method GCS (`%2E`), S3 virtual-host buckets, unit ×1 |
| M15 message not escaped | 2 red out of 149 | every_method azdls (`..<TAB>` container), unit message test |

Full red lists: `unit12/mutants.out` and `unit12/mutlogs/results.json`.

- **M4 is the requested "`\` not rejected" mutant, inverted.** The differential shows `\` never changes a
  path (§2.2): OpenDAL encodes it in a key, and `url` encodes it in a user name and refuses it in a host.
  So the correct check does not reject `\`, and "`\` not rejected" is the shipped behaviour. M4 is the
  over-rejection, and the differential kills it on every backend.
- In a first run the key tokens had no `..\` or `\..`, and M4 was 1 red out of 149 (unit test only).
  The tokens were added; the table is the second run.

## 8. Gates

Each ran on the final worktree.

| Gate | Exit |
|---|---|
| `cargo test -p iceberg-storage-opendal --all-features --lib` | 0 (149 passed) |
| `cargo test -p iceberg-storage-opendal --no-default-features --features opendal-azdls --lib` | 0 (90 passed; 2 warnings, both in untouched code: `storage_impl.rs:206` unused `use super::*`, `utils.rs` unused `is_truthy`) |
| `cargo test -p iceberg-storage-opendal --no-default-features --features opendal-s3 --lib` | 0 (58 passed; 1 warning, `storage_impl.rs:206`, untouched) |
| `make check` | 0 (`rust-file-size: 731 files clean`, matrix anchors sound, no comment block over 6 lines) |
| `make check-matrix-anchors` | 0 |
| `typos` | 0 |
| `cargo deny check` | 0 (`advisories ok, bans ok, licenses ok, sources ok`) |
| `cargo check --workspace --no-default-features` | 0, no warnings |
| `git diff --check` | 0 |

Every cargo command ran under `taskset -c 16-31` with `-j8` (`CARGO_BUILD_JOBS=8` for `make`) and
`CARGO_CACHE_AUTO_CLEAN_FREQUENCY=never`. The worktree used its own `target/`; the old tree and the
mutants used `unit12/tgt-old`. The crate's Docker integration targets were not run.

## 9. fs and memory

- **memory.** OpenDAL's memory service keys a `BTreeMap` by the normalized path string
  (`services/memory/core.rs:34`, `backend.rs:112`). Nothing resolves `..`. Scratch probe
  (`unit12/explore/local.txt`): after a write to `memory:/a/../b`, `exists("memory:/a/../b")` is true,
  `exists("memory:/b")` is false, and `list("memory:/a/")` returns `memory:/a/../b`. No rewrite, no
  escape. Unchanged.
- **fs.** The fork's fs operator has root `/` (`fs.rs`), and OpenDAL joins the key to it
  (`services/fs/core.rs` `root.join`). No URL and no signature are involved; the OS resolves `..` when it
  opens the path. Scratch probe: a write to `file://<dir>/warehouse/../outside.txt` created
  `<dir>/warehouse/` and wrote `<dir>/outside.txt`; `exists("file://<dir>/nodir/../outside.txt")` is false
  because `nodir` does not exist (the OS resolves physically). Java resolves the same location lexically
  before the file system (§4.5), so it also reaches `outside.txt`. The root is `/`, so the operator has no
  boundary to escape. A check that trusts a `file:` prefix is bypassed in Java and in the fork alike.
  Unchanged; see §11 for the physical-versus-lexical difference.

## 10. Behaviour changes

- On `abfs`, `abfss`, `wasb`, `wasbs`, `s3`, `s3a`, `s3n`, `gs` and `oss`, a location is now `DataInvalid`,
  for every `Storage` method and before any request, when:
  - its object key, as OpenDAL normalizes it, has a `.` or `..` segment (on GCS only when the key does
    not end with `/`); or
  - on Azure, S3 and GCS, its container or bucket is `.`, `..` or a `%2e` form.
  Before, these went to a different path, failed safe at the server, or (S3 virtual host) sent nothing.
- `exists` on such a location now returns that error, not `Ok(false)`.
- A table whose file keys hold such segments, written by Java on S3 or Azure, cannot be read or cleaned
  up through the fork (§4.6).
- `s3_relative_path` returns `Result<Option<&str>>` (crate-private).
- Not changed: `fs`, `memory`, Azure key extraction, error kinds of other failures, request paths of
  every accepted location (§2.4).

## 11. Found, not fixed

- **Listing entries are not checked.** `list` stats an incomplete entry with the path the server listed
  (`lib.rs` `stat_incomplete_list_entries`), and OpenDAL `remove_all` deletes the listed paths
  (`delete_try_stream`). A listed key with a `..` segment (a literal S3 key such as `warehouse/../x`
  that Java or another tool wrote) is sent with a changed path. OpenDAL's S3, OSS and GCS deleters
  batch several keys in one request body, but `BatchDeleter::flush` sends a batch of one with
  `delete_once`, which puts the key in the path (`raw/oio/delete/batch_delete.rs:84-93`); the Azure
  deleter is one-shot (`services/azdls/deleter.rs:37`). Read from source; not run. A fix would need a
  check on each listed path or an OpenDAL layer.
- **Java's GCS path is not decoded** (§4.4).
- **Java's UrlConnection S3 client is not decoded** (§4.3). Server handling of literal dot segments at
  S3 and Azure is not known.
- **fs resolves `..` physically, Java lexically.** `nodir/../outside.txt` does not exist in the fork when
  `nodir` is missing; Java's `Path.normalize` finds `outside.txt`. Symlinks differ the same way. The fork
  also creates `warehouse/` when it writes `warehouse/../outside.txt`.
- **The OpenDAL GCS multipart initiate uses the generic encoder** (keeps `/`), while the GCS JSON
  requests encode `/`. Only the dot-segment effect is handled here.
- **Azure `writer` with three 6 MiB writes fails `Unsupported` ("OneShotWriter doesn't support multiple
  write") before any request** in the differential run. Observed only through the recorder; not
  investigated.
- **Query bytes.** For a special scheme, `url` percent-encodes `'` in a query; OpenDAL leaves it raw in
  list prefixes. That changes bytes, not the path. Not measured.
- **Host rewrites.** None were seen in the exploration (§2.1). A `%`-form bucket under S3 virtual host or
  OSS fails before a request.
