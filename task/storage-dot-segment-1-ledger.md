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
`git diff 699d22be9..HEAD`. Round 1 is `a91477cbc`; round 2 (§12) is the commit after it.
**Matrix:** row R131 (FileIO), status unchanged (✅). The residue "dot segments escape the container"
(AZDLS-HTTPS-ENDPOINT-1) is fixed.
**Files:**

| File | Lines at `699d22be9` → round 1 → round 2 | Change |
|---|---|---|
| `crates/storage/opendal/src/utils/wire_path.rs` | new → 293 → 354 | `HttpBackend`, `reject_dot_segments`, `checked_relative_path`; round 2: `reject_listed_dot_segments`, `location_bucket`; 6 unit tests |
| `crates/storage/opendal/src/utils/wire_test_support.rs` | new → 600 → 749 | test-only: request recorder, local wire listener (round 2: canned listings), the per-method runner, the differential |
| `crates/storage/opendal/src/utils/wire_path_tests.rs` | new → 442 → 603 | S3, GCS and OSS tests (15 → 22) |
| `crates/storage/opendal/src/azdls/wire_path_tests.rs` | new → 167 → 219 | Azure tests (4 → 6) |
| `crates/storage/opendal/src/utils/redact.rs` | 614 → 614 → 758 | round 2: `redacted_location`; 4 unit tests |
| `crates/storage/opendal/src/storage_impl.rs` | 237 → 237 → 269 | round 2: `list` and `delete_prefix` check each listed path; `delete_prefix` lists and deletes itself |
| `crates/storage/opendal/src/utils.rs` | 158 → 199 → 219 | module declarations and re-exports, behind backend features |
| `crates/storage/opendal/src/azdls.rs` | 958 → 966 → 966 | `azdls_resolve` calls the check; declares the test module |
| `crates/storage/opendal/src/s3.rs` | 408 → 411 → 437 | `s3_relative_path` returns `Result<Option<&str>>` and checks; round 2: `s3_resolve` |
| `crates/storage/opendal/src/gcs.rs` | 134 → 138 → 152 | round 1 `gcs_relative_path`; round 2 `gcs_resolve` replaces it |
| `crates/storage/opendal/src/oss.rs` | 91 → 95 → 108 | round 1 `oss_relative_path`; round 2 `oss_resolve` replaces it |
| `crates/storage/opendal/src/lib.rs` | 1934 → 1932 → 1862 | round 2: the S3, GCS and OSS arms of `create_operator` call the resolvers |
| `scripts/check_rust_file_size.py` | | `lib.rs` ceiling 1934 → 1932 → 1862, because the file shrank |
| `docs/parity/GAP_MATRIX.md`, this ledger, `task/storage-error-url-redact-1-ledger.md` | | dated R131 sentence; this record; round 2 corrects §8 of the redaction ledger |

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

No request changed its host or its query for these tokens. Only paths changed. This covers only the
tokens above (round-2 Critic note): `url` lowercases a host, so under S3 virtual host and OSS a bucket
with an uppercase letter is sent lowercased. Host names compare without case, so that is not a
redirect.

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
- Exact against §2.2 and §2.3 with two exceptions:
  - On S3 virtual host every dot-segment bucket is rejected, though none sends a request without the
    check: OpenDAL refuses a bucket that holds `.`, and the `%2e` forms fail to parse as a host. The S3
    check does not depend on the addressing style. The exploration counted four such buckets that it
    could build (`%2e`, `%2E`, `%2e%2e`, `%2E%2E`); the committed test,
    `test_s3_virtual_host_dot_segment_buckets_send_no_request_without_the_check`, asserts the full list
    of eight bucket tokens (`.`, `..`, `%2e`, `%2E`, `.%2e`, `%2e.`, `%2e%2e`, `%2E%2e`) and that none
    sends a request without the check. So no request that worked before is lost.
  - Round 2 (Critic F5): on S3 path style and GCS, a bucket that holds a character `url` encodes in a
    path, such as `"`, `a"b`, `{` or `a{b}`, is sent percent-encoded (`/a%22b/…`,
    `u12c/out/buckets.tsv`). That changes bytes, not the resource: the server decodes it to the same
    name, and such names are not valid bucket names. These are not rejected.

Scratch check of exactness on the fixed code: the same exploration on the fixed tree
(`unit12/explore/new3.tsv`) against the old one (`unit12/explore/compare-old3-new3.txt`). Every location
whose path changed on old is rejected now (azdls 468 + 13, S3 path 596 + 10, S3 virtual 596, GCS 392 +
10, OSS 596). Every other location is still accepted, except the four S3 virtual-host buckets above. No
request on the fixed tree changes its path, except the percent-encoded bucket names above.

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
table whose files have such keys works in Java and fails `DataInvalid` in the fork. Java's GCS and OSS
behaviour is not decoded.

Round 2 (Critic F9): Java `S3URI` cuts the key at the first `?` and then `#`; the fork keeps both (older
than this unit). So `s3://b/a?/../c` is rejected here, where Java reads key `a`.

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
  request path. The HTTP client resolves dot segments, so the request goes to a different path.` Round 1
  escaped the location and passed it through `redact_url_query_values`. That leaked (round-2 Critic F2,
  §12.2); round 2 renders it with `redacted_location`.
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
- What those calls did before (corrected in round 2, Critic F3):
  - Azure, S3, OSS: requests that put the key in the path went to a different path, or failed safe at
    the server (§3).
  - **GCS:** `exists`, `metadata`, `read`, `reader`, `delete`, small writes and `list` of a key such as
    `a/../b` reached the right object, because the JSON API encodes `/`. Only the multipart upload
    changed path. Those calls now fail `DataInvalid`. This is a capability loss against the old fork,
    kept because the rule is per location (create_operator does not know the call).
  - `list` sent its prefix in the query, unchanged, on every backend. It is still rejected for such a
    location.
  - S3 virtual host: a dot-segment bucket sent nothing.
- Round 2: `list` now fails `DataInvalid` when a listed entry needs a `stat` and its path has a dot
  segment, and `delete_prefix` fails `DataInvalid` at the first listed path with one, before its delete
  (§12.1). Callers that list and then act on the result now abort on such a key:
  `maintenance/delete_orphan_files.rs:527` (`file_io.list`) and `maintenance/add_files.rs:284`
  (`discover_directory`). `delete_prefix` streams: paths it deleted before the bad one stay deleted.
- `exists` on such a location now returns that error, not `Ok(false)`.
- A table whose file keys hold such segments, written by Java on S3 or Azure, cannot be read or cleaned
  up through the fork (§4.6).
- `s3_relative_path` returns `Result<Option<&str>>` (crate-private).
- Not changed: `fs`, `memory`, Azure key extraction, error kinds of other failures, request paths of
  every accepted location (§2.4).

## 11. Found, not fixed

- **Listing entries** (fixed in round 2, §12.1). The round-1 text here said "read from source; not run".
  The Critic then showed it on the wire, and round 2 reproduces it red on `a91477cbc`.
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
  OSS fails before a request. `url` lowercases a host (§2.1).
- **The OSS bucket exemption depends on configuration** (round-2 Critic F10). It is safe only because
  `oss_config_parse` never sets OpenDAL's `addressing_style`. Path addressing would put the bucket in the
  path, and the exemption would become a hole.

## 12. Round 2 (Critic follow-ups)

The independent Critic converged on `a91477cbc` with no S1 or S2, and raised five S3 and five S4 items
(`u12c/`). The orchestrator ruled on each. Round 2 is a new commit on top of `a91477cbc`.

### 12.1 F1: listed paths

**Defect, on the wire (Critic, `u12c/logs/probe-list2.log`).** With S3 path style and a listed key
`warehouse/t/../../../otherbucket/victim.parquet`, `delete_prefix("s3://bucket/warehouse/t/")` sent
`DELETE /otherbucket/victim.parquet` and returned `Ok(())`; `list` with a size-0 entry sent
`HEAD /otherbucket/victim.parquet`; Azure with a shared key sent `DELETE /otherfs/victim.parquet`. The
location check never saw these paths: they come from the server's listing.

**Ruling.** No request may go out with a changed path, for any path, including a listed one.

**Mechanism: per-site checks.** Decided from these facts:
- In the fork's own code, only two places send a listed path: the `stat` fan-out of `list`
  (`storage_impl.rs` `list`, then `lib.rs` `stat_incomplete_list_entries`) and the deletes of
  `delete_prefix`. Round 1 used `Operator::remove_all`, whose list-and-delete runs inside OpenDAL. No
  other caller in the crate sends a server-provided path (`git grep` for `op.` calls in
  `storage_impl.rs` and `lib.rs`). **Corrected in round 3 (§13.1):** a third place is inside OpenDAL.
  Its emulated recursive listing lists each listed directory before the fork sees that entry.
- An OpenDAL layer would return an `opendal::Error`. `from_opendal_error` maps every OpenDAL error to
  `Unexpected`, so a layer could not fail `DataInvalid` without a marker in that conversion. A per-site
  check returns `DataInvalid` directly.

**What changed.**
- `wire_path.rs` `reject_listed_dot_segments(storage, listed_location, listed_path)` applies the key
  rule of §2.4 (`key_dot_segment`, the one rule definition) with the storage's `HttpBackend`. It does no
  bucket check: the bucket came from the location, which was checked. `fs` and `memory` return `Ok`.
- `list` calls it for each entry that needs a `stat`, before the `stat`. Entries with complete list
  metadata send no request and are returned unchecked.
- `delete_prefix` now does what `Operator::remove_all` did (`types/operator/operator.rs:1444-1466`):
  `stat` the prefix and delete it if it is a file, list recursively, delete each entry through one
  `Deleter`, then `close`. It checks each listed path before `Deleter::delete`.
  - It lists through `Access::list` on `normalize_path(prefix)` with `OpList::new().with_recursive(true)`.
    That is what `Operator::lister_with(..).recursive(true)` reaches through `Lister::create`. `Lister`
    is only a `futures::Stream`, and this crate has no `futures` dependency.
  - It deletes by path. `oio::Entry` exposes no version, and the listing asks for no versions, so the
    `Entry` that `remove_all` passed carried none either.
- **Streaming.** `delete_prefix` fails at the first listed path with a dot segment. `Deleter::delete`
  queues a path and flushes when the queue is full (`types/delete/deleter.rs:104-107`); `close` flushes
  the rest. So batches flushed before the bad path stay deleted, and paths still queued are dropped. A
  `delete_prefix` can delete part of the prefix before it aborts. Nothing is buffered beyond OpenDAL's
  queue.
- **GCS.** The same rule applies, as ruled. GCS `stat` and `delete` encode `/` (§2.2), so a listed GCS
  path such as `warehouse/../x` did not change on the wire. It is now rejected when `list` must `stat`
  it or `delete_prefix` deletes it. That is a capability loss; no GCS wire test, because no GCS request
  changed.

**Tests.** `WireListener::start_with` answers a list request with one entry. S3 and OSS get
ListObjectsV2 XML, Azure gets the ADLS JSON listing. Prefix `warehouse/t` lists
`warehouse/t/../../../other/victim.parquet` (size 0), and prefix `warehouse/u` lists
`warehouse/u/clean.parquet`. `check_listed_escape_is_rejected_before_it_reaches_the_wire` then:
- calls the method on `…/warehouse/t/` and asserts no request line holds `victim`;
- asserts the dot rejection, naming the listed location;
- calls the method on `…/warehouse/u/` and asserts the clean `DELETE` or `HEAD` line reached the listener
  (the positive control).

Tests: `s3::test_s3_delete_prefix_rejects_a_listed_key_before_it_deletes_in_another_bucket`,
`s3::test_s3_list_rejects_a_listed_key_before_its_stat_reaches_another_bucket`, the two `oss::` and the
two `azdls::` tests of the same shape.

### 12.2 F2 and F8: location text in error messages

**Defect (Critic, `u12c/logs/probe-redact.log`).** `redact_url_query_values` ends a URL at whitespace,
a control character, `"`, `<` or `>`. Round 1 escaped the location and then redacted it, so
`abfs://myfs:Pass"Secret1@…` showed `Pass\"Secret1`, and `?sig=Sig"Secret7` showed
`REDACTED"Secret7`. A space and `<` leaked the same way. Older code printed the raw location, password
included, in the S3, GCS and OSS resolve errors (`a91477cbc` `lib.rs:559`, `:592`, `:619`).

**`redact.rs` `redacted_location`** builds the text from parts, so no terminator matters:
- The scheme and `://` are kept.
- **Password.** When the text before the first `:` after `://` holds none of `@`, `/`, `?` and `#`, the
  text from that `:` to the **last** `@` becomes `REDACTED`. So a password with `/`, `?`, `#`, `@`, `"`,
  a space or a control character is removed whole. A location that also has `@` later is over-redacted
  (`s3://u:p@b/k@x` gives `s3://u:REDACTED@x`); that hides text and never shows a secret. Round 3
  (Critic G4) adds two malformed shapes that are over-redacted the same way:
  `s3://bucket:9000/a@b` gives `s3://bucket:REDACTED@b`, and `s3://[::1]/a@b/../c` gives
  `s3://[:REDACTED@b/../c`.
- **Fragment.** From the first `#`: `#REDACTED` (or `#` when empty).
- **Query.** From the first `?` before the fragment: each `&` pair goes through the same allowlist rule
  as the redactor (§3.3 of STORAGE-ERROR-URL-REDACT-1), so a name stays and a value is `REDACTED` unless
  the name is on Java's list. **Accepted exception (round 3, Critic G3):** the value of each of the 34
  names on Java's `UrlSanitizer` list is kept, whatever it holds. So `?sv=…` is kept, and
  `?prefix=https://u:SECRET@h/` keeps its value, password included. That is Java's rule.
- Every character that the redactor treats as a URL end is percent-encoded in what is kept, so the text
  holds no raw control character. This replaces `escape_debug` (a tab in a container now reads `%09`).

**Where it is used.** The dot-segment message; and every location rendered by the S3, GCS and OSS
resolve errors. The three ruled sites (`should be one of`, `should be under gs://`, `should be under
oss://`) and the parse and missing-bucket messages of the same arms printed the same raw location; all
now use the helper. To keep `lib.rs` under its ceiling, the S3, GCS and OSS arms moved into
`s3_resolve`, `gcs_resolve`, `oss_resolve` and `wire_path.rs` `location_bucket`. The message text is
unchanged except for the rendered location. `lib.rs` went from 1932 to 1862 lines, and the ceiling
followed. The moved S3 arm had two comments; they were not carried over (comments may not be added
here). The alias reason stays in the `s3_relative_path` doc comment.

**Not changed:** the Azure location errors in `azdls.rs` (`raw_path_after_authority`,
`AzureStoragePath::from_str`) still print the location raw or through `escape_debug` (§11).
**Corrected in round 3 (§13.2):** round 3 routes those Azure messages through `redacted_location`.
§11 never had an entry for them; the "(§11)" above is wrong.

**Tests.**
- `redact.rs`: `test_a_location_password_is_redacted_whatever_characters_it_holds` (`"`, space, `<`, `>`,
  tab, LF, `/`, `?`, `#`, `@`, `:`, `%2F`, NBSP); `…query_value_and_fragment_are_redacted_whatever_
  characters_they_hold` (`"`, space, `<`, `>`, tab, LF, `@`, NBSP, `)`, `,`, `:`);
  `…without_secrets_is_rendered_unchanged_except_for_encoded_terminators` (negative controls, including
  `s3://bucket/a:b@c/d.parquet` and a port with `@` in the path); `…user_without_password_is_kept…`.
- `s3::`, `gcs::`, `oss::test_…_location_errors_show_no_user_info_password_query_value_or_fragment`:
  each sends five locations through `create_operator` (password with `"`, with a space, `<` and `>`
  plus a query value and fragment with spaces, with `/`, plain, and a bucket-less location with a query
  and a fragment). Each error must hold no `Secret` in `{:?}` and must start with the exact rendered
  location. This covers the alias or "should be under" message, the parse-error message and the
  missing-bucket message.
- The STORAGE-ERROR-URL-REDACT-1 ledger §8 is corrected: those shapes are reachable through location
  text.

### 12.3 F4: positive controls in the wire tests

A mutant that pointed `WireListener::address()` at port 9 stayed green in round 1 (0 red out of 149).
Each of the four location wire tests now sends a clean location through the same `Storage` after the
rejected call and asserts the listener received exactly its request line (`HEAD /bucket/key.parquet`,
`POST /bucket/key.parquet?uploads`, `HEAD /key.parquet`, `HEAD /myfs/a.parquet?action=getStatus`). The
six listed-path tests have the same control. Mutant W1 (§12.5) re-runs it.

### 12.4 Ledger items

- F3: §10 now states what GCS and `list` did before, and the callers that abort.
- F5: §2.4 lists the percent-encoded bucket exception.
- F6: §2.4 says eight bucket tokens, and why the exploration counted four.
- F7: §2.1 says the host claim covers only the tokens, and that `url` lowercases a host.
- F9: §4.6 and R131 name the `S3URI` `?`/`#` difference.
- F10: §11 records that the OSS exemption depends on `oss_config_parse`.

### 12.5 Evidence

Population: `cargo test -p iceberg-storage-opendal --all-features --lib`, **162** (round 1's 149 plus 13:
6 listed-path wire tests, 3 location-error tests, 4 `redacted_location` unit tests). The four location
wire tests gained their positive controls in place.

**Red on `a91477cbc`.** `unit12/scripts/make_oldtree_r2.py` extracts `git archive a91477cbc` to
`unit12/r2/oldtree` and copies in the three round-2 test files (`utils/wire_test_support.rs`,
`utils/wire_path_tests.rs`, `azdls/wire_path_tests.rs`). It asserts that every other file under
`crates/storage/opendal/src` equals `a91477cbc`. The four `redacted_location` unit tests are in
`redact.rs`, a production file, and need the new function, so they do not run there; mutants R1-R6 cover
them. Built in its own target directory (`unit12/r2/tgt-old`); the log shows
`Compiling iceberg-storage-opendal v0.9.1 (…/unit12/r2/oldtree/crates/storage/opendal)`.

Population **158**. Result: **9 red out of 158** (`unit12/r2/old-red.log`): the 6 listed-path tests and
the 3 location-error tests. The four location wire tests, now with positive controls, are green there,
as they must be: `a91477cbc` already rejects those locations. Failure text:

```
test_s3_delete_prefix_rejects_a_listed_key_before_it_deletes_in_another_bucket … wire_test_support.rs:695:5:
DeletePrefix of s3://bucket/warehouse/t/ sent a listed key out of its prefix: ["GET /bucket?list-type=2&max-keys=1&prefix=warehouse%2Ft%2F HTTP/1.1", "GET /bucket?list-type=2&prefix=warehouse%2Ft%2F HTTP/1.1", "DELETE /other/victim.parquet HTTP/1.1"]

test_s3_list_rejects_a_listed_key_before_its_stat_reaches_another_bucket …
List of s3://bucket/warehouse/t/ sent a listed key out of its prefix: ["GET /bucket?list-type=2&prefix=warehouse%2Ft%2F HTTP/1.1", "HEAD /other/victim.parquet HTTP/1.1"]

test_oss_delete_prefix_rejects_a_listed_key_before_it_deletes_outside_its_prefix …
DeletePrefix of oss://bucket/warehouse/t/ sent a listed key out of its prefix: ["GET /?list-type=2&prefix=warehouse%2Ft%2F&max-keys=1 HTTP/1.1", "GET /?list-type=2&prefix=warehouse%2Ft%2F HTTP/1.1", "DELETE /other/victim.parquet HTTP/1.1"]

test_oss_list_rejects_a_listed_key_before_its_stat_leaves_its_prefix …
List of oss://bucket/warehouse/t/ sent a listed key out of its prefix: ["GET /?list-type=2&prefix=warehouse%2Ft%2F HTTP/1.1", "HEAD /other/victim.parquet HTTP/1.1"]

test_azdls_delete_prefix_rejects_a_listed_name_before_it_deletes_in_another_container …
DeletePrefix of abfs://myfs@myaccount.dfs.core.windows.net/warehouse/t/ sent a listed key out of its prefix: ["HEAD /myfs/warehouse/t?action=getStatus HTTP/1.1", "GET /myfs?resource=filesystem&recursive=false&directory=warehouse/t HTTP/1.1", "DELETE /other/victim.parquet HTTP/1.1", "DELETE /myfs/warehouse/t HTTP/1.1"]

test_azdls_list_rejects_a_listed_name_before_its_stat_reaches_another_container …
List of abfs://myfs@myaccount.dfs.core.windows.net/warehouse/t/ sent a listed key out of its prefix: ["GET /myfs?resource=filesystem&recursive=false&directory=warehouse/t HTTP/1.1", "HEAD /other/victim.parquet?action=getStatus HTTP/1.1"]

test_s3_location_errors_show_no_user_info_password_query_value_or_fragment … wire_path_tests.rs:56:9:
DataInvalid => Invalid s3 url: s3://u:Pass"Secret@bucket/k.parquet, should be one of [s3://bucket, s3a://bucket, s3n://bucket] or a path under it (storage configured for scheme s3)
```

The GCS and OSS location-error tests fail the same way (`should be under gs://bucket`,
`should be under oss://bucket`).

**Green.**
- `--all-features --lib`: **162 passed**.
- `--no-default-features --features opendal-azdls --lib`: **96 passed**. The 2 warnings are the
  pre-existing ones (`storage_impl.rs` unused `use super::*`, `utils.rs` unused `is_truthy`).
- `--no-default-features --features opendal-s3 --lib`: **65 passed**, with 1 pre-existing warning.
- `--no-default-features --features opendal-gcs --lib`: 47 passed, and `--features opendal-oss`: 47
  passed. Only pre-existing warnings (`closed_local_port` unused; `is_truthy` under OSS).
- Clippy warning counts per feature set (`--all-targets`, not `-D`): all features 0, azdls 5, s3 2,
  gcs 3, oss 5. These equal the Critic's `u12c/fm-new` counts for `a91477cbc`.

**Mutants.** Same harness, `MUTANTS_MODULE=mutants_r2` (`unit12/scripts/mutants_r2.py`), on a copy of
the round-2 worktree (`unit12/r2/newtree`) in `unit12/r2/tgt-old`. Every run printed
`Compiling iceberg-storage-opendal v0.9.1 (…/unit12/r2/newtree/crates/storage/opendal)`. The final
restore run gave **162 passed, 0 failed**. Population **162**. Logs: `unit12/r2/mutants.out`,
`unit12/r2/mutlogs/`.

| Mutant | Result | Red tests |
|---|---|---|
| M1 location check removed (re-run) | 21 red out of 162 | as in round 1 |
| M3 percent-encoded bucket forms not rejected (re-run) | 8 red out of 162 | as in round 1 |
| M6c GCS location check skipped (re-anchored in `gcs_resolve`) | 4 red out of 162 | GCS wire, every_method, keys, buckets |
| M6d OSS location check skipped (re-anchored in `oss_resolve`) | 3 red out of 162 | OSS wire, every_method, keys |
| L1 `list` does not check listed paths | 3 red out of 162 | the three `list` listed-path tests |
| L2 `delete_prefix` does not check listed paths | 3 red out of 162 | the three `delete_prefix` listed-path tests |
| L3 listed paths not checked on S3 | 2 red out of 162 | the two S3 listed-path tests |
| L4 listed paths not checked on Azure | 2 red out of 162 | the two Azure listed-path tests |
| R1 `redacted_location` keeps the password span | 6 red out of 162 | 2 `redact.rs` tests, the message unit test, the 3 location-error tests |
| R2 terminators not encoded | 2 red out of 162 | `…rendered_unchanged_except_for_encoded_terminators`, the message unit test |
| R3 query values kept | 6 red out of 162 | 2 `redact.rs` tests, the message unit test, the 3 location-error tests |
| R4 fragment kept | 5 red out of 162 | 2 `redact.rs` tests, the 3 location-error tests |
| R5 password ends at the first `@` | 1 red out of 162 | `…password_is_redacted_whatever_characters_it_holds` (`@` in the password) |
| R6 no user stop set | 1 red out of 162 | `…rendered_unchanged…` (`s3://bucket/a:b@c/d.parquet`, the port case) |
| R7 S3 alias error shows the raw location | 1 red out of 162 | `s3::…location_errors…` |
| R8 bucket parse errors show the raw location | 3 red out of 162 | the 3 location-error tests (the `/` password case) |
| R9 dot-segment message shows the raw location | 1 red out of 162 | the message unit test |
| W1 `WireListener::address()` points at port 9 | 10 red out of 162 | the 4 location wire tests and the 6 listed-path tests |

W1 was 0 red out of 149 in round 1 (the Critic's run); the positive controls kill it now. The round-1
mutants not listed here target code round 2 did not change; they were not re-run.

**Gates (round 2).**

| Gate | Exit |
|---|---|
| `cargo test -p iceberg-storage-opendal --all-features --lib` | 0 (162 passed) |
| `… --no-default-features --features opendal-azdls --lib` | 0 (96 passed) |
| `… --no-default-features --features opendal-s3 --lib` | 0 (65 passed) |
| `make check` | 0 (`rust-file-size: 731 files clean`, with the `lib.rs` ceiling at 1862) |
| `make check-matrix-anchors` | 0 |
| `typos` | 0 |
| `cargo deny check` | 0 (`advisories ok, bans ok, licenses ok, sources ok`) |
| `cargo check --workspace --no-default-features` | 0, no warnings |
| `git diff --check` | 0 |

The round-2 old tree and mutants used `unit12/r2/tgt-old`, deleted after the runs.

## 13. Round 3 (Critic follow-ups)

The Critic re-reviewed `2bda9a83e` and converged with no S1 or S2. It confirmed that no request goes out
with a changed path, that `delete_prefix` matches `remove_all` on every success path it tried, and that
`redacted_location` leaked nothing over 42 inputs. Its evidence is in `u12c/r2/`. Round 3 is a new
commit on top of `2bda9a83e`.

### 13.1 G1: listed paths outside the prefix

**Finding (`u12c/r2/out/new-azdls-flat-lister.txt`).**
- Azure and fs have no native recursive listing, so OpenDAL emulates it. `CompleteLayer::complete_list`
  uses `FlatLister` when `list_with_recursive` is false (`layers/complete.rs`). Memory, S3, GCS and OSS
  list natively.
- The emulation lists each directory it finds **before** the fork sees that directory's entry.
- The probe: the listing of `w/t` returned the directory `w/t/../../other`. OpenDAL sent
  `GET /myfs?resource=filesystem&recursive=false&directory=w/t/../../other`, and that listing returned
  `other/secret1.parquet`. `delete_prefix` sent `DELETE /myfs/other/secret1.parquet`, and only then
  failed on the directory entry.
- No path was changed on the wire, so the F1 class stays closed. But a hostile or odd listing could make
  `delete_prefix` delete outside its prefix.

**What OpenDAL still sends.** The emulated listing of a listed directory happens inside OpenDAL, before
any fork check. On Azure it is `GET …&directory=<listed directory>`: it only reads, and the directory
goes in the query, so the path is not changed. On fs it is a local directory read (round-4 wording fix,
Critic H4). `list` and `delete_prefix` cannot see or stop it. Recorded.

**The rule.** `storage_impl.rs` `reject_listed_path_outside_prefix`. A listed path is under the prefix
when either:
- the normalized prefix is `/` (a root listing); or
- the listed path starts with the normalized prefix.

The normalized prefix is `opendal::raw::normalize_path` of the prefix the call lists: for
`delete_prefix`, the prefix with its `/`; for `list`, the list root. The rule is decided from what the
listers return in the matrix below:
- the prefix's own directory entry (`w/t/`), from S3 directory markers and the Azure emulation;
- keys such as `w/t//x`;
- the Azure root entry `/` under a root listing;
- fs and memory paths relative to the operator root.

All of these are accepted, and every outcome below is unchanged.
- `list` checks every entry, before it skips directories and before the `stat` fan-out.
- `delete_prefix` checks every listed path before the dot-segment check and before its delete.
- Both fail `DataInvalid`: `Location <listed location> from the listing of <prefix location> is not
  under that prefix.` Both locations go through `redacted_location`.
- The dot-segment check of §12.1 stays.

**Identical-outcome matrix.** `unit12/r3/probe/r3_matrix.rs` (scratch, not committed) is my version of
the Critic's probe, which it adapts. It runs `delete_prefix` and `list`, and records the result, the
keys left, and the request lines. The `list` lines are sorted, because the `stat` fan-out is concurrent.
- **memory:** 7 prefixes over 10 keys, including a file `w/t`, directory markers and the root.
- **fs:** 8 prefixes, including the root, a prefix that is a file, and empty directories.
- **S3 path style:** 8 listings, each with sizes 7 and 0: one key, three keys, directory markers, 1001
  and 2001 keys (batch delete), `w/t//x`, the root, and no trailing slash.
- **OSS:** 4 listings × 2 sizes.
- **GCS:** 3 listings.
- **Azure:** nested directories (the emulated recursion), no trailing slash, the root, and a flat
  directory.
The result is in §13.6.

**Tests.**
- Azure, the Critic's shape: the listing of `warehouse/v` returns the directory
  `warehouse/v/../../other`, and its listing returns `other/secret1.parquet` and `other/secret2.parquet`.
  `test_azdls_delete_prefix_rejects_a_listed_path_outside_its_prefix` and
  `test_azdls_list_rejects_a_listed_path_outside_its_prefix` require no request line that names a
  secret, the outside-prefix error, and the positive control on `warehouse/u/`.
- S3: the listing of `warehouse/v/` returns `other/secret.parquet`.
  `test_s3_delete_prefix_rejects_a_listed_key_outside_its_prefix` and
  `test_s3_list_rejects_a_listed_key_outside_its_prefix`.
- `storage_impl.rs` `test_listed_paths_must_lie_under_the_normalized_listed_prefix`: the admitted
  shapes above, rejected shapes (`other/…`, `w/t` without its slash, `w/tx/…`, `/` under `w/t/`), and
  that both locations in the message are redacted.

### 13.2 G2: every location in error text

Every place in this crate that prints a location, a path or a configured endpoint in an error message
now uses `redacted_location`:
- `storage_impl.rs`: both `Cannot create …` messages of `write_new`, `list stat did not produce metadata
  for …`, and the new outside-prefix message;
- `azdls.rs`: `Line terminator in path`, `Path does not start with`, `No container or filesystem name in
  path`, and both configured-endpoint messages (`Endpoint … does not use the expected http scheme`,
  `Endpoint suffix … used with configured endpoint`);
- `s3.rs`, `gcs.rs`, `oss.rs`: the missing-bucket messages of `*_config_build`;
- round 2's sites (the dot-segment message, `location_bucket`, `s3_resolve`, `gcs_resolve`,
  `oss_resolve`).

The grep was for `format!`, `Error::new` and `ensure_data_valid!` in production code, for text that
prints a location, path, endpoint or URL. The remaining hits print a scheme, a bucket host, an account
name or a host, none of which can carry a password.

Tests (the Critic's inputs and more):
- `azdls::test_azdls_location_errors_show_no_user_info_password_query_value_or_fragment`: six locations.
  They are `…:SECRET1@…/a\nb`, `…://:SECRET2@…/x`, `…:SECRET3@…/../x`, `…/a\rb?sig=SECRET4`,
  `…/../x?sig=SECRET5#SECRET6` and `Abfs://myfs:SECRET7@…/x`. Each gets its exact expected message and
  no `SECRET` in `{:?}`.
- `azdls::test_azdls_configured_endpoint_errors_show_no_user_info_password`: both endpoint messages,
  exact.
- `storage_impl.rs` `test_write_new_conflict_on_memory_redacts_the_location` (memory lacks
  `if_not_exists`, so this takes the fallback branch) and `test_write_new_conflict_on_fs_redacts_the_location`
  (the `ConditionNotMatch` branch).

Not pinned by a test, because no `Storage` input reaches them:
- `list stat did not produce metadata` (the slot is always filled, or the call has already failed);
- the three `*_config_build` missing-bucket messages (the resolvers already proved the bucket).

**Round 4 (Critic H2).** The Critic's round-3 mutants confirm this: E8 (the `list stat` message printed
raw) and E9 (the `s3_config_build` missing-bucket message printed raw) each gave 0 red out of 175. Both
messages are routed through `redacted_location` but not pinned. The reasons, from the code:
- **E8.** `stat_incomplete_list_entries` (`lib.rs`) fills the slot of every entry it stats, or returns
  the first `stat` error, and `list` returns that error with `?`. Every other slot was filled from the
  list entry. So the `None` branch cannot run.
- **E9.** `s3_config_build` runs only inside `create_operator`'s S3 arm, after `s3_resolve` has parsed the
  same location and taken its bucket from `url.host_str()`. So the second `host_str()` is never `None`.
  The same holds for `gcs_config_build` and `oss_config_build`.

**Found, not fixed:** OpenDAL's own error context prints the relative key as `path: …`
(`{ service: fs, path: tmp/…/a.parquet?sig=FsSecret }` in the fs test). That text is in the error's
source chain. It is not URL-shaped, so `RedactedError` (STORAGE-ERROR-URL-REDACT-1) keeps it. A key with
`?sig=` text therefore shows in the source chain of an I/O error. Fixing it would change the redaction
rule of that unit, which is outside this ruling.

### 13.3 G5: mutants that survived

- **D5** (GCS listed paths exempt): `gcs::test_gcs_delete_prefix_rejects_a_listed_dot_segment_key_although_gcs_encodes_it`
  and `gcs::test_gcs_list_rejects_a_listed_dot_segment_key_although_gcs_encodes_it` pin the documented
  over-rejection (§12.1).
- **D9, D10:** `redact.rs` `test_a_location_user_and_query_names_keep_their_terminators_encoded`.
- **D3** (the "prefix is not a directory" branch of `delete_prefix`) is **reachable**, so it stays:
  - `CompleteLayer::complete_stat` passes any non-file mode through for a path that ends in `/` when the
    service has `create_dir`.
  - OpenDAL fs `fs_stat` trims the `/` and returns `EntryMode::Unknown` for anything that is neither a
    file nor a directory (`services/fs/core.rs:72-81`).
  - So `delete_prefix("file:///…/sock")`, where `sock` is a Unix socket, takes the branch.
  - The fs deleter then removes the socket (`services/fs/deleter.rs`).
  - `remove_all` has the same branch.
  - Test: `storage_impl.rs` `test_delete_prefix_on_fs_deletes_a_prefix_that_is_neither_a_file_nor_a_directory`
    (Unix only). It binds a `UnixListener` at the prefix and requires `Ok` and the socket gone.

### 13.4 G6: dead-code warnings

`storage_impl.rs` now calls `redacted_location` in every build, so the warnings are gone.

Lib-only `cargo check -p iceberg-storage-opendal --lib --no-default-features [--features X]`, for X in
none, fs, memory, azdls, s3, gcs and oss, gives exactly the warnings of `699d22be9`
(`unit12/r3/libonly-699d22be9.txt` against `unit12/r3/libonly-r3.txt`, 0 diff lines).

### 13.5 Records (accepted)

- **G3:** `redacted_location` keeps the values of the 34 query names on Java's `UrlSanitizer` list
  (§12.2). Stated in R131.
- **G4:** two malformed shapes are over-redacted with no leak (§12.2): `s3://bucket:9000/a@b` and
  `s3://[::1]/a@b/../c`.

### 13.6 Evidence

Population: `cargo test -p iceberg-storage-opendal --all-features --lib`, **175** (round 2's 162 plus
13). The 13 are:
- 6 listing wire tests: Azure ×2 and S3 ×2 outside the prefix, GCS ×2 for the over-rejection;
- 2 Azure error-text tests;
- 4 `storage_impl.rs` tests: memory and fs `write_new`, the fs socket, and the containment rule;
- 1 `redact.rs` test.

Files at round 3 (lines): `storage_impl.rs` 428, `azdls.rs` 966, `utils.rs` 213, `s3.rs` 440,
`gcs.rs` 155, `oss.rs` 111, `lib.rs` 1862 (unchanged, at its ceiling), `utils/redact.rs` 770,
`utils/wire_path.rs` 354, `utils/wire_path_tests.rs` 686, `utils/wire_test_support.rs` 782,
`azdls/wire_path_tests.rs` 336.

**Red on `2bda9a83e`.** `unit12/scripts/make_oldtree_r3.py 2bda9a83e` extracts `git archive 2bda9a83e`
to `unit12/r3/oldtree` and copies in the three round-3 test files. It asserts that every other file
under `crates/storage/opendal/src` equals `2bda9a83e`. The tests added to `storage_impl.rs` and
`redact.rs` live in production files, so they do not run there; mutants C3-C6, D3, D9, D10, S1 and S2
cover them. Built in `unit12/r3/tgt`; the log shows
`Compiling iceberg-storage-opendal v0.9.1 (…/unit12/r3/oldtree/crates/storage/opendal)`.

Population **170**. Result: **6 red out of 170** (`unit12/r3/old-red.log`): the 4 outside-prefix tests
and the 2 Azure error-text tests. The two GCS tests are green there by design: `2bda9a83e` already
over-rejects that path, and these tests pin that. Failure text:

```
test_azdls_delete_prefix_rejects_a_listed_path_outside_its_prefix … wire_test_support.rs:753:5:
DeletePrefix of abfs://myfs@myaccount.dfs.core.windows.net/warehouse/v/ sent a request for a listed path: ["HEAD /myfs/warehouse/v?action=getStatus HTTP/1.1", "GET /myfs?resource=filesystem&recursive=false&directory=warehouse/v HTTP/1.1", "GET /myfs?resource=filesystem&recursive=false&directory=warehouse/v/../../other HTTP/1.1", "DELETE /myfs/other/secret1.parquet HTTP/1.1", …]

test_azdls_list_rejects_a_listed_path_outside_its_prefix …
List of abfs://myfs@myaccount.dfs.core.windows.net/warehouse/v/ sent a request for a listed path: [… "GET …&directory=warehouse/v/../../other HTTP/1.1", "HEAD /myfs/other/secret1.parquet?action=getStatus HTTP/1.1", …]

test_s3_delete_prefix_rejects_a_listed_key_outside_its_prefix …
DeletePrefix of s3://bucket/warehouse/v/ sent a request for a listed path: [… "DELETE /bucket/other/secret.parquet HTTP/1.1"]

test_s3_list_rejects_a_listed_key_outside_its_prefix …
List of s3://bucket/warehouse/v/ sent a request for a listed path: [… "HEAD /bucket/other/secret.parquet HTTP/1.1"]

test_azdls_location_errors_show_no_user_info_password_query_value_or_fragment … wire_path_tests.rs:308:9:
DataInvalid => AzureStoragePath: Line terminator in path: abfs://myfs:SECRET1@myaccount.dfs.core.windows.net/a\nb

test_azdls_configured_endpoint_errors_show_no_user_info_password … wire_path_tests.rs:333:9:
DataInvalid => Storage::Azdls: Endpoint http://u:SECRET8@myaccount.dfs.core.windows.net does not use the expected http scheme https.
```

On the fixed code, the Azure outside-prefix tests still see the read-only
`GET …&directory=warehouse/v/../../other` that OpenDAL's emulation sends (§13.1). They see no request
that names a secret.

**Identical-outcome matrix.** The probe ran in both trees, in the same target directory:
`unit12/r3/oldtree` (`2bda9a83e` production) and `unit12/r3/newtree` (round 3). Each run printed its own
`Compiling` line (`unit12/r3/matrix-old.log`, `matrix-new.log`). Outputs: `unit12/r3/out/{old,new}-*.txt`.

| Backend | Result |
|---|---|
| S3 path style (16 runs, `delete_prefix` and `list` each) | identical, 150 lines |
| OSS (8 runs) | identical, 61 lines |
| GCS (3 runs) | identical, 20 lines |
| memory (14 runs) | identical, 28 lines |
| fs (16 runs) | identical, 32 lines |
| Azure (4 runs) | identical, 58 lines |

Before the `list` lines were sorted, one comparison of two runs on the same code differed only in the
order of concurrent `HEAD` lines. Sorting removes that; the rows above are from the sorted probe.

**Mutants.** Harness as before, `MUTANTS_MODULE=mutants_r3` (`unit12/scripts/mutants_r3.py`), on
`unit12/r3/newtree` in `unit12/r3/tgt`. Every run printed its own `Compiling` line. The final restore
run gave **175 passed, 0 failed**. Population **175**. Logs: `unit12/r3/mutants.out`,
`unit12/r3/mutlogs/`.

| Mutant | Result | Red tests |
|---|---|---|
| M1 location check removed (re-run) | 22 red out of 175 | every test that expects a location rejection |
| L1 `list` dot check on listed paths removed (re-run) | 4 red out of 175 | the `list` dot-segment tests (S3, OSS, Azure, GCS) |
| L2 `delete_prefix` dot check on listed paths removed (re-run) | 4 red out of 175 | the `delete_prefix` dot-segment tests (S3, OSS, Azure, GCS) |
| C1 `list` containment removed | 2 red out of 175 | Azure and S3 `list` outside-prefix tests |
| C2 `delete_prefix` containment removed | 2 red out of 175 | Azure and S3 `delete_prefix` outside-prefix tests |
| C3 no root exception | 1 red out of 175 | `test_listed_paths_must_lie_under_the_normalized_listed_prefix` |
| C4 prefix not normalized | 5 red out of 175 | the 4 Azure listing tests (the Azure prefix starts with `/`), the rule test |
| C5 prefix compared without its `/` | 1 red out of 175 | the rule test (`w/tx/…`) |
| C6 containment message not redacted | 1 red out of 175 | the rule test |
| D3 "prefix is not a directory" branch removed | 1 red out of 175 | `test_delete_prefix_on_fs_deletes_a_prefix_that_is_neither_a_file_nor_a_directory` |
| D5 listed paths exempt on GCS | 2 red out of 175 | the two GCS over-rejection tests |
| D9 user name not encoded | 1 red out of 175 | `test_a_location_user_and_query_names_keep_their_terminators_encoded` |
| D10 query names and kept values not encoded | 1 red out of 175 | the same test |
| S1 `write_new` conflict message raw | 1 red out of 175 | `test_write_new_conflict_on_fs_redacts_the_location` |
| S2 `write_new` fallback message raw | 1 red out of 175 | `test_write_new_conflict_on_memory_redacts_the_location` |
| S3 line-terminator message raw | 1 red out of 175 | the Azure location-error test |
| S4 missing-container message raw | 1 red out of 175 | the Azure location-error test |
| S5 scheme-prefix message raw | 2 red out of 175 | the Azure location-error test, `azdls::tests::…rejects_control_character_in_scheme_separator` |
| S6 endpoint-scheme message raw | 1 red out of 175 | the Azure endpoint-error test |
| S7 endpoint-suffix message raw | 1 red out of 175 | the Azure endpoint-error test |
| W1 listener on port 9 (re-run) | 16 red out of 175 | every wire test with a positive control |

The round-2 mutants not listed here target code round 3 did not change. They were not re-run.

**Lib-only warnings:** identical to `699d22be9` for every feature subset (§13.4).

**Test-build warnings:** azdls 1 (`is_truthy`), s3 0, gcs 1 (`closed_local_port`), oss 2 (`is_truthy`,
`closed_local_port`). All are pre-existing. The `storage_impl.rs` unused `use super::*` of earlier rounds
is gone, because a test there now runs in every feature set. The fs-only and memory-only test builds
still fail in the `reqsign` dev-dependency, as at `699d22be9`.

**Gates (round 3).**

| Gate | Exit |
|---|---|
| `cargo test -p iceberg-storage-opendal --all-features --lib` | 0 (175 passed) |
| `… --no-default-features --features opendal-azdls --lib` | 0 (102 passed) |
| `… --no-default-features --features opendal-s3 --lib` | 0 (69 passed) |
| `make check` | 0 (`rust-file-size: 731 files clean`) |
| `make check-matrix-anchors` | 0 |
| `typos` | 0 |
| `cargo deny check` | 0 (`advisories ok, bans ok, licenses ok, sources ok`) |
| `cargo check --workspace --no-default-features` | 0, no warnings |
| `git diff --check` | 0 |

`unit12/r3/tgt` and `unit12/r3/tgt-check` were deleted after the runs.

## 14. Round 4 (Critic S4 notes)

The Critic reviewed `d389ebed0` and converged with no S1, S2 or S3 (`u12c/r3/`). It left four S4 notes.
Round 4 is one commit on top of `d389ebed0`.

### 14.1 H1: which prefix the containment check gets

Mutants E5 (`list` passes `relative_path` instead of the list root) and E6 (`delete_prefix` passes
`relative_path` instead of the prefix with its `/`) each gave 0 red out of 175. The two differ only when
the location has no trailing `/`: then `w/t` admits the sibling `w/tx/…`, and `w/t/` does not.

New tests, through the production `Storage` and the wire listener. The S3 listing of `warehouse/w/`
returns the sibling key `warehouse/wx/secret.parquet`:
- `s3::test_s3_delete_prefix_without_a_trailing_slash_rejects_a_listed_sibling_key`
- `s3::test_s3_list_without_a_trailing_slash_rejects_a_listed_sibling_key`

Each calls the method on `s3://bucket/warehouse/w`, with no `/`. It requires:
- no request line that names the secret;
- `DataInvalid` with the message `Location s3://bucket/warehouse/wx/secret.parquet from the listing of
  s3://bucket/warehouse/w is not under that prefix.`;
- a positive control: `s3://bucket/warehouse/u`, also without a `/`, must send
  `DELETE /bucket/warehouse/u/clean.parquet` or `HEAD /bucket/warehouse/u/clean.parquet`.

`check_listing_is_rejected_before_it_reaches_the_wire` takes the rejected prefix and the clean prefix as
given; the earlier helper now calls it.

**Evidence.** The mutant harness ran on a copy of the round-4 worktree (`unit12/r4/newtree`) in its own
target directory (`unit12/r4/tgt`, deleted afterwards). Each run printed
`Compiling iceberg-storage-opendal v0.9.1 (…/unit12/r4/newtree/crates/storage/opendal)`. Population
**177** (round 3's 175 plus these 2 tests). Logs: `unit12/r4/mutants.out`, `unit12/r4/mutlogs/`.

| Mutant | Result | Red test |
|---|---|---|
| E5 `list` passes `relative_path` | 1 red out of 177 | `s3::test_s3_list_without_a_trailing_slash_rejects_a_listed_sibling_key` |
| E6 `delete_prefix` passes `relative_path` | 1 red out of 177 | `s3::test_s3_delete_prefix_without_a_trailing_slash_rejects_a_listed_sibling_key` |
| restore | 177 passed, 0 failed | |

### 14.2 H2: messages routed but not pinned

E8 and E9 survive by construction; §13.2 now records why.

### 14.3 H3: portability of two tests

Recorded; the tests are unchanged.
- `storage_impl.rs` `test_write_new_conflict_on_fs_redacts_the_location` creates a file named
  `a.parquet?sig=FsSecret`. `?` is not valid in a Windows file name, so this test fails on Windows. CI
  only builds on Windows and runs the tests on Ubuntu. A Windows-safe name would need a key without
  `?`, and then the message would carry no query value to redact, which is what the test pins. The
  memory test keeps the `?sig=` case on every platform.
- `test_delete_prefix_on_fs_deletes_a_prefix_that_is_neither_a_file_nor_a_directory` binds a Unix socket
  under `std::env::temp_dir()`. With a typical macOS `$TMPDIR` the path is about 101 bytes, just inside
  the 104-byte `sun_path` limit. A longer `$TMPDIR` or process id would make `bind` fail, and the test
  would fail. It is compiled only on Unix.

### 14.4 H4: wording

- §12.2's "(§11)" note now carries a "corrected in round 3" line: round 3 redacted those Azure
  messages, and §11 never had that entry.
- R131 and §13.1 now say that the emulated listing is a read-only request with the directory in the
  query on Azure, and a local directory read on fs.
