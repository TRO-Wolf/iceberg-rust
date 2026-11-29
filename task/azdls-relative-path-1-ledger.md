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

# Ledger — AZDLS-RELATIVE-PATH-1: the Azure object key is the raw text after the authority

**Ledger id:** `AZDLS-RELATIVE-PATH-1-2026-11-29`
**Branch:** `fix/azdls-relative-path`, cut from fork main `b6e578dc4`
**Matrix:** row R131 (FileIO), status unchanged (✅); dated line and named residue added
**Files:** `crates/storage/opendal/src/azdls.rs`, `docs/parity/GAP_MATRIX.md`, this ledger.
No `Cargo.toml`, `Cargo.lock` or `deny.toml` change. `crates/storage/` has no `map.md`.

## 1. Defect

`azdls_resolve` built the OpenDAL-relative path in two steps:

1. `AzureStoragePath::from_str` stored `url::Url::parse(location).path()`.
2. `azdls_resolve` cut that many bytes off the end of the raw location:
   `absolute_path.split_at(absolute_path.len() - path.path.len())`.

`Url::path()` is percent-encoded. It excludes the query and the fragment. `Url::parse` also
removes tab, LF and CR from the input. So the two lengths differ when the path holds a character
that `url` encodes, a `?`, a `#`, or a tab/LF/CR. The fork then read and wrote an object key that
is not the key in table metadata. When the encoded path is longer than the whole raw location,
the subtraction overflows and the value path panics (debug build; release wraps and `split_at`
panics). Production I/O reaches this through `OpenDalStorage::create_operator`
(`crates/storage/opendal/src/lib.rs`, the `OpenDalStorage::Azdls` arm). It applies to `abfs`,
`abfss`, `wasb` and `wasbs`.

## 2. Java oracle

### 2.1 Artifacts

Downloaded from Maven Central into the unit scratch directory:

| Artifact | sha256 |
|---|---|
| `iceberg-azure-1.10.0.jar` | `52ed0d2c1c784840eee4874afe827086770b92d6111aee39eabf2485bd3f5062` |
| `iceberg-azure-1.11.0.jar` | `4b42a12f522bbb95053f6b4a7b06d724a51f3b9b4e988edc310148080ef05347` |
| `iceberg-azure-1.12.0.jar` | `62be437a171d7def2805e8cb33d6c9a70ea7fa93cfaf8d6390479a41d3981057` |
| `azure-storage-file-datalake-12.24.1.jar` | `3169687b835d2136b8ca890f5f3631a72ec0fbf2c48aeba62ef1609b32d3bbb4` |
| `azure-storage-blob-12.31.1.jar` | `6f6a550489fc6b7a0647c827f3a65ff6bd017d42757f0c2189507caa50ee1a55` |
| `azure-storage-common-12.30.1.jar` | `727e5ba21de9bdde5e8780313cc37163f1b64837185f7cf87467b78cce6e3105` |

The SDK versions come from Iceberg 1.10.0 `gradle/libs.versions.toml` (`azuresdk-bom = "1.2.37"`)
and that BOM (`azure-storage-file-datalake` 12.24.1, `azure-storage-blob` 12.31.1,
`azure-storage-common` 12.30.1).

`javap -c -p -constants org.apache.iceberg.azure.adlsv2.ADLSLocation` gives byte-identical output
for 1.10.0, 1.11.0 and 1.12.0.

### 2.2 `ADLSLocation` (1.10.0)

```
static {}:
   0: ldc  #85  // String ^(abfss?|wasbs?)://([^/?#]+)(.*)?$
   2: invokestatic Pattern.compile
<init>(String):
  18: getstatic URI_PATTERN
  22: invokevirtual Pattern.matcher
  27: invokevirtual Matcher.matches
  30: ldc  #33  // String Invalid ADLS URI: %s
  40: invokestatic ValidationException.check
  44: iconst_2
  45: invokevirtual Matcher.group(int)       // authority
  50: ldc  "@" ... 53: String.split(String,int)   // container@host
 124: iconst_3
 125: invokevirtual Matcher.group(int)       // path, raw
 133: ifnonnull 141 ; 136: ldc ""            // null group -> ""
 143: ldc "/" ; 145: String.startsWith
 148: ifeq 160
 153: iconst_1 ; 154: String.substring(int) // strip ONE leading '/'
 162: putfield path
```

Findings:

- **Regex / URI handling.** No `java.net.URI`. One regex, `^(abfss?|wasbs?)://([^/?#]+)(.*)?$`,
  checked with `matches()`. The scheme is case-sensitive and must be at offset 0.
- **Authority.** Group 2 is `[^/?#]+`: it ends at the first `/`, `?` or `#`.
- **`?` and `#`.** Not stripped. Group 3 is `(.*)`, so `?` and `#` after the authority are path text.
- **Encoding.** Group 3 is the raw substring. Nothing decodes or encodes it.
- **Leading slash.** Exactly one leading `/` is removed (offsets 143-157).
- **Root location.** `abfss://fs@host` and `abfss://fs@host/` both give `path() == ""`.
- **Line terminators.** `.` does not match a Java line terminator (no `DOTALL`), and `matches()`
  needs the whole input. So LF, CR, U+0085, U+2028 and U+2029 in the path throw
  `ValidationException: Invalid ADLS URI`. Tab is not a line terminator and stays path text.

### 2.3 Runtime confirmation

`Oracle.java` (in package `org.apache.iceberg.azure.adlsv2`, run on JDK 11 against
`iceberg-azure` + `iceberg-api` + `iceberg-bundled-guava` 1.10.0) calls `new ADLSLocation(loc)`.
Results for base `abfss://myfs@myaccount.dfs.core.windows.net`:

| Suffix after the authority | Java `path()` |
|---|---|
| `/dir/file.parquet` | `dir/file.parquet` |
| `/dir^x/file.parquet` | `dir^x/file.parquet` |
| `/dir x/file.parquet` | `dir x/file.parquet` |
| `/données/file.parquet` | `données/file.parquet` |
| `/dir/a#b.parquet` | `dir/a#b.parquet` |
| `/dir/a?b.parquet` | `dir/a?b.parquet` |
| `/dir/a?b#c.parquet` | `dir/a?b#c.parquet` |
| `/数据数据数据数据/f.parquet` | `数据数据数据数据/f.parquet` |
| `/dir/a%20b.parquet` | `dir/a%20b.parquet` |
| `/dir/city=S%C3%A3o+Paulo/f.parquet` | `dir/city=S%C3%A3o+Paulo/f.parquet` |
| (empty) | `` |
| `/` | `` |
| `?x` | `?x` |
| `#x` | `#x` |
| `//a/b` | `/a/b` |
| `/a//b` | `a//b` |
| `/a<TAB>b` | `a<TAB>b` |
| `/a<LF>b`, `/a<CR>b`, `/a<U+0085>b`, `/a<U+2028>b`, `/a<U+2029>b`, `/a<LF>` | throws `ValidationException` |
| `/a\b` | `a\b` |

Other locations: `abfs://…/dir x/f.parquet` → `dir x/f.parquet`;
`wasbs://myfs@myaccount.blob.core.windows.net/dir x/f.parquet` → `dir x/f.parquet`;
`wasb://…blob…/dir/a?b.parquet` → `dir/a?b.parquet`; `ABFSS://…` and ` abfss://…` (leading
space) → throw; `abfss://myaccount.dfs.core.windows.net/a` → container empty, path `a`.

### 2.4 How `ADLSFileIO` passes the path to the SDK

`ADLSFileIO.fileClient(String)`: `new ADLSLocation(loc)`, `client(location)`, then
`location.path()` → `DataLakeFileSystemClient.getFileClient(String)` (offsets 0-18). `listPrefix`
passes `location.path()` to `ListPathsOptions.setPath`. `deletePrefix` passes it to
`deleteDirectoryWithResponse`.

In `azure-storage-file-datalake` 12.24.1, `getFileAsyncClient(String)` passes the name unchanged
into `DataLakeFileAsyncClient.<init>` and `BlobContainerAsyncClient.getBlobAsyncClient(name, null)`.
`DataLakePathAsyncClient.<init>` stores it with `putfield pathName` (offset 19) and passes it to the
REST builder `.path(pathName)`. The generated `PathsService` declares it as `@PathParam("path")`
without `encoded = true`. In `azure-storage-blob` 12.31.1, `BlobAsyncClientBase.<init>` stores
`blobName` unchanged (offset 100), and `getBlobUrl()` appends `Utility.urlEncode(blobName)`.
`Utility.encode` calls `java.net.URLEncoder.encode`. No `urlDecode` call is on either path.

So Java hands the SDK the raw path text, and the SDK percent-encodes it on the wire. The stored
key is the raw text. OpenDAL 0.55.0 does the same: `services/azdls/core.rs` calls
`percent_encode_path`, whose `PATH_ENCODE_SET` is `NON_ALPHANUMERIC` minus `/ - _ . ! ~ * ' ( )`.
That set encodes `%`, `?`, `#`, space, `^` and every non-ASCII byte. For each case in §2.3 that
Java accepts, the fork's raw relative path therefore names the same key as Java, with the
exceptions in §5.

Not verified at bytecode level: azure-core's `@PathParam` escaper, the HTTP request either client
sends, and any live ADLS account.

## 3. Fix

`raw_path_after_authority(location, scheme)` in `azdls.rs`. `scheme` is the scheme `url::Url`
parsed; its `Display` text is the lowercase canonical form.

1. `location.strip_prefix("<scheme>://")`. Anything else gives `DataInvalid` ("Path does not start
   with <scheme>://"). This is Java's anchored, case-sensitive `^(abfss?|wasbs?)://`. Round 1 used
   an unanchored `split_once("://")`; §4.1 has why that was wrong.
2. The authority ends at the first `/`, `?` or `#` (Java group 2). The rest is the raw path. No
   delimiter gives `""`.
3. A Java line terminator (LF, CR, U+0085, U+2028, U+2029) in the path gives `DataInvalid`
   ("Line terminator in path"), as Java's `matches()` does.

`azdls_resolve` returns that slice as `relative_path`. It still parses with `url::Url` first, so
filesystem, account and endpoint validation is unchanged. Both error messages print the location
with `escape_debug()`, so a control character cannot split the message. The slice index comes from
`str::find` on ASCII delimiters, so it is always a char boundary. No arithmetic and no panic path
remain. The result does not depend on the `url` version.

`AzureStoragePath.path` is removed. After the fix no production code read it. Mutant M7 (store
`url.path()` again) survived with 71/71 green, which proved it was dead data. The four test
fixtures that set it lose that line.

The fork keeps the leading `/` in `relative_path`, where Java strips one. OpenDAL
`normalize_path` strips every leading `/` before the request, so for a single leading `/` the key
is the same. The existing tests pin the leading-`/` form.

### How each probe row resolves now

| Path after `abfss://myfs@myaccount.dfs.core.windows.net` | Before (url 2.5.8 / 2.5.9) | After |
|---|---|---|
| `/dir/file.parquet` | ok | `/dir/file.parquet` |
| `/dir^x/file.parquet` | ok / `et/dir^x/file.parquet` | `/dir^x/file.parquet` |
| `/dir x/file.parquet` | `et/dir x/file.parquet` | `/dir x/file.parquet` |
| `/données/file.parquet` | `.net/données/file.parquet` | `/données/file.parquet` |
| `/dir/a#b.parquet`, `/dir/a?b.parquet` | `arquet` | raw, `?`/`#` kept |
| `/数据数据数据数据/f.parquet` | panic: subtract with overflow | `/数据数据数据数据/f.parquet` (Java accepts it; no error) |
| `/dir/a%20b.parquet`, `/dir/city=S%C3%A3o+Paulo/f.parquet` | ok | unchanged, verbatim |
| `?x`, `#x` | `""` | `?x`, `#x` |
| `/a<TAB>b.parquet` | `a<TAB>b.parquet` | `/a<TAB>b.parquet` |
| `/a<LF>b.parquet` and the other four terminators | wrong key, `Ok` | `DataInvalid` |
| `abfss:/<TAB>/myfs@…/dir/file.parquet` (`url` removes the tab) | `Ok("/dir/file.parquet")` | `DataInvalid` (does not start with `abfss://`) |
| `/wh/x://y/f` | ok | `/wh/x://y/f` (Java `wh/x://y/f`) |

## 4. Tests

All new tests are in `azdls.rs` `mod tests` and go through `azdls_create_operator` →
`azdls_resolve`, the same function production I/O calls. Each also asserts the operator
filesystem is `myfs`.

| Test | Risk pinned | Red on old code |
|---|---|---|
| `test_azdls_relative_path_plain_ascii_is_raw_suffix` | baseline row | green by design |
| `test_azdls_relative_path_keeps_caret_unencoded` | `^` newly encoded in url 2.5.9 | red on url 2.5.9 only: `left: "et/dir^x/file.parquet"` |
| `test_azdls_relative_path_keeps_space_unencoded` | space | red: `et/dir x/file.parquet` |
| `test_azdls_relative_path_keeps_non_ascii_unencoded` | non-ASCII | red: `.net/données/file.parquet` |
| `test_azdls_relative_path_keeps_hash_as_path_text` | `#` | red |
| `test_azdls_relative_path_keeps_question_mark_as_path_text` | `?` | red: `arquet` |
| `test_azdls_relative_path_keeps_question_mark_and_hash_as_path_text` | `?` then `#` | red: `arquet` |
| `test_azdls_relative_path_long_non_ascii_resolves_without_panic` | overflow panic | red: `attempt to subtract with overflow` |
| `test_azdls_relative_path_keeps_percent_encoding_verbatim` | no decoding | green by design (probe "ok" rows) |
| `test_azdls_relative_path_keeps_tab_as_path_text` | `url` removes tab | red: `a\tb.parquet` |
| `test_azdls_relative_path_query_or_fragment_right_after_authority_is_path_text` | `?`/`#` right after the authority | red: `""` |
| `test_azdls_relative_path_filesystem_root_with_trailing_slash` | root, with and without `/` | green by design |
| `test_azdls_relative_path_other_schemes_keep_raw_suffix` | `abfs`, `wasbs`, `wasb` | red: `?b.parquet` |
| `test_azdls_relative_path_rejects_java_line_terminators` | Java rejects line terminators | red: old returns `Ok` |
| `test_azdls_relative_path_rejects_control_character_in_scheme_separator` (round 2; replaces round 1's `…rejects_location_without_raw_authority_separator`) | `url` removes a control character before or inside `://`, so an unanchored split lands in the path | red on main and on `263d9b591`; §4.1 |
| `test_azdls_relative_path_rejects_scheme_not_exact_lowercase_at_start` (round 2) | Java rejects an uppercase or mixed-case scheme and leading whitespace | red on main and on `263d9b591`; §4.1 |
| `test_azdls_relative_path_keeps_scheme_separator_inside_path` (round 2) | `://` inside the path stays path text | green on main and on `263d9b591` by design; kills `rsplit_once` |

The existing `test_azdls_filesystem_root_resolves_to_empty_path` stays green.

The probe table's panic row asks for a typed error. Java accepts that location, so the test
asserts the correct key instead. The typed-error tests are the three `rejects_*` tests, the inputs
Java rejects. Each asserts `DataInvalid`, the specific message, and (for the scheme tests) that the
message has no raw LF.

### Red-on-old evidence

- Round 1. Old production code with the round-1 test block, url 2.5.8 (main's lock): **11 red out
  of 71**. The red set is the round-1 tests marked red above, without the caret test.
- Old production code with the first test block, url 2.5.9 (`cargo update -p url --precise 2.5.9`,
  which changed only `url` 2.5.8 → 2.5.9 and `form_urlencoded` 1.2.2 → 1.2.3): **12 red out of
  21** run (filter `azdls`). The extra red test is the caret test. The final test block differs
  from that one in two ways: message asserts in the two `rejects_*` tests, and literal expected
  paths in the `other_schemes` test. All three tests were already red, and the caret test text
  is unchanged.
- Fixed code, url 2.5.9: 71 passed. Fixed code, url 2.5.8: 71 passed.
- The lock was restored with `git checkout -- Cargo.lock`; `cmp` against a backup and
  `git diff --quiet origin/main -- Cargo.lock` both passed.

### Round-1 mutants (on `263d9b591`)

Applied one at a time to the round-1 production code, each run against the full
`iceberg-storage-opendal --all-features --lib` population (71). A mutant whose anchor does not
match exactly once hard-fails and restores the file.

| Mutant | Result | Killed by |
|---|---|---|
| M1 authority ends only at `/` (`find('/')`) | 1 red out of 71 | `…query_or_fragment_right_after_authority_is_path_text` |
| M2 line-terminator check removed | 1 red out of 71 | `…rejects_java_line_terminators` (LF) |
| M3 no delimiter → whole rest is the path | 2 red out of 71 | `…filesystem_root_with_trailing_slash`, `test_azdls_filesystem_root_resolves_to_empty_path` |
| M4 slice starts after the delimiter | 15 red out of 71 | every raw-suffix test, `test_azdls_create_operator`, the lib.rs operator-cache test |
| M5 drop U+0085 from the set | 1 red out of 71 | `…rejects_java_line_terminators` (`/a\u{85}b`) |
| M5b drop CR | 1 red out of 71 | same test (`/a\rb`) |
| M5c drop U+2028 | 1 red out of 71 | same test (`/a\u{2028}b`) |
| M5d drop U+2029 | 1 red out of 71 | same test (`/a\u{2029}b`) |
| M6 split on the first `:` | 17 red out of 71 | every raw-suffix test, both root tests, `…rejects_location_without_raw_authority_separator`, `test_azdls_create_operator`, the lib.rs operator-cache test |
| M7 struct stores `url.path()` | 0 red out of 71 (survived) | led to removing the dead field; no longer applicable |

Every count above comes from a run on the round-1 test text. After every run the file was restored
and `cmp` against the saved original passed. §4.2 has the round-2 rerun.

### 4.1 Round 2: Critic S2-1, the unanchored split

`url::Url::parse` removes tab, LF and CR anywhere in the input. With round 1's
`split_once("://")`, a control character before or inside `://` still parsed, and the split found
the first literal `://`, which was inside the path. The key moved. A relative path of `""` is the
filesystem root, so `delete_prefix` (`storage_impl.rs`) calls `remove_all("/")`, and `list` treats
the whole filesystem as under the location. Main does not have this failure (it gave
`/wh/a://b/data/f.parquet` for the first row), so round 1 was a regression.

The fix anchors on the exact parsed scheme (§3 step 1). It also makes the fork reject uppercase or
mixed-case schemes and leading whitespace, as Java does. **This is a deliberate behaviour change:**
main and `263d9b591` accept `ABFSS://…`, `Abfss://…` and ` abfss://…`; the fork now returns
`DataInvalid` for them.

Java oracle (`Oracle2.java`, iceberg-azure 1.10.0) and a per-row probe through `azdls_resolve` on
`263d9b591` production code:

| Location (`H` = `myfs@myaccount.dfs.core.windows.net`) | `263d9b591` | Java 1.10.0 | Now |
|---|---|---|---|
| `abfss:<TAB>//H/wh/a://b/data/f.parquet` | `Ok("/data/f.parquet")` | throws | `DataInvalid` |
| `abfss:/<TAB>/H/wh/a://b` | `Ok("")` (filesystem root) | throws | `DataInvalid` |
| `abfss:<LF>//H/wh/a://b/c` | `Ok("/c")` | throws | `DataInvalid` |
| `abfss:/<TAB>/H/dir/file.parquet` | `DataInvalid` (old message) | throws | `DataInvalid` |
| `abfss<TAB>://H/dir/file.parquet` | `Ok("/dir/file.parquet")` | throws | `DataInvalid` |
| `ab<TAB>fss://H/dir/file.parquet` | `Ok("/dir/file.parquet")` | throws | `DataInvalid` |
| `ABFSS://H/dir/file.parquet` | `Ok("/dir/file.parquet")` | throws | `DataInvalid` |
| `Abfss://H/dir/file.parquet` | `Ok("/dir/file.parquet")` | throws | `DataInvalid` |
| ` abfss://H/dir/file.parquet` | `Ok("/dir/file.parquet")` | throws | `DataInvalid` |
| `ABFS://H/dir/file.parquet` | `Ok("/dir/file.parquet")` | throws | `DataInvalid` |
| `WASBS://myfs@myaccount.blob.core.windows.net/dir/file.parquet` | `Ok("/dir/file.parquet")` | throws | `DataInvalid` |
| `WASB://myfs@myaccount.blob.core.windows.net/dir/file.parquet` | `Ok("/dir/file.parquet")` | throws | `DataInvalid` |
| `abfss://H/wh/x://y/f` | `Ok("/wh/x://y/f")` | `wh/x://y/f` | `Ok("/wh/x://y/f")` |

`263d9b591` gets 11 of the 12 reject rows wrong. The fourth row it already rejected, with a
message that printed the raw tab. With the round-2 tests on `263d9b591` production code the suite
is **2 red out of 73**: both scheme tests. Each loop stops at its first wrong row, so the per-row
results above come from the probe, not from the test output.

Critic S3-1: nothing pinned `://` inside the path, so `split_once` → `rsplit_once` survived 71/71.
`…keeps_scheme_separator_inside_path` now pins it.

### 4.2 Round-2 mutants

One at a time on the round-2 production code, full lib population (**73**):

| Mutant | Result | Killed by (first failing row) |
|---|---|---|
| M8 unanchored `split_once("://")` (round 1's form) | 2 red out of 73 | `…rejects_control_character_in_scheme_separator` (`abfss:<TAB>//…`), `…rejects_scheme_not_exact_lowercase_at_start` (`ABFSS://`) |
| M9 `rsplit_once("://")` | 3 red out of 73 | `…keeps_scheme_separator_inside_path`, plus both scheme tests |
| M10 case-insensitive anchor | 1 red out of 73 | `…rejects_scheme_not_exact_lowercase_at_start` (`ABFSS://`) |
| M11 `trim_start()` before the anchor | 1 red out of 73 | `…rejects_scheme_not_exact_lowercase_at_start` (` abfss://`) |
| M12 raw `location` in the anchor error message | 1 red out of 73 | `…rejects_control_character_in_scheme_separator` (`abfss:<LF>//…`, raw LF in message) |
| M1 authority ends only at `/` | 1 red out of 73 | `…query_or_fragment_right_after_authority_is_path_text` |
| M2 line-terminator check removed | 1 red out of 73 | `…rejects_java_line_terminators` |
| M3 no delimiter → whole rest | 2 red out of 73 | both root tests |
| M4 slice starts after the delimiter | 16 red out of 73 | every raw-suffix test (now including `…keeps_scheme_separator_inside_path`), `test_azdls_create_operator`, the lib.rs operator-cache test |
| M5, M5b, M5c, M5d drop one terminator | 1 red out of 73 each | `…rejects_java_line_terminators`, on that terminator's row |

Round 1's M6 (split on the first `:`) does not apply to the anchored form. M8 covers dropping the
anchor. After every run the file was restored and `cmp` passed.

## 5. Divergences and findings not fixed here

Round 1's item 1 (scheme case and leading whitespace) is closed by round 2; see §4.1.

1. **OpenDAL path normalization (named in row R131).** Java `ADLSLocation` strips exactly one
   leading `/` and keeps the rest raw. OpenDAL's `Operator` calls `normalize_path` before every
   request, on every OpenDAL backend: it trims whitespace, strips every leading `/` and collapses
   `//`. So `abfss://H//a//b` gives key `a/b` in the fork and `/a//b` in Java, and a path with
   leading or trailing whitespace also differs. This ledger makes no claim about Java's behaviour
   for the other backends.
2. **LF or tab in the authority (named in row R131, deferred).** Java's `[^/?#]+` keeps an LF or
   tab in the container or host name (`abfss://my<LF>fs@…` → container `my<LF>fs`). `url::Url`
   removes it, so the fork resolves a different filesystem. This unit does not change authority
   parsing. There is no test that pins today's fork result (`Ok`): it would pin a known
   divergence, and a later fix would have to delete it.
3. **Operator cache key (Critic S4-4, ledger only, not tested).** The operator cache key is the
   filesystem name alone (`lib.rs`, the `OpenDalStorage::Azdls` arm of `create_operator`). When
   `config.account_name` and `config.endpoint` are both `None`, `abfss://fs@acctA…` and then
   `abfss://fs@acctB…` would reuse acctA's operator, whose endpoint came from the first path.
   The Critic found this by reading the source; nobody ran it. Candidate for a separate unit.

## 6. Gates

| Gate | Exit |
|---|---|
| `cargo test -p iceberg-storage-opendal --all-features --lib` | 0 (73 passed) |
| `make check` (fmt, clippy `-D warnings`, taplo, machete, agent-artifact, matrix-anchor, comment-block, file-size) | 0 |
| `cargo check --workspace --no-default-features` | 0 |
| `typos` | 0 |
| `make check-matrix-anchors` | 0 |

Every cargo command ran under `taskset -c 16-31` with `CARGO_BUILD_JOBS=8` and
`CARGO_CACHE_AUTO_CLEAN_FREQUENCY=never`. Main's tree has no lock-align script tests;
they arrive with the lock-refresh branch.

The crate's integration targets (`tests/file_io_s3_test.rs`, `tests/file_io_gcs_test.rs`) need
Docker services. They do not touch Azure and were not run.
