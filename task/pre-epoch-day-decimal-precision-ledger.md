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

# PRE-EPOCH-DAY-PARTITION-1 and ICE-DECIMAL-WRITE-PRECISION-1 — the day transform floors, the day projection keeps old-value files, and the Parquet writer checks each wide decimal

**Date:** 2026-12-01. **Base:** fork `b6e578dc` (RePark's pin; fork `main` is ahead with unrelated work and is not taken). **Branch:** `fix/pre-epoch-day-decimal-precision`. **Model:** builder Claude Opus 5.5 (`claude-opus-5-5`). The RePark cards are `pre-epoch-day-partition-1-card-2026-11-21.md` and `ice-decimal-write-precision-1-card-2026-11-17.md`; one RePark pin bump carries both.

## Why

- **Day transform.** `Day::day_timestamp_micro` and `day_timestamp_nano` truncated the seconds toward zero and corrected with `v + 1`. A value before 1970 in the last second before midnight, with a fraction other than `.999999`, went to the next day: `1969-12-30 23:59:59.5` stored `1969-12-31`. Spark 4.1.2 with Iceberg 1.11.0 stores `1969-12-30`.
- **Projection.** The inclusive projection widened a pre-epoch day only for `timestamp`, so a `timestamptz` (Spark `TIMESTAMP`) predicate pruned files. The fixed transform moves new rows back one day, so a file written with the old value must still match. The strict projection had no widening, so a file written with the old value could count as fully matching a `>`, `>=` or `!=` predicate. RePark's metadata-only `DELETE` (`Table::can_delete_using_metadata`) and the residual evaluator read the strict projection.
- **Decimal.** The writer checked decimal precision only from the column bounds. Under metrics `none` or `counts`, or past the 100th column of a default table, a 39-digit value committed.

## Java evidence (Iceberg 1.11.0, `javap -c` of the runtime jar)

- `DateTimeUtil.convertMicros` for a negative value: `secs = floorDiv(micros, 1e6)`, `nanos = floorMod(micros + 1, 1e6) * 1000`, `ChronoUnit.DAYS.between(EPOCH, …) - 1`. That equals `floorDiv(micros, 86_400_000_000)`.
- `ProjectionUtil.fixInclusiveTimeProjection`: `LT` and `LT_EQ` with a negative literal `v` become `v + 1`; `EQ` becomes `IN (v, v + 1)`; `IN` adds `v + 1` for each negative member; `GT` and `GT_EQ` stay; `NOT_EQ` and `NOT_IN` project to nothing.
- `ProjectionUtil.fixStrictTimeProjection`: `GT` and `GT_EQ` with `v <= 0` become `v + 1`; `NOT_EQ` with `v < 0` becomes `NOT IN (v, v + 1)`; `NOT_IN` adds `v + 1` for each negative member; `EQ` and `IN` project to nothing; `LT` and `LT_EQ` stay.
- `Timestamps.project` and `projectStrict` apply the two fixes for every unit. `Dates.project` and `projectStrict` apply them for every unit except `DAY`.
- `DecimalUtil.toReusedFixLengthBytes` refuses `Cannot write value as decimal(%s,%s), too large: %s`.

## Clauses

| Clause | Statement | Verdict | Evidence |
|---|---|---|---|
| C-001 | The day transform over `timestamp`, `timestamptz`, `timestamp_ns` and `timestamptz_ns` is `floorDiv(value, unit per day)`, on arrays and literals | PROVEN | `transform/tests.rs::test_day_floors_pre_epoch_timestamps_like_java`, `test_day_floors_year_one_and_the_i64_extremes` |
| C-002 | The inclusive day projection over every timestamp type widens a pre-epoch literal as Java does, so a file with the old next-day value still matches `<`, `<=`, `=` and `IN`; `>` and `>=` need no widening | PROVEN | `transform/tests.rs::test_day_inclusive_projection_keeps_the_old_next_day_value` |
| C-003 | The strict day projection over every timestamp type applies Java's strict fix, so a file with the old value never counts as fully matching | PROVEN | `transform/tests.rs::test_day_strict_projection_excludes_the_old_next_day_value`; `expr/visitors/strict_projection.rs::test_strict_projection_negative_day` now expects Java's strict values for the four timestamp columns |
| C-004 | `day` over `date` is the identity and is not widened | PROVEN | `transform/tests.rs::test_day_projection_over_date_is_not_widened` |
| C-005 | The Parquet writer refuses a `decimal(p,s)` value with more than `p` digits when `p` is above 18, under every metrics mode, at every column position and inside structs and lists, naming the column and the declared type | PROVEN | `writer/file_writer/decimal_precision/tests.rs` (seven tests) |
| C-006 | Precision 18 and below keeps the bounds-only check: Spark 4.1.2 with Iceberg 1.11.0 commits an out-of-precision `decimal(10,2)` or `decimal(18,4)` value | PROVEN | `decimal_precision/tests.rs::test_long_and_int_backed_precisions_are_not_checked`; the Spark measurement is RePark's verifier grid (grid A) |

## Divergences kept

- **Hour, month and year.** Java widens the inclusive projection for `hour` and the strict projection for every unit. The fork widens the inclusive projection for `year` and `month` and the strict projection for `day` only. The fork's `hour`, `month` and `year` transforms always floored, so no file this fork wrote holds an old value for them; only a file from Iceberg Java before its own fix could.
- **ORC and Avro.** The per-value decimal check runs on the Parquet path only.
