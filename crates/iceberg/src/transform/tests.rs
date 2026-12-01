// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use std::sync::Arc;

use arrow_array::{ArrayRef, Date32Array, TimestampMicrosecondArray, TimestampNanosecondArray};
use chrono::{NaiveDate, NaiveDateTime};

use super::create_transform_function;
use crate::spec::{Datum, Transform};

const PRE_EPOCH_VALUES: [&str; 12] = [
    "1969-12-30 23:59:59.5",
    "1969-12-30 23:59:59.000001",
    "1969-12-30 23:59:59.999999",
    "1969-12-30 23:59:59",
    "1969-12-31 00:00:00",
    "1969-12-31 00:00:00.5",
    "1969-12-31 23:59:59.5",
    "1969-11-30 23:59:59.5",
    "1968-12-31 23:59:59.5",
    "1899-12-31 23:59:59.5",
    "1970-01-01 00:00:00",
    "1970-01-01 23:59:59.5",
];

fn micros(value: &str) -> i64 {
    NaiveDateTime::parse_from_str(value, "%Y-%m-%d %H:%M:%S%.f")
        .expect("timestamp text")
        .and_utc()
        .timestamp_micros()
}

fn calendar_day(value: &str) -> i32 {
    let date = NaiveDateTime::parse_from_str(value, "%Y-%m-%d %H:%M:%S%.f")
        .expect("timestamp text")
        .date();
    let epoch = NaiveDate::from_ymd_opt(1970, 1, 1).expect("epoch");
    i32::try_from((date - epoch).num_days()).expect("day fits i32")
}

fn day_of(array: ArrayRef) -> Vec<i32> {
    let days = create_transform_function(&Transform::Day)
        .expect("day transform")
        .transform(array)
        .expect("day of a timestamp array");
    days.as_any()
        .downcast_ref::<Date32Array>()
        .expect("day yields dates")
        .values()
        .to_vec()
}

fn day_literal(datum: Datum) -> Datum {
    create_transform_function(&Transform::Day)
        .expect("day transform")
        .transform_literal_result(&datum)
        .expect("day of a timestamp literal")
}

#[test]
fn test_day_floors_pre_epoch_timestamps_like_java() {
    let expected: Vec<i32> = PRE_EPOCH_VALUES.iter().map(|v| calendar_day(v)).collect();
    let values: Vec<i64> = PRE_EPOCH_VALUES.iter().map(|v| micros(v)).collect();
    let nanos: Vec<i64> = values.iter().map(|v| v * 1_000).collect();
    for array in [
        Arc::new(TimestampMicrosecondArray::from(values.clone())) as ArrayRef,
        Arc::new(TimestampMicrosecondArray::from(values.clone()).with_timezone("UTC")),
        Arc::new(TimestampNanosecondArray::from(nanos.clone())),
        Arc::new(TimestampNanosecondArray::from(nanos.clone()).with_timezone("UTC")),
    ] {
        assert_eq!(day_of(array), expected);
    }
    for ((value, micro), nano) in PRE_EPOCH_VALUES.iter().zip(&values).zip(&nanos) {
        let day = Datum::date(calendar_day(value));
        assert_eq!(day_literal(Datum::timestamp_micros(*micro)), day, "{value}");
        assert_eq!(
            day_literal(Datum::timestamptz_micros(*micro)),
            day,
            "{value}"
        );
        assert_eq!(day_literal(Datum::timestamp_nanos(*nano)), day, "{value}");
        assert_eq!(day_literal(Datum::timestamptz_nanos(*nano)), day, "{value}");
    }
}

#[test]
fn test_day_floors_year_one_and_the_i64_extremes() {
    let year_one = "0001-01-01 23:59:59.5";
    assert_eq!(
        day_literal(Datum::timestamptz_micros(micros(year_one))),
        Datum::date(calendar_day(year_one))
    );
    assert_eq!(
        day_literal(Datum::timestamp_micros(i64::MIN)),
        Datum::date(-106_751_992)
    );
    assert_eq!(
        day_literal(Datum::timestamp_micros(i64::MAX)),
        Datum::date(106_751_991)
    );
    assert_eq!(
        day_literal(Datum::timestamp_nanos(i64::MIN)),
        Datum::date(-106_752)
    );
}
