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

use std::error::Error as StdError;
use std::fmt::{self, Display, Formatter};

const REDACTED: &str = "REDACTED";

const URL_SCHEME_SEPARATOR: &str = "://";

const TRAILING_TEXT_PUNCTUATION: [char; 3] = [')', ',', ':'];

const MAX_SOURCE_DEPTH: usize = 16;

const ALLOWED_QUERY_PARAMETERS: [&str; 34] = [
    "api-version",
    "blockid",
    "blocklisttype",
    "comp",
    "copyid",
    "delimiter",
    "include",
    "marker",
    "maxresults",
    "prefix",
    "prevsnapshot",
    "restype",
    "rscc",
    "rscd",
    "rsce",
    "rscl",
    "rsct",
    "se",
    "si",
    "sip",
    "ske",
    "skoid",
    "sks",
    "skt",
    "sktid",
    "skv",
    "snapshot",
    "sp",
    "spr",
    "sr",
    "srt",
    "ss",
    "st",
    "sv",
];

#[derive(Debug)]
pub(crate) struct RedactedError {
    message: String,
    source: Option<Box<RedactedError>>,
}

impl RedactedError {
    pub(crate) fn new(error: &(dyn StdError + 'static)) -> Self {
        let mut messages = std::iter::successors(Some(error), |&level| level.source())
            .take(MAX_SOURCE_DEPTH)
            .map(|level| redact_url_query_values(&level.to_string()))
            .collect::<Vec<_>>()
            .into_iter()
            .rev();
        let mut redacted = Self {
            message: messages.next().unwrap_or_default(),
            source: None,
        };
        for message in messages {
            redacted = Self {
                message,
                source: Some(Box::new(redacted)),
            };
        }
        redacted
    }
}

impl Display for RedactedError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl StdError for RedactedError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        self.source
            .as_deref()
            .map(|source| source as &(dyn StdError + 'static))
    }
}

pub(crate) fn redact_url_query_values(text: &str) -> String {
    let mut redacted = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(separator) = rest.find(URL_SCHEME_SEPARATOR) {
        let body_start = separator + URL_SCHEME_SEPARATOR.len();
        redacted.push_str(&rest[..body_start]);
        let after_separator = &rest[body_start..];
        let body_end = after_separator
            .find(is_url_terminator)
            .unwrap_or(after_separator.len());
        let body = &after_separator[..body_end];
        let url_body = body.trim_end_matches(TRAILING_TEXT_PUNCTUATION);
        push_redacted_url_body(url_body, &mut redacted);
        redacted.push_str(&body[url_body.len()..]);
        rest = &after_separator[body_end..];
    }
    redacted.push_str(rest);
    redacted
}

fn is_url_terminator(character: char) -> bool {
    character.is_whitespace() || character.is_control() || matches!(character, '"' | '<' | '>')
}

fn push_redacted_url_body(url_body: &str, redacted: &mut String) {
    let (before_fragment, fragment) = match url_body.split_once('#') {
        Some((before_fragment, fragment)) => (before_fragment, Some(fragment)),
        None => (url_body, None),
    };
    match before_fragment.split_once('?') {
        Some((location, query)) => {
            redacted.push_str(location);
            redacted.push('?');
            for (index, parameter) in query.split('&').enumerate() {
                if index > 0 {
                    redacted.push('&');
                }
                push_redacted_query_parameter(parameter, redacted);
            }
        }
        None => redacted.push_str(before_fragment),
    }
    if let Some(fragment) = fragment {
        redacted.push('#');
        if !fragment.is_empty() {
            redacted.push_str(REDACTED);
        }
    }
}

fn push_redacted_query_parameter(parameter: &str, redacted: &mut String) {
    match parameter.split_once('=') {
        _ if parameter.is_empty() => {}
        Some((key, _)) if is_allowed_query_parameter(key) => redacted.push_str(parameter),
        Some((key, _)) => {
            redacted.push_str(key);
            redacted.push('=');
            redacted.push_str(REDACTED);
        }
        None if is_allowed_query_parameter(parameter) => redacted.push_str(parameter),
        None => redacted.push_str(REDACTED),
    }
}

fn is_allowed_query_parameter(key: &str) -> bool {
    ALLOWED_QUERY_PARAMETERS
        .iter()
        .any(|allowed| allowed.eq_ignore_ascii_case(key))
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;
    use std::fmt::{self, Display, Formatter};

    use super::{MAX_SOURCE_DEPTH, RedactedError, redact_url_query_values};
    use crate::utils::from_opendal_error;

    #[test]
    fn test_sas_signature_is_redacted_and_the_rest_of_the_url_is_kept() {
        assert_eq!(
            redact_url_query_values(
                "url: https://myaccount.dfs.core.windows.net/myfs/a.parquet?action=getStatus&sv=2024-01-01&se=2030-01-01T00%3A00%3A00Z&sp=r&sig=abc%2Bdef%3D, called: send"
            ),
            "url: https://myaccount.dfs.core.windows.net/myfs/a.parquet?action=REDACTED&sv=2024-01-01&se=2030-01-01T00%3A00%3A00Z&sp=r&sig=REDACTED, called: send"
        );
    }

    #[test]
    fn test_every_url_in_the_text_is_redacted() {
        assert_eq!(
            redact_url_query_values(
                "first https://a.example/p?sig=one then http://b.example:8080/q/r?sv=1&token=two (https://c.example/?Signature=three)"
            ),
            "first https://a.example/p?sig=REDACTED then http://b.example:8080/q/r?sv=1&token=REDACTED (https://c.example/?Signature=REDACTED)"
        );
    }

    #[test]
    fn test_text_around_a_url_keeps_its_punctuation() {
        assert_eq!(
            redact_url_query_values(
                "error sending request for url (https://h.example/p?sig=s1): client error (Connect)"
            ),
            "error sending request for url (https://h.example/p?sig=REDACTED): client error (Connect)"
        );
        assert_eq!(
            redact_url_query_values("context: { url: https://h.example/p?sig=s2, path: p }"),
            "context: { url: https://h.example/p?sig=REDACTED, path: p }"
        );
        assert_eq!(
            redact_url_query_values("headers: {\"location\": \"https://h.example/p?sig=s3\"}"),
            "headers: {\"location\": \"https://h.example/p?sig=REDACTED\"}"
        );
        assert_eq!(
            redact_url_query_values(
                "<Url>https://h.example/p?sig=s4</Url>\nnext https://h.example/p?sig=s5\tend"
            ),
            "<Url>https://h.example/p?sig=REDACTED</Url>\nnext https://h.example/p?sig=REDACTED\tend"
        );
    }

    #[test]
    fn test_an_encoded_ampersand_stays_inside_the_redacted_value() {
        assert_eq!(
            redact_url_query_values("https://h.example/p?sig=abc%26sv%3D2024-01-01&sv=2020-02-02"),
            "https://h.example/p?sig=REDACTED&sv=2020-02-02"
        );
    }

    #[test]
    fn test_a_parameter_without_a_value_is_redacted_unless_allowed() {
        assert_eq!(
            redact_url_query_values("https://h.example/p?bare-secret&comp&sig=&sv="),
            "https://h.example/p?REDACTED&comp&sig=REDACTED&sv="
        );
    }

    #[test]
    fn test_a_repeated_parameter_is_redacted_every_time() {
        assert_eq!(
            redact_url_query_values("https://h.example/p?sig=one&sv=1&sig=two&sv=2&&sig=three"),
            "https://h.example/p?sig=REDACTED&sv=1&sig=REDACTED&sv=2&&sig=REDACTED"
        );
    }

    #[test]
    fn test_a_fragment_is_redacted() {
        assert_eq!(
            redact_url_query_values("https://h.example/p?sv=1&sig=s1#access_token=t1 next"),
            "https://h.example/p?sv=1&sig=REDACTED#REDACTED next"
        );
        assert_eq!(
            redact_url_query_values("https://h.example/p#frag?sig=s2"),
            "https://h.example/p#REDACTED"
        );
        assert_eq!(
            redact_url_query_values("https://h.example/p#"),
            "https://h.example/p#"
        );
    }

    #[test]
    fn test_parameter_names_match_the_allowlist_without_regard_to_case() {
        assert_eq!(
            redact_url_query_values(
                "https://h.example/p?SV=1&Sp=r&MaxResults=5&API-VERSION=2&SIG=s1&Sig=s2&sIg=s3"
            ),
            "https://h.example/p?SV=1&Sp=r&MaxResults=5&API-VERSION=2&SIG=REDACTED&Sig=REDACTED&sIg=REDACTED"
        );
    }

    #[test]
    fn test_an_encoded_parameter_name_is_not_decoded_into_the_allowlist() {
        assert_eq!(
            redact_url_query_values("https://h.example/p?s%76=1&%73ig=s1"),
            "https://h.example/p?s%76=REDACTED&%73ig=REDACTED"
        );
    }

    #[test]
    fn test_secrets_of_other_backends_are_redacted_by_default() {
        assert_eq!(
            redact_url_query_values(
                "https://bucket.s3.us-east-1.amazonaws.com/k?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIDEXAMPLE%2F20240101%2Fus-east-1%2Fs3%2Faws4_request&X-Amz-Security-Token=session-token&X-Amz-Signature=s3-signature&prefix=k"
            ),
            "https://bucket.s3.us-east-1.amazonaws.com/k?X-Amz-Algorithm=REDACTED&X-Amz-Credential=REDACTED&X-Amz-Security-Token=REDACTED&X-Amz-Signature=REDACTED&prefix=k"
        );
        assert_eq!(
            redact_url_query_values(
                "https://storage.googleapis.com/b/o?X-Goog-Credential=gcs-credential&X-Goog-Signature=gcs-signature"
            ),
            "https://storage.googleapis.com/b/o?X-Goog-Credential=REDACTED&X-Goog-Signature=REDACTED"
        );
        assert_eq!(
            redact_url_query_values(
                "https://b.oss-cn-hangzhou.aliyuncs.com/o?OSSAccessKeyId=oss-key&Expires=1&Signature=oss-signature&security-token=oss-token"
            ),
            "https://b.oss-cn-hangzhou.aliyuncs.com/o?OSSAccessKeyId=REDACTED&Expires=REDACTED&Signature=REDACTED&security-token=REDACTED"
        );
        assert_eq!(
            redact_url_query_values(
                "https://sts.amazonaws.com/?Action=AssumeRoleWithWebIdentity&WebIdentityToken=web-identity-jwt&Version=2011-06-15"
            ),
            "https://sts.amazonaws.com/?Action=REDACTED&WebIdentityToken=REDACTED&Version=REDACTED"
        );
    }

    #[test]
    fn test_a_url_without_a_query_is_unchanged() {
        for text in [
            "https://myaccount.dfs.core.windows.net/myfs/a.parquet",
            "abfss://myfs@myaccount.dfs.core.windows.net/dir/a.parquet, next",
            "s3://bucket/key (https://h.example:443/p/q)",
            "https://h.example",
            "https://",
        ] {
            assert_eq!(redact_url_query_values(text), text);
        }
    }

    #[test]
    fn test_text_that_only_looks_like_a_url_is_unchanged() {
        for text in [
            "Unexpected (persistent) at stat => send http request",
            "path: dir/a.parquet?x=1&sig=not-a-url",
            "key=value&sig=no-scheme-separator",
            "http:/h.example/p?sig=one-slash",
            "ratio 1:2, list [a, b]",
            "",
        ] {
            assert_eq!(redact_url_query_values(text), text);
        }
        assert_eq!(
            redact_url_query_values("weird :// h?sig=after-a-space"),
            "weird :// h?sig=after-a-space"
        );
        assert_eq!(
            redact_url_query_values("bare ://h.example/p?sig=s1"),
            "bare ://h.example/p?sig=REDACTED"
        );
    }

    #[test]
    fn test_a_nested_url_in_a_value_is_redacted_with_the_value() {
        assert_eq!(
            redact_url_query_values("https://a.example/?redirect=https://b.example/?sv=1&sig=s1"),
            "https://a.example/?redirect=REDACTED&sig=REDACTED"
        );
    }

    #[test]
    fn test_non_ascii_text_is_kept_and_never_split_inside_a_character() {
        assert_eq!(
            redact_url_query_values("é https://h.example/ü/ß?sig=ñ秘密&sv=ü\u{a0}ü"),
            "é https://h.example/ü/ß?sig=REDACTED&sv=ü\u{a0}ü"
        );
    }

    #[test]
    fn test_redaction_is_idempotent() {
        let once = redact_url_query_values(
            "x (https://h.example/p?action=a&sv=1&sig=s1#f), y https://h.example/?k",
        );
        assert_eq!(redact_url_query_values(&once), once);
    }

    #[derive(Debug)]
    struct Level {
        text: String,
        source: Option<Box<Level>>,
    }

    impl Display for Level {
        fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
            f.write_str(&self.text)
        }
    }

    impl StdError for Level {
        fn source(&self) -> Option<&(dyn StdError + 'static)> {
            self.source
                .as_deref()
                .map(|source| source as &(dyn StdError + 'static))
        }
    }

    fn chain_of(depth: usize) -> Level {
        let mut level = Level {
            text: format!("level {} https://h.example/p?sig=s{}", depth - 1, depth - 1),
            source: None,
        };
        for index in (0..depth - 1).rev() {
            level = Level {
                text: format!("level {index} https://h.example/p?sig=s{index}"),
                source: Some(Box::new(level)),
            };
        }
        level
    }

    fn chain_texts(error: &(dyn StdError + 'static)) -> Vec<String> {
        std::iter::successors(Some(error), |&level| level.source())
            .map(ToString::to_string)
            .collect()
    }

    #[test]
    fn test_redacted_error_keeps_one_redacted_level_per_source() {
        let original = chain_of(3);
        let redacted = RedactedError::new(&original);

        assert_eq!(chain_texts(&redacted), vec![
            "level 0 https://h.example/p?sig=REDACTED",
            "level 1 https://h.example/p?sig=REDACTED",
            "level 2 https://h.example/p?sig=REDACTED",
        ]);
        let expected: Vec<String> = chain_texts(&original)
            .iter()
            .map(|text| redact_url_query_values(text))
            .collect();
        assert_eq!(chain_texts(&redacted), expected);
        let debug = format!("{redacted:?} {redacted:#?}");
        assert!(debug.contains("sig=REDACTED"), "{debug}");
        assert!(!debug.contains("sig=s"), "{debug}");
    }

    #[test]
    fn test_redacted_error_stops_at_the_source_depth_bound() {
        let original = chain_of(MAX_SOURCE_DEPTH + 4);
        let redacted = RedactedError::new(&original);

        let texts = chain_texts(&redacted);
        let deepest_kept = format!(
            "level {} https://h.example/p?sig=REDACTED",
            MAX_SOURCE_DEPTH - 1
        );
        assert_eq!(texts.len(), MAX_SOURCE_DEPTH);
        assert_eq!(texts.last(), Some(&deepest_kept));
    }

    const SAS_URL: &str = "https://myaccount.dfs.core.windows.net/myfs/a.parquet?action=getStatus&sv=2024-01-01&sig=s1";

    fn send_failure() -> opendal::Error {
        let transport = anyhow::anyhow!("tcp connect error: Connection refused")
            .context(format!("error sending request for url ({SAS_URL})"));
        opendal::Error::new(opendal::ErrorKind::Unexpected, "send http request")
            .with_operation("http_util::Client::send")
            .with_context("url", SAS_URL)
            .with_context("service", "azdls")
            .set_persistent()
            .set_source(transport)
    }

    fn without_backtrace(text: &str) -> &str {
        text.split("\nBacktrace:").next().unwrap_or_default()
    }

    #[test]
    fn test_converted_error_renders_as_the_original_with_only_query_values_redacted() {
        let original = iceberg::Error::new(
            iceberg::ErrorKind::Unexpected,
            "Failure in doing io operation",
        )
        .with_source(send_failure());
        let converted = from_opendal_error(send_failure());

        let original_display = format!("{original}");
        let original_debug = format!("{original:?}");
        assert!(original_display.contains("sig=s1"), "{original_display}");
        assert_eq!(
            format!("{converted}"),
            redact_url_query_values(&original_display)
        );
        assert_eq!(
            without_backtrace(&format!("{converted:?}")),
            redact_url_query_values(without_backtrace(&original_debug))
        );
        assert_eq!(chain_texts(&converted).len(), chain_texts(&original).len());
        assert_eq!(chain_texts(&converted).len(), 4);
    }
}
