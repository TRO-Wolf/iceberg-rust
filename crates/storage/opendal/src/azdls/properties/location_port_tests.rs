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

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use iceberg::ErrorKind;
use iceberg::io::Storage;
use opendal::raw::{HttpBody, HttpClient, HttpFetch};
use opendal::{Buffer, Operator};

use super::{AzureSasTokens, azdls_config_parse};
use crate::azdls::{AzureStoragePath, AzureStorageScheme};
use crate::utils::wire_test_support::{WireListener, plain_http_client, route_cached_operators};
use crate::{OpenDalStorage, OperatorCache};

const ACCOUNT_HOST: &str = "myaccount.dfs.core.windows.net";

const SHARED_KEY: &str = "c2hhcmVkLWtleS1mb3ItdGVzdHM=";

fn prop(key: impl Into<String>, value: impl Into<String>) -> (String, String) {
    (key.into(), value.into())
}

fn sas_token(host: &str, signature: &str) -> (String, String) {
    prop(
        format!("adls.sas-token.{host}"),
        format!("sv=2024-01-01&sig={signature}"),
    )
}

fn shared_key_props() -> [(String, String); 2] {
    [
        prop("adls.account-name", "myaccount"),
        prop("adls.account-key", SHARED_KEY),
    ]
}

fn storage_from_props(
    scheme: AzureStorageScheme,
    props: &[(String, String)],
) -> (OpenDalStorage, OperatorCache<AzureStoragePath>) {
    let props: HashMap<String, String> = props.iter().cloned().collect();
    let operator_cache = OperatorCache::default();
    let storage = OpenDalStorage::Azdls {
        configured_scheme: scheme,
        config: Arc::new(azdls_config_parse(props.clone()).expect("azure properties parse")),
        sas_tokens_by_host: AzureSasTokens::from_props(&props),
        operator_cache: operator_cache.clone(),
    };
    (storage, operator_cache)
}

#[derive(Clone, Default)]
struct RequestForwarder {
    request_heads: Arc<Mutex<Vec<String>>>,
    plain_http: Option<HttpClient>,
}

impl HttpFetch for RequestForwarder {
    async fn fetch(
        &self,
        mut request: http::Request<Buffer>,
    ) -> opendal::Result<http::Response<HttpBody>> {
        let header_lines: String = request
            .headers()
            .iter()
            .map(|(name, value)| {
                format!("{name}: {}\r\n", String::from_utf8_lossy(value.as_bytes()))
            })
            .collect();
        self.request_heads
            .lock()
            .expect("request forwarder lock is not poisoned")
            .push(format!(
                "{} {} {:?}\r\n{header_lines}",
                request.method(),
                request.uri(),
                request.version()
            ));
        let Some(plain_http) = &self.plain_http else {
            return Err(opendal::Error::new(
                opendal::ErrorKind::NotFound,
                "the request recorder sends no request",
            ));
        };
        let mut uri_parts = request.uri().clone().into_parts();
        uri_parts.scheme = Some(http::uri::Scheme::HTTP);
        *request.uri_mut() = http::Uri::from_parts(uri_parts).map_err(|error| {
            opendal::Error::new(opendal::ErrorKind::Unexpected, "rebuild the request uri")
                .set_source(error)
        })?;
        plain_http.fetch(request).await
    }
}

impl RequestForwarder {
    fn to_listeners(decoy: &WireListener) -> Self {
        Self {
            plain_http: Some(plain_http_client(&[ACCOUNT_HOST], decoy.address())),
            ..Self::default()
        }
    }

    fn request_heads(&self) -> Vec<String> {
        self.request_heads
            .lock()
            .expect("request forwarder lock is not poisoned")
            .clone()
    }

    fn request_lines(&self) -> Vec<String> {
        self.request_heads()
            .iter()
            .map(|head| head.lines().next().unwrap_or_default().to_string())
            .collect()
    }
}

fn route_locations(
    storage: &OpenDalStorage,
    operator_cache: &OperatorCache<AzureStoragePath>,
    forwarder: &RequestForwarder,
    locations: &[&str],
) -> Vec<Operator> {
    let operators = locations
        .iter()
        .map(|location| {
            storage
                .create_operator(location)
                .unwrap_or_else(|error| panic!("resolve {location:?}: {error}"))
                .0
        })
        .collect();
    route_cached_operators(operator_cache, &HttpClient::with(forwarder.clone()));
    operators
}

async fn stat_each(storage: &OpenDalStorage, locations: &[&str]) {
    for location in locations {
        let result = storage.metadata(location).await.map(|_| ());
        assert!(result.is_err(), "no listener has {location:?}: {result:?}");
    }
}

fn location_with(authority_suffix: &str, file: &str) -> String {
    format!("abfss://myfs@{ACCOUNT_HOST}{authority_suffix}/{file}")
}

fn head_line(file: &str, signature: Option<&str>) -> String {
    let sas = signature
        .map(|signature| format!("&sv=2024-01-01&sig={signature}"))
        .unwrap_or_default();
    format!("HEAD /myfs/{file}?action=getStatus{sas} HTTP/1.1")
}

#[tokio::test]
async fn test_location_port_reaches_the_endpoint_and_the_sas_host_for_every_scheme() {
    for (scheme, service) in [
        (AzureStorageScheme::Abfss, "dfs"),
        (AzureStorageScheme::Abfs, "dfs"),
        (AzureStorageScheme::Wasbs, "blob"),
        (AzureStorageScheme::Wasb, "blob"),
    ] {
        let host = format!("myaccount.{service}.core.windows.net");
        let (storage, operator_cache) = storage_from_props(scheme.clone(), &[
            sas_token(&format!("{host}:8443"), "port-token"),
            sas_token(&host, "portless-token"),
        ]);
        let location = format!("{scheme}://myfs@{host}:8443/a.parquet");
        let recorder = RequestForwarder::default();
        route_locations(&storage, &operator_cache, &recorder, &[location.as_str()]);

        stat_each(&storage, &[location.as_str()]).await;

        assert_eq!(
            recorder.request_lines(),
            [format!(
                "HEAD https://{ACCOUNT_HOST}:8443/myfs/a.parquet?action=getStatus&sv=2024-01-01&sig=port-token HTTP/1.1"
            )],
            "{location:?}"
        );
    }
}

#[tokio::test]
async fn test_location_port_text_is_kept_as_written() {
    let (storage, operator_cache) = storage_from_props(AzureStorageScheme::Abfss, &[
        sas_token(ACCOUNT_HOST, "portless-token"),
        sas_token(&format!("{ACCOUNT_HOST}:443"), "default-port-token"),
        sas_token(&format!("{ACCOUNT_HOST}:08443"), "leading-zero-token"),
        sas_token(&format!("{ACCOUNT_HOST}:8443"), "canonical-port-token"),
        sas_token(&format!("{ACCOUNT_HOST}:"), "empty-port-token"),
    ]);
    let cases = [
        (
            "",
            "https://myaccount.dfs.core.windows.net",
            "portless-token",
        ),
        (
            ":443",
            "https://myaccount.dfs.core.windows.net:443",
            "default-port-token",
        ),
        (
            ":08443",
            "https://myaccount.dfs.core.windows.net:08443",
            "leading-zero-token",
        ),
        (
            ":",
            "https://myaccount.dfs.core.windows.net",
            "empty-port-token",
        ),
    ];
    let locations: Vec<String> = cases
        .iter()
        .map(|(authority_suffix, _, _)| location_with(authority_suffix, "a.parquet"))
        .collect();
    let locations: Vec<&str> = locations.iter().map(String::as_str).collect();
    let recorder = RequestForwarder::default();
    route_locations(&storage, &operator_cache, &recorder, &locations);

    stat_each(&storage, &locations).await;

    let expected: Vec<String> = cases
        .iter()
        .map(|(_, origin, signature)| {
            format!(
                "HEAD {origin}/myfs/a.parquet?action=getStatus&sv=2024-01-01&sig={signature} HTTP/1.1"
            )
        })
        .collect();
    assert_eq!(recorder.request_lines(), expected);
    assert_eq!(cached_operator_count(&operator_cache), cases.len());
}

fn cached_operator_count(operator_cache: &OperatorCache<AzureStoragePath>) -> usize {
    operator_cache
        .inner
        .lock()
        .expect("operator cache lock is not poisoned")
        .len()
}

#[test]
fn test_location_port_that_java_and_the_url_crate_read_differently_is_data_invalid() {
    let (storage, _) = storage_from_props(AzureStorageScheme::Abfss, &[]);
    for (authority_suffix, message) in [
        (":84\t43", "Port has a character that is not an ASCII digit"),
        (":8443\n", "Port has a character that is not an ASCII digit"),
        (":abc", "Failed to parse url"),
        (":65536", "Failed to parse url"),
        (":99999", "Failed to parse url"),
        (":-1", "Failed to parse url"),
        (":+443", "Failed to parse url"),
    ] {
        let location = location_with(authority_suffix, "a.parquet");

        let error = storage
            .create_operator(&location)
            .expect_err("the port must fail closed");

        assert_eq!(error.kind(), ErrorKind::DataInvalid, "{location:?}");
        assert!(error.message().contains(message), "{location:?}: {error}");
    }
    let error = storage
        .create_operator(&"abfss://myfs@[::1]:8443/a.parquet")
        .expect_err("an IPv6 literal has no account name");
    assert_eq!(error.kind(), ErrorKind::DataInvalid, "{error}");
    assert!(error.message().contains("No account name"), "{error}");
}

#[tokio::test]
async fn test_location_port_routes_the_request_to_that_port_with_its_sas_token() {
    let port_listener = WireListener::start();
    let decoy = WireListener::start();
    let port = port_listener.address().port();
    let (storage, operator_cache) = storage_from_props(AzureStorageScheme::Abfss, &[
        sas_token(&format!("{ACCOUNT_HOST}:{port}"), "port-token"),
        sas_token(ACCOUNT_HOST, "portless-token"),
    ]);
    let ported = location_with(&format!(":{port}"), "a.parquet");
    let portless = location_with("", "b.parquet");
    let forwarder = RequestForwarder::to_listeners(&decoy);
    route_locations(&storage, &operator_cache, &forwarder, &[
        ported.as_str(),
        portless.as_str(),
    ]);

    stat_each(&storage, &[ported.as_str(), portless.as_str()]).await;

    assert_eq!(port_listener.request_lines(), [head_line(
        "a.parquet",
        Some("port-token")
    )]);
    assert_eq!(decoy.request_lines(), [head_line(
        "b.parquet",
        Some("portless-token")
    )]);
    assert!(
        forwarder.request_lines()[0].starts_with(&format!(
            "HEAD https://{ACCOUNT_HOST}:{port}/myfs/a.parquet?"
        )),
        "{:?}",
        forwarder.request_lines()
    );
}

#[tokio::test]
async fn test_portless_sas_token_is_not_sent_to_a_location_with_a_port() {
    let port_listener = WireListener::start();
    let decoy = WireListener::start();
    let port = port_listener.address().port();
    let mut props = shared_key_props().to_vec();
    props.push(sas_token(ACCOUNT_HOST, "portless-token"));
    let (storage, operator_cache) = storage_from_props(AzureStorageScheme::Abfss, &props);
    let ported = location_with(&format!(":{port}"), "a.parquet");
    let portless = location_with("", "b.parquet");
    let forwarder = RequestForwarder::to_listeners(&decoy);
    route_locations(&storage, &operator_cache, &forwarder, &[
        ported.as_str(),
        portless.as_str(),
    ]);

    stat_each(&storage, &[ported.as_str(), portless.as_str()]).await;

    assert_eq!(port_listener.request_lines(), [head_line(
        "a.parquet",
        None
    )]);
    assert_eq!(decoy.request_lines(), [head_line(
        "b.parquet",
        Some("portless-token")
    )]);
    let ported_head = &forwarder.request_heads()[0];
    assert!(
        ported_head
            .to_ascii_lowercase()
            .contains("\r\nauthorization: sharedkey myaccount:"),
        "{ported_head}"
    );
    assert!(!ported_head.contains("portless-token"), "{ported_head}");
}

#[tokio::test]
async fn test_two_ports_on_one_host_get_two_operators() {
    let first_listener = WireListener::start();
    let second_listener = WireListener::start();
    let decoy = WireListener::start();
    let first_port = first_listener.address().port();
    let second_port = second_listener.address().port();
    let (storage, operator_cache) =
        storage_from_props(AzureStorageScheme::Abfss, &shared_key_props());
    let first = location_with(&format!(":{first_port}"), "a.parquet");
    let second = location_with(&format!(":{second_port}"), "b.parquet");
    let first_again = location_with(&format!(":{first_port}"), "c.parquet");
    let forwarder = RequestForwarder::to_listeners(&decoy);
    let operators = route_locations(&storage, &operator_cache, &forwarder, &[
        first.as_str(),
        second.as_str(),
        first_again.as_str(),
    ]);

    stat_each(&storage, &[
        first.as_str(),
        second.as_str(),
        first_again.as_str(),
    ])
    .await;

    assert_eq!(cached_operator_count(&operator_cache), 2);
    assert!(!Arc::ptr_eq(operators[0].inner(), operators[1].inner()));
    assert!(Arc::ptr_eq(operators[0].inner(), operators[2].inner()));
    assert_eq!(first_listener.request_lines(), [
        head_line("a.parquet", None),
        head_line("c.parquet", None)
    ]);
    assert_eq!(second_listener.request_lines(), [head_line(
        "b.parquet",
        None
    )]);
    assert_eq!(decoy.request_lines(), Vec::<String>::new());
}

#[tokio::test]
async fn test_leading_zero_port_reaches_the_port_with_its_own_sas_token() {
    let port_listener = WireListener::start();
    let decoy = WireListener::start();
    let port = port_listener.address().port();
    let (storage, operator_cache) = storage_from_props(AzureStorageScheme::Abfss, &[
        sas_token(&format!("{ACCOUNT_HOST}:0{port}"), "leading-zero-token"),
        sas_token(&format!("{ACCOUNT_HOST}:{port}"), "canonical-port-token"),
        sas_token(ACCOUNT_HOST, "portless-token"),
    ]);
    let leading_zero = location_with(&format!(":0{port}"), "a.parquet");
    let canonical = location_with(&format!(":{port}"), "b.parquet");
    let forwarder = RequestForwarder::to_listeners(&decoy);
    route_locations(&storage, &operator_cache, &forwarder, &[
        leading_zero.as_str(),
        canonical.as_str(),
    ]);

    stat_each(&storage, &[leading_zero.as_str(), canonical.as_str()]).await;

    assert_eq!(port_listener.request_lines(), [
        head_line("a.parquet", Some("leading-zero-token")),
        head_line("b.parquet", Some("canonical-port-token"))
    ]);
    assert_eq!(decoy.request_lines(), Vec::<String>::new());
    assert!(
        forwarder.request_lines()[0].starts_with(&format!(
            "HEAD https://{ACCOUNT_HOST}:0{port}/myfs/a.parquet?"
        )),
        "{:?}",
        forwarder.request_lines()
    );
    assert_eq!(cached_operator_count(&operator_cache), 2);
}

#[tokio::test]
async fn test_global_sas_token_never_goes_to_a_location_with_a_port() {
    let (storage, operator_cache) = storage_from_props(AzureStorageScheme::Abfss, &[
        prop("adls.sas-token", "sv=2024-01-01&sig=global-token"),
        prop("adls.account-name", "myaccount"),
    ]);
    for authority_suffix in [":8443", ":443", ":"] {
        let location = location_with(authority_suffix, "a.parquet");
        let host = format!("{ACCOUNT_HOST}{authority_suffix}");

        let error = storage
            .create_operator(&location)
            .expect_err("the global SAS token must not reach a location with a port");

        assert_eq!(error.kind(), ErrorKind::DataInvalid, "{location:?}");
        let message = error.message();
        assert!(
            message.contains(&format!("adls.sas-token is not used for {host}.")),
            "{message}"
        );
        assert!(
            message.contains("It never goes to a location with a port."),
            "{message}"
        );
        assert!(
            message.contains(&format!(
                "If this token is for {host}, set adls.sas-token.{host} instead."
            )),
            "{message}"
        );
        assert!(!message.contains("global-token"), "{message}");
    }
    let portless = location_with("", "a.parquet");
    let recorder = RequestForwarder::default();
    route_locations(&storage, &operator_cache, &recorder, &[portless.as_str()]);

    stat_each(&storage, &[portless.as_str()]).await;

    assert!(
        recorder.request_lines()[0].contains("sig=global-token"),
        "{:?}",
        recorder.request_lines()
    );
}

#[tokio::test]
async fn test_account_key_without_account_name_fails_closed_for_a_location_with_a_port() {
    let (storage, operator_cache) = storage_from_props(AzureStorageScheme::Abfss, &[
        prop("adls.account-key", SHARED_KEY),
        sas_token(&format!("{ACCOUNT_HOST}:9443"), "port-token"),
    ]);
    for authority_suffix in [":8443", ":443"] {
        let location = location_with(authority_suffix, "a.parquet");

        let error = storage
            .create_operator(&location)
            .expect_err("the account key must not lose its account name");

        assert_eq!(error.kind(), ErrorKind::DataInvalid, "{location:?}");
        assert!(
            error.message().contains(&format!(
                "adls.account-key needs adls.account-name for {ACCOUNT_HOST}{authority_suffix}, \
                 because the location has a port."
            )),
            "{error}"
        );
    }
    let empty_port = location_with(":", "a.parquet");
    let portless = location_with("", "b.parquet");
    let with_sas_token = location_with(":9443", "c.parquet");
    let recorder = RequestForwarder::default();
    route_locations(&storage, &operator_cache, &recorder, &[
        empty_port.as_str(),
        portless.as_str(),
        with_sas_token.as_str(),
    ]);

    stat_each(&storage, &[
        empty_port.as_str(),
        portless.as_str(),
        with_sas_token.as_str(),
    ])
    .await;

    let heads = recorder.request_heads();
    for head in &heads[..2] {
        assert!(
            head.to_ascii_lowercase()
                .contains("\r\nauthorization: sharedkey myaccount:"),
            "{head}"
        );
    }
    assert!(heads[2].contains("sig=port-token"), "{}", heads[2]);
}
