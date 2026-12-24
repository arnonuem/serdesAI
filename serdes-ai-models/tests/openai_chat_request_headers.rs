//! `OpenAIChatModel::with_header` and `with_error_type_as_code`, checked on the
//! request a mock server receives and on the error it answers with.
#![cfg(feature = "openai")]

use reqwest::header::{HeaderMap, HeaderValue};
use serdes_ai_core::{ModelRequest, ModelSettings};
use serdes_ai_models::openai::OpenAIChatModel;
use serdes_ai_models::{Model, ModelError, ModelRequestParameters};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const SUCCESS: &str = r#"{"id":"c1","object":"chat.completion","created":1,"model":"gpt-test","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#;

async fn server(status: u16, body: &str) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(status).set_body_raw(body, "application/json"))
        .mount(&server)
        .await;
    server
}

fn messages() -> Vec<ModelRequest> {
    let mut request = ModelRequest::new();
    request.add_user_prompt("hello");
    vec![request]
}

/// One request, streaming or not; the stream body is not polled.
async fn send(model: &OpenAIChatModel, stream: bool) -> Result<(), ModelError> {
    let (settings, params) = (ModelSettings::default(), ModelRequestParameters::new());
    if stream {
        model
            .request_stream(&messages(), &settings, &params)
            .await
            .map(drop)
    } else {
        model
            .request(&messages(), &settings, &params)
            .await
            .map(drop)
    }
}

/// The headers of every request the server received, in order.
async fn received(server: &MockServer) -> Vec<HeaderMap> {
    server
        .received_requests()
        .await
        .expect("the mock server records requests")
        .into_iter()
        .map(|request| request.headers)
        .collect()
}

fn values(headers: &HeaderMap, name: &str) -> Vec<String> {
    headers
        .get_all(name)
        .iter()
        .map(|value| value.to_str().expect("an ASCII value").to_owned())
        .collect()
}

#[tokio::test]
async fn without_custom_headers_the_request_is_as_before() {
    let server = server(200, SUCCESS).await;
    let model = OpenAIChatModel::new("gpt-test", "test-key")
        .with_base_url(server.uri())
        .with_organization("org-1")
        .with_project("proj-1");

    for stream in [false, true] {
        send(&model, stream).await.expect("the request succeeds");
    }

    let requests = received(&server).await;
    assert_eq!(requests.len(), 2);
    for headers in &requests {
        assert_eq!(values(headers, "authorization"), ["Bearer test-key"]);
        assert_eq!(values(headers, "content-type"), ["application/json"]);
        assert_eq!(values(headers, "openai-organization"), ["org-1"]);
        assert_eq!(values(headers, "openai-project"), ["proj-1"]);
    }
}

#[tokio::test]
async fn with_header_reaches_both_request_kinds_and_the_last_value_wins() {
    let server = server(200, SUCCESS).await;
    let model = OpenAIChatModel::new("gpt-test", "test-key")
        .with_base_url(server.uri())
        .with_header("x-test", "1")
        .with_header("X-Test", "2");

    for stream in [false, true] {
        send(&model, stream).await.expect("the request succeeds");
    }

    for headers in &received(&server).await {
        assert_eq!(values(headers, "x-test"), ["2"]);
    }
}

#[tokio::test]
async fn with_header_replaces_library_and_client_headers() {
    let server = server(200, SUCCESS).await;
    let mut defaults = HeaderMap::new();
    defaults.insert("x-default", HeaderValue::from_static("client"));
    defaults.insert("x-kept", HeaderValue::from_static("kept"));
    let client = reqwest::Client::builder()
        .default_headers(defaults)
        .build()
        .expect("the client builds");
    let model = OpenAIChatModel::new("gpt-test", "test-key")
        .with_client(client)
        .with_base_url(server.uri())
        .with_header("x-default", "request")
        .with_header("authorization", "Bearer other");

    send(&model, false).await.expect("the request succeeds");

    let requests = received(&server).await;
    assert_eq!(values(&requests[0], "x-default"), ["request"]);
    assert_eq!(values(&requests[0], "x-kept"), ["kept"]);
    assert_eq!(values(&requests[0], "authorization"), ["Bearer other"]);
}

#[tokio::test]
async fn a_header_on_a_clone_stays_off_the_original() {
    let server = server(200, SUCCESS).await;
    let model = OpenAIChatModel::new("gpt-test", "test-key").with_base_url(server.uri());

    send(&model.clone().with_header("x-once", "1"), true)
        .await
        .expect("the request succeeds");
    send(&model, true).await.expect("the request succeeds");

    let requests = received(&server).await;
    assert_eq!(values(&requests[0], "x-once"), ["1"]);
    assert!(values(&requests[1], "x-once").is_empty());
}

#[tokio::test]
async fn an_invalid_header_fails_the_request_without_showing_its_value() {
    let server = server(200, SUCCESS).await;
    let model = OpenAIChatModel::new("gpt-test", "test-key").with_base_url(server.uri());

    let bad_value = model.clone().with_header("x-test", "private\nvalue");
    let bad_name = model.with_header("bad\nname", "private");
    for model in [bad_value, bad_name] {
        assert!(!format!("{model:?}").contains("private"));
        let error = send(&model, false)
            .await
            .expect_err("the header is invalid");
        assert!(
            matches!(error, ModelError::Configuration(_)),
            "got {error:?}"
        );
        let text = error.to_string();
        assert!(!text.contains("private"), "the value leaked: {text}");
        assert!(!text.contains('\n'), "more than one line: {text}");
    }
    assert!(received(&server).await.is_empty());
}

#[tokio::test]
async fn the_error_type_becomes_the_code_only_when_asked_for() {
    let typed = r#"{"error":{"message":"m","type":"busy_type","param":null,"code":null}}"#;
    let coded = r#"{"error":{"message":"m","type":"busy_type","param":null,"code":"own_code"}}"#;
    let cases = [
        (typed, false, None),
        (typed, true, Some("busy_type")),
        (coded, false, Some("own_code")),
        (coded, true, Some("own_code")),
    ];
    for (body, enabled, expected) in cases {
        let server = server(503, body).await;
        let model = OpenAIChatModel::new("gpt-test", "test-key")
            .with_base_url(server.uri())
            .with_error_type_as_code(enabled);
        for stream in [false, true] {
            match send(&model, stream).await {
                Err(ModelError::Api { message, code }) => {
                    assert_eq!(message, "m");
                    assert_eq!(code.as_deref(), expected, "enabled: {enabled}");
                }
                other => panic!("expected an API error, got {other:?}"),
            }
        }
    }
}
