# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
from concurrent.futures import Future
from typing import Any

import pytest
from fastapi.testclient import TestClient

from trtmc_server.app import _SATURATION_ROUTES, ServerConfig, create_app
from trtmc_server.errors import (
    ModelNotFoundError,
    WorkerRequestTooLargeError,
    WorkerSaturatedError,
)


class FakeSession:
    def __init__(
        self,
        requests: list[tuple[str, dict[str, Any]]],
        request_error: Exception | None,
    ) -> None:
        self.requests = requests
        self.request_error = request_error
        self.closed = False

    def submit(self, operation: str, payload: dict[str, Any]) -> Future[Any]:
        self.requests.append((operation, payload))
        result: Future[Any] = Future()
        if self.request_error is not None:
            result.set_exception(self.request_error)
        else:
            result.set_result(
                {
                    "text": "Paris",
                    "completion_tokens": 1,
                    "setup_ms": 1.0,
                    "prefill_ms": 2.0,
                    "decode_ms": 3.0,
                }
            )
        return result

    def close(self) -> None:
        self.closed = True


class FakeRegistry:
    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.started = False
        self.saturated = False
        self.request_error: Exception | None = None

    def start(self) -> None:
        self.started = True

    def close(self) -> None:
        self.started = False

    def status(self) -> dict[str, Any]:
        return {
            "ready": self.started,
            "degraded": False,
            "models": {
                "test/model": {
                    "ready_replicas": 1,
                    "idle_replicas": 1,
                }
            },
        }

    def models(self) -> list[dict[str, Any]]:
        return [
            {
                "id": "test/model",
                "object": "model",
                "created": 1,
                "owned_by": "tensorrt-model-connect",
            }
        ]

    def supports_streaming(self, model: str) -> bool:
        return False

    def supports(self, model: str, capability: str) -> bool:
        if model != "test/model":
            raise ModelNotFoundError(model)
        return capability == "text_conversation" and getattr(self, "conversation", False)

    def max_tokens(self, model: str, hard_cap: int) -> int:
        if model != "test/model":
            raise ModelNotFoundError(model)
        return min(17, hard_cap)

    def acquire(self, model: str) -> FakeSession:
        if model != "test/model":
            raise ModelNotFoundError(model)
        if self.saturated:
            raise WorkerSaturatedError("busy")
        return FakeSession(self.requests, self.request_error)


def make_client(registry: FakeRegistry) -> TestClient:
    app = create_app(
        registry,  # type: ignore[arg-type]
        ServerConfig(
            max_body_bytes=4096,
            max_prompt_bytes=1024,
            max_generation_tokens=64,
        ),
    )
    return TestClient(app)


def test_real_prompt_and_native_output_identity_survive_http(tmp_path):
    import hashlib

    registry = FakeRegistry()
    path = tmp_path / "records.jsonl"
    prompt = "  first\nsecond\u2028third\u0085fourth  "
    app = create_app(registry, ServerConfig(max_body_bytes=4096, max_prompt_bytes=1024,
                                            max_generation_tokens=64, records=path))
    with TestClient(app) as client:
        response = client.post("/v1/completions", json={"model": "test/model", "prompt": prompt},
                               headers={"X-Request-ID": "original-corpus-row"})
        assert response.status_code == 200 and response.json()["choices"][0]["text"] == "Paris"
    assert registry.requests[0][1]["prompt"] == prompt
    row, = [json.loads(line) for line in path.read_text().split("\n") if line]
    assert row["request_id"] == "original-corpus-row"
    assert row["prompt_sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
    assert row["prompt_bytes"] == len(prompt.encode())
    assert row["completion_sha256"] == hashlib.sha256(b"Paris").hexdigest()
    assert "prompt" not in row and "text" not in row


def test_history_forwards_typed_roles_and_content_without_a_client_template(tmp_path):
    import hashlib

    registry = FakeRegistry()
    registry.conversation = True
    path = tmp_path / "records.jsonl"
    messages = [{"role": "system", "content": "  system\n"},
                {"role": "user", "content": "Remember ORCHID."},
                {"role": "assistant", "content": "OK\u2028"},
                {"role": "user", "content": "What word?"}]
    app = create_app(registry, ServerConfig(max_body_bytes=4096, max_prompt_bytes=1024,
                                          max_generation_tokens=64, records=path))
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json={"model": "test/model", "messages": messages})
    assert response.status_code == 200
    operation, payload = registry.requests[0]
    assert operation == "converse" and payload["messages"] == messages
    assert "prompt" not in payload and "use_chat_template" not in payload["config"]
    row, = [json.loads(line) for line in path.read_text().split("\n") if line]
    assert row["conversation_sha256"] == hashlib.sha256(json.dumps(
        messages, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    assert row["conversation_roles"] == ["system", "user", "assistant", "user"]
    assert "messages" not in row and row["native_operation"] == "converse"


def test_history_rejects_unsupported_models_streaming_and_full_history_limits():
    registry = FakeRegistry()
    messages = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "answer"},
                {"role": "user", "content": "last"}]
    with make_client(registry) as client:
        assert client.post("/v1/chat/completions", json={"model": "test/model", "messages": messages}).status_code == 400
        registry.conversation = True
        assert client.post("/v1/chat/completions", json={"model": "test/model", "messages": messages, "stream": True}).status_code == 400
        messages[0]["content"] = "x" * 2048
        assert client.post("/v1/chat/completions", json={"model": "test/model", "messages": messages}).status_code == 413
    assert registry.requests == []


def test_completion_and_chat_keep_model_semantics_in_worker(caplog: Any) -> None:
    registry = FakeRegistry()
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    with make_client(registry) as client:
        completion = client.post(
            "/v1/completions",
            json={"model": "test/model", "prompt": "Capital?", "temperature": 0},
        )
        assert completion.status_code == 200
        assert completion.json()["choices"][0]["text"] == "Paris"
        assert completion.json()["usage"]["completion_tokens"] == 1
        completion_request_id = completion.headers["x-request-id"]

        chat = client.post(
            "/v1/chat/completions",
            json={
                "model": "test/model",
                "messages": [
                    {"role": "system", "content": "Be brief"},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Cap"},
                            {"type": "text", "text": "ital?"},
                        ],
                    },
                ],
                "max_completion_tokens": 8,
            },
        )
        assert chat.status_code == 200
        config = registry.requests[-1][1]["config"]
        assert config["use_chat_template"] is True
        assert config["system_prompt"] == "Be brief"
        assert config["max_new_tokens"] == 8
        assert registry.requests[-1][1]["prompt"] == "Capital?"

    request_logs = [
        json.loads(record.message)
        for record in caplog.records
        if record.name == "uvicorn.error" and '"event":"http_request"' in record.message
    ]
    completion_log = next(
        record for record in request_logs if record["request_id"] == completion_request_id
    )
    assert completion_log["route"] == "/v1/completions"
    assert completion_log["status"] == 200
    assert completion_log["duration_seconds"] >= 0
    assert "Capital?" not in json.dumps(request_logs)


def test_streaming_chat_uses_openai_sse_shape() -> None:
    registry = FakeRegistry()
    with make_client(registry) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test/model",
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "Capital?"}],
                    }
                ],
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [event for event in response.text.split("\n\n") if event]
    assert events[-1] == "data: [DONE]"
    chunks = [json.loads(event.removeprefix("data: ")) for event in events[:-1]]
    assert chunks[0]["object"] == "chat.completion.chunk"
    assert chunks[0]["choices"][0]["delta"] == {
        "role": "assistant",
        "content": "Paris",
    }
    assert chunks[1]["choices"][0]["delta"] == {}
    assert chunks[1]["choices"][0]["finish_reason"] is None
    assert chunks[2]["choices"] == []
    assert chunks[2]["usage"]["completion_tokens"] == 1
    assert registry.requests[-1][1]["prompt"] == "Capital?"


def test_streaming_completion_and_stream_options_validation() -> None:
    registry = FakeRegistry()
    with make_client(registry) as client:
        streamed = client.post(
            "/v1/completions",
            json={"model": "test/model", "prompt": "Capital?", "stream": True},
        )
        invalid = client.post(
            "/v1/completions",
            json={
                "model": "test/model",
                "prompt": "Capital?",
                "stream_options": {"include_usage": True},
            },
        )

    assert streamed.status_code == 200
    assert '"object":"text_completion"' in streamed.text
    assert '"text":"Paris"' in streamed.text
    assert streamed.text.endswith("data: [DONE]\n\n")
    assert invalid.status_code == 400
    assert invalid.json()["error"]["param"] == "stream_options"


def test_chat_rejects_non_text_content_blocks() -> None:
    registry = FakeRegistry()
    with make_client(registry) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test/model",
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": "file:///tmp/x"}}],
                    }
                ],
            },
        )

    assert response.status_code == 400
    assert response.json()["error"]["param"] in {"str", "type", "text"}
    assert registry.requests == []


def test_validation_overload_and_metrics_are_explicit() -> None:
    registry = FakeRegistry()
    with make_client(registry) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 200
        unknown = client.post(
            "/v1/completions",
            json={"model": "test/model", "prompt": "x", "unknown": True},
        )
        assert unknown.status_code == 400
        assert unknown.json()["error"]["param"] == "unknown"

        missing = client.post(
            "/v1/completions",
            json={"model": "missing/model", "prompt": "x"},
        )
        assert missing.status_code == 404

        oversized = client.post(
            "/v1/completions",
            headers={"Content-Length": "5000"},
            content=b"{}",
        )
        assert oversized.status_code == 413

        registry.saturated = True
        busy = client.post(
            "/v1/completions",
            json={"model": "test/model", "prompt": "x"},
        )
        assert busy.status_code == 429
        assert busy.headers["retry-after"] == "1"
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert (
            'trtmc_server_requests_total{model="test/model",route="/v1/completions",status="429"} 1'
            in metrics.text
        )
        assert (
            'trtmc_server_requests_total{model="",route="/v1/completions",status="404"} 1'
            in metrics.text
        )
        assert "missing/model" not in metrics.text


def test_saturation_series_exist_at_zero_before_the_first_rejection() -> None:
    class TextRegistry(FakeRegistry):
        def supports(self, model: str, capability: str) -> bool:
            return super().supports(model, capability) or capability == "text_generation"

    registry = TextRegistry()
    series = 'trtmc_server_requests_total{{model="test/model",route="{}",status="429"}} {}'
    with make_client(registry) as client:
        before = client.get("/metrics").text
        for route in ("/v1/completions", "/v1/chat/completions", "/v1/responses"):
            assert series.format(route, 0) in before
        assert before.count('status="429"') == 3

        registry.saturated = True
        for route, body in (
            ("/v1/completions", {"prompt": "x"}),
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]}),
            ("/v1/responses", {"input": "x"}),
        ):
            assert client.post(route, json={"model": "test/model", **body}).status_code == 429
            assert series.format(route, 1) in client.get("/metrics").text


def test_saturation_routes_are_served_by_the_app() -> None:
    paths = make_client(FakeRegistry()).app.openapi()["paths"]  # type: ignore[attr-defined]
    for routes in _SATURATION_ROUTES.values():
        for route in routes:
            assert "post" in paths[route]


def test_unregistered_names_rejected_before_lookup_do_not_create_metric_series() -> None:
    with make_client(FakeRegistry()) as client:
        for index in range(3):
            response = client.post(
                "/v1/completions",
                json={"model": f"unregistered-{index}", "prompt": "x", "n": 2},
            )
            assert response.status_code == 400
        known = client.post(
            "/v1/completions",
            json={"model": "test/model", "prompt": "x", "n": 2},
        )
        assert known.status_code == 400
        text = client.get("/metrics").text
    assert "unregistered-" not in text
    assert 'requests_total{model="",route="/v1/completions",status="400"} 3' in text
    assert 'requests_total{model="test/model",route="/v1/completions",status="400"} 1' in text


def test_completed_request_reports_duration_histograms_for_its_model() -> None:
    with make_client(FakeRegistry()) as client:
        before = client.get("/metrics").text
        assert 'inference_duration_seconds_count{model="test/model"} 0' in before
        response = client.post("/v1/completions", json={"model": "test/model", "prompt": "x"})
        assert response.status_code == 200
        text = client.get("/metrics").text
    for name in ("queue", "inference", "task_setup", "task_prefill", "task_decode"):
        assert f'trtmc_server_{name}_duration_seconds_count{{model="test/model"}} 1' in text
    # The fake worker reports prefill_ms=2.0.
    prefill = "trtmc_server_task_prefill_duration_seconds"
    assert f'{prefill}_bucket{{model="test/model",le="0.001"}} 0' in text
    assert f'{prefill}_bucket{{model="test/model",le="0.0025"}} 1' in text
    assert f'{prefill}_sum{{model="test/model"}} 0.002' in text


def test_worker_request_too_large_returns_413_and_finishes_metrics() -> None:
    registry = FakeRegistry()
    registry.request_error = WorkerRequestTooLargeError("private serialized size")
    with make_client(registry) as client:
        response = client.post(
            "/v1/completions",
            json={"model": "test/model", "prompt": "x"},
        )
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "request_too_large"
        assert "private serialized size" not in response.text

        metrics = client.get("/metrics")
        assert 'model="test/model",route="/v1/completions",status="413"' in metrics.text
        assert "trtmc_server_active_requests 0" in metrics.text


@pytest.mark.parametrize("route", ["/v1/completions", "/v1/chat/completions"])
@pytest.mark.parametrize("value", ["1e400", "Infinity", '"Infinity"'])
def test_nonfinite_temperature_is_rejected_before_worker_acquisition(route: str, value: str) -> None:
    registry = FakeRegistry()
    registry.saturated = True
    payload = {"model": "test/model"}
    if route == "/v1/completions":
        payload["prompt"] = "Capital?"
    else:
        payload["messages"] = [{"role": "user", "content": "Capital?"}]
    body = json.dumps(payload)[:-1] + ', "temperature": ' + value + '}'
    with make_client(registry) as client:
        invalid = client.post(route, content=body, headers={"content-type": "application/json"})
        assert invalid.status_code == 400
        assert invalid.json()["error"]["param"] == "temperature"
        assert registry.requests == []
        registry.saturated = False
        valid = client.post(route, json={**payload, "temperature": 0.0})
        assert valid.status_code == 200
        assert registry.requests[-1][1]["config"]["temperature"] == 0.0


@pytest.mark.parametrize("surrogate", ["\ud800", "\udfff"])
@pytest.mark.parametrize("location", ["prompt", "user", "system", "text_part"])
def test_surrogate_input_is_rejected_before_worker_acquisition(surrogate, location):
    registry = FakeRegistry()
    registry.saturated = True
    payload = {"model": "test/model"}
    route = "/v1/completions" if location == "prompt" else "/v1/chat/completions"
    if location == "prompt":
        payload["prompt"] = surrogate
    else:
        content = [{"type": "text", "text": surrogate}] if location == "text_part" else surrogate
        payload["messages"] = [{"role": "user", "content": content}]
        if location == "system":
            payload["messages"] = [
                {"role": "system", "content": surrogate},
                {"role": "user", "content": "Capital?"},
            ]
    with make_client(registry) as client:
        invalid = client.post(route, content=json.dumps(payload),
                              headers={"content-type": "application/json"})
        assert invalid.status_code == 400
        assert invalid.json()["error"]["type"] == "invalid_request_error"
        assert registry.requests == []
        registry.saturated = False
        valid = client.post("/v1/completions", content=json.dumps({
            "model": "test/model", "prompt": "\U0001f600",
        }), headers={"content-type": "application/json"})
        assert valid.status_code == 200
        assert registry.requests[-1][1]["prompt"] == "\U0001f600"
