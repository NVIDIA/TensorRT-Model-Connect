# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
import hashlib
import json
import threading
from pathlib import Path

import pytest

pytest.importorskip("fastapi")  # the serving extra (apps/perf_serving/requirements.txt)

from fastapi.testclient import TestClient  # noqa: E402

from trtmc_perf_serving.app import Lane, Saturated, ServingConfig, create_app  # noqa: E402
from trtmc_perf_serving.backends.base import BackendError, BackendUnavailable, Invocation  # noqa: E402


class FakeBackend:
    def __init__(self, operation="classify", fail=None, gate=None):
        self.operation = operation
        self.requests = []
        self.fail = fail
        self.gate = gate

    def describe(self):
        return {"backend": "fake", "operation": self.operation}

    def invoke(self, request, artifact_base):
        if self.gate is not None:
            self.gate.wait(5)
        if self.fail:
            raise self.fail
        files = {key: Path(value).read_bytes() for key, value in request.items() if key.endswith("_path")}
        self.requests.append({"request": dict(request), "files": files})
        # Like the worker, write an output artifact next to artifact_base.
        artifact_base.with_suffix(".audio.1.wav").write_bytes(b"wav")
        if self.operation == "generate":
            return Invocation({"text": getattr(self, "text", "out"), "output_tokens": 3}, 12.5, {"prompt_tokens": 5})
        if self.operation == "segment":
            return Invocation({"mask": list(range(100)), "classes": [1, 2]}, 4.0)
        return Invocation({"shape": [1, 1000]}, 4.0)

    def close(self):
        pass


def client_for(tmp_path, backend, **config):
    config = ServingConfig(base_request={"image_path": "/base.png", "top_k": 5}, records=tmp_path / "records.jsonl",
                           scratch=tmp_path / "scratch", **config)
    return TestClient(create_app(backend, config)), config


@pytest.mark.parametrize("count", [True, False, 1.0, 1.5, "1.5", None, [], {}, "invalid", 2])
def test_completion_rejects_invalid_choice_counts_before_dispatch(tmp_path, count):
    backend = FakeBackend("generate")
    client, _ = client_for(tmp_path, backend)

    response = client.post("/v1/completions", json={"prompt": "hello", "n": count})

    assert response.status_code == 400
    assert backend.requests == []


@pytest.mark.parametrize("count", [1, "1"])
def test_completion_accepts_one_choice(tmp_path, count):
    backend = FakeBackend("generate")
    client, _ = client_for(tmp_path, backend)

    response = client.post("/v1/completions", json={"prompt": "hello", "n": count})

    assert response.status_code == 200
    assert len(backend.requests) == 1


def test_task_route_merges_base_request_materializes_files_and_records_request_id(tmp_path):
    backend = FakeBackend()
    client, config = client_for(tmp_path, backend)
    body = {"request": {"image_path": {"$file": {"suffix": ".png", "b64": base64.b64encode(b"img").decode()}}}}

    response = client.post("/v1/tasks/classify", json=body, headers={"X-Request-ID": "req-1"})

    assert response.status_code == 200
    assert response.headers["x-request-id"] == "req-1"
    assert response.headers["server-timing"] == "model;dur=4.000"
    payload = response.json()
    assert payload["trtmc_timing"]["model_call_ms"] == 4.0
    assert payload["trtmc_observation"] == {"shape": [1, 1000]}
    assert payload["text"] == "classify"
    assert backend.requests[0]["request"]["top_k"] == 5
    assert backend.requests[0]["files"]["image_path"] == b"img"
    record = json.loads(config.records.read_text())
    assert record["request_id"] == "req-1" and record["timing"]["model_call_ms"] == 4.0
    assert not (config.scratch / "req-1").exists()  # artifacts are not kept by default


def test_task_route_serves_media_store_references_from_its_own_store(tmp_path):
    from trtmc_perf_serving.files import store_media

    store = tmp_path / "store"
    backend = FakeBackend()
    client, config = client_for(tmp_path, backend, media_root=store)
    body = {"request": {"image_path": store_media(store, b"stored", ".png")}}

    response = client.post("/v1/tasks/classify", json=body, headers={"X-Request-ID": "req-ref"})

    assert response.status_code == 200
    assert backend.requests[0]["files"]["image_path"] == b"stored"
    assert not (config.scratch / "req-ref").exists()


def test_task_route_rejects_a_media_reference_the_server_cannot_resolve(tmp_path):
    from trtmc_perf_serving.files import FILE_KEY

    backend = FakeBackend()
    reference = {FILE_KEY: {"suffix": ".png", "sha256": "ab" * 32}}
    for config in ({}, {"media_root": tmp_path / "empty-store"}):
        client, _ = client_for(tmp_path, backend, **config)

        response = client.post("/v1/tasks/classify", json={"request": {"image_path": reference}})

        assert response.status_code == 400 and "media" in response.json()["error"]["message"]
    assert backend.requests == []


@pytest.mark.parametrize("payload", [{"image_path": "/etc/hostname"},
                                     {"image_paths": ["/etc/hostname"]},
                                     {"inputs": {"audio_path": "../secret.wav"}}])
def test_task_route_rejects_server_paths_from_clients(tmp_path, payload):
    backend = FakeBackend()
    client, config = client_for(tmp_path, backend)

    response = client.post("/v1/tasks/classify", json={"request": payload})

    assert response.status_code == 400 and "$file" in response.json()["error"]["message"]
    assert backend.requests == []


@pytest.mark.parametrize("request_id", ["..", ".", ".hidden"])
def test_request_id_cannot_name_a_directory_outside_scratch(tmp_path, request_id):
    sentinel = tmp_path / "keep.txt"
    sentinel.write_text("keep")
    client, config = client_for(tmp_path, FakeBackend())
    body = {"request": {"image_path": {"$file": {"suffix": ".png", "b64": base64.b64encode(b"img").decode()}}}}

    response = client.post("/v1/tasks/classify", json=body, headers={"X-Request-ID": request_id})

    assert response.status_code == 200
    assert response.headers["x-request-id"] != request_id
    assert sentinel.read_text() == "keep" and not (tmp_path / "inputs").exists()


def test_routes_for_other_operations_are_not_served(tmp_path):
    client, _ = client_for(tmp_path, FakeBackend("classify"))
    assert client.post("/v1/completions", json={"prompt": "x"}).status_code == 404
    assert client.post("/v1/tasks/detect", json={"request": {}}).status_code == 400


def test_backend_rejection_and_bad_body_map_to_client_errors(tmp_path):
    client, _ = client_for(tmp_path, FakeBackend(fail=BackendError("bad image")))
    rejected = client.post("/v1/tasks/classify", json={"request": {}})
    assert rejected.status_code == 422 and "bad image" in rejected.json()["error"]["message"]
    assert client.post("/v1/tasks/classify", json={"unexpected": 1}).status_code == 400


def test_long_arrays_are_compacted_unless_full_observations(tmp_path):
    client, config = client_for(tmp_path, FakeBackend("segment"))
    image = {"$file": {"suffix": ".png", "b64": base64.b64encode(b"img").decode()}}
    compacted = client.post("/v1/tasks/segment", json={"request": {"image_path": image}}).json()
    assert compacted["trtmc_observation"] == {"mask": {"$array_length": 100}, "classes": [1, 2]}
    assert json.loads(config.records.read_text())["observation"]["mask"] == {"$array_length": 100}

    full_client, _ = client_for(tmp_path / "full", FakeBackend("segment"), full_observations=True)
    full = full_client.post("/v1/tasks/segment", json={"request": {"image_path": image}}).json()
    assert full["trtmc_observation"]["mask"] == list(range(100))


def test_a_backend_that_stops_serving_says_why_on_every_later_request(tmp_path):
    client, _ = client_for(tmp_path, FakeBackend(fail=BackendUnavailable("torch.compile reference failed: X")))
    first = client.post("/v1/tasks/classify", json={"request": {}})
    assert first.status_code == 503 and "torch.compile reference failed: X" in first.json()["error"]["message"]
    later = client.post("/v1/tasks/classify", json={"request": {}})
    assert later.status_code == 503 and later.json()["error"]["message"].endswith("torch.compile reference failed: X")
    ready = client.get("/health/ready")
    assert ready.status_code == 503 and ready.json() == {"status": "unavailable",
                                                        "reason": "torch.compile reference failed: X"}


def test_a_call_queued_when_the_backend_stops_serving_never_reaches_it(tmp_path):
    import asyncio

    import httpx

    started, release, calls = threading.Event(), threading.Event(), []

    class Stopping(FakeBackend):
        def invoke(self, request, artifact_base):
            calls.append(request)
            started.set()
            release.wait(5)
            raise BackendUnavailable("torch.compile reference failed: X")

    config = ServingConfig(base_request={}, records=tmp_path / "records.jsonl", scratch=tmp_path / "scratch")
    app = create_app(Stopping(), config)

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://serving") as client:
            first = asyncio.create_task(client.post("/v1/tasks/classify", json={"request": {}}))
            while not started.is_set():
                await asyncio.sleep(0.01)
            second = asyncio.create_task(client.post("/v1/tasks/classify", json={"request": {}}))
            await asyncio.sleep(0.2)  # the second call waits in the lane behind the first
            release.set()
            return await first, await second

    first, second = asyncio.run(scenario())
    assert len(calls) == 1 and first.status_code == second.status_code == 503
    assert second.json()["error"]["message"].endswith("torch.compile reference failed: X")


def test_unexpected_backend_failure_is_500_with_request_id(tmp_path):
    client, _ = client_for(tmp_path, FakeBackend(fail=KeyError("prompt")))
    response = client.post("/v1/tasks/classify", json={"request": {}}, headers={"X-Request-ID": "req-9"})
    assert response.status_code == 500
    assert response.headers["x-request-id"] == "req-9"
    assert response.json()["error"]["code"] == "backend_failed"


def test_completions_stream_is_buffered_sse_with_usage_and_timing(tmp_path):
    client, _ = client_for(tmp_path, FakeBackend("generate"))
    response = client.post("/v1/completions", json={"model": "m", "prompt": "hi", "max_tokens": 3, "stream": True,
                                                    "stream_options": {"include_usage": True}})
    events = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    first, usage = json.loads(events[0]), json.loads(events[1])
    assert first["choices"][0]["text"] == "out"
    assert usage["usage"] == {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
    assert usage["trtmc_timing"]["model_call_ms"] == 12.5


def test_chat_stop_truncates_returned_text(tmp_path):
    backend = FakeBackend("generate")
    backend.text = "B\nQuestion"
    client, _ = client_for(tmp_path, backend, chat_renderer=lambda messages, thinking: "rendered")
    body = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "A"},
                         {"role": "user", "content": "q2"}], "stop": ["\n"], "max_completion_tokens": 5}
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "B"
    assert backend.requests[0]["request"]["prompt"] == "rendered"
    assert "stop" not in backend.requests[0]["request"]


def test_lane_rejects_when_busy_and_queue_is_full():
    import asyncio

    async def scenario():
        lane = Lane(max_queue=0)
        gate = threading.Event()
        def blocked_call():
            gate.wait(5)
            return Invocation({}, 1.0)

        first = asyncio.create_task(lane.run(blocked_call))
        await asyncio.sleep(0.05)
        with pytest.raises(Saturated):
            await lane.run(lambda: Invocation({}, 1.0))
        gate.set()
        result, queue_ms, _ = await first
        assert result.model_call_ms == 1.0 and queue_ms >= 0

    asyncio.run(scenario())


def test_image_and_video_responses_carry_inference_time_and_probed_peak_memory(tmp_path):
    import time

    from trtmc_perf_serving.gpu_memory import MemoryProbe

    class FakeNvml:
        used = [1000 * 1024 * 1024]

        def nvmlDeviceGetMemoryInfo(self, handle):
            return type("Info", (), {"used": self.used[0]})()

    nvml = FakeNvml()
    probe = MemoryProbe(nvml, handle=None, interval_s=0.001)

    class Generator(FakeBackend):
        def invoke(self, request, artifact_base):
            nvml.used[0] = 1600 * 1024 * 1024  # transient memory during the call
            time.sleep(0.01)
            nvml.used[0] = 1100 * 1024 * 1024
            from PIL import Image
            Image.new("RGB", (8, 4), color="red").save(artifact_base.with_suffix(".png"))
            return Invocation({"artifact": "/out.png"}, 250.0)

    client, _ = client_for(tmp_path, Generator(operation="generate_image"), memory_probe=probe)
    image = client.post("/v1/images/generations", json={"prompt": "cat", "model": "m", "response_format": "b64_json"})
    assert image.status_code == 200
    body = image.json()
    import io
    from PIL import Image
    with Image.open(io.BytesIO(base64.b64decode(body["data"][0]["b64_json"]))) as png:
        assert png.size == (8, 4) and png.getpixel((7, 3)) == (255, 0, 0)
    assert body["inference_time_s"] == 0.25 and body["peak_memory_mb"] == 600.0
    assert body["trtmc_timing"]["peak_memory_mb"] == 600.0
    with client:  # keeps the event loop (and the background video job) alive between requests
        job = client.post("/v1/videos", json={"prompt": "cat", "model": "m", "seconds": 4}).json()  # AIPerf sends JSON
        for _ in range(200):
            polled = client.get(f"/v1/videos/{job['id']}").json()
            if polled["status"] != "in_progress":
                break
            time.sleep(0.01)
    assert polled["status"] == "completed" and polled["inference_time_s"] == 0.25 and polled["peak_memory_mb"] == 600.0


def test_latent_seed_becomes_a_noise_file_or_is_dropped_and_reported(tmp_path):
    class Generator(FakeBackend):
        def invoke(self, request, artifact_base):
            self.requests.append(dict(request))
            return Invocation({"artifact": "/out.png"}, 1.0)

    def replay(request, directory):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "noise.f32").write_bytes(b"\0" * 8)
        return {**{k: v for k, v in request.items() if k != "latent_seed"},
                "initial_latents_path": str(directory / "noise.f32")}, True

    backend = Generator(operation="generate_image")
    client, _ = client_for(tmp_path / "with", backend, latent_replay=replay)
    body = client.post("/v1/tasks/generate_image", json={"request": {"prompt": "cat", "latent_seed": 3}}).json()
    assert body["trtmc_observation"]["latent_replay"] is True
    assert body["trtmc_observation"]["initial_latents_sha256"] == hashlib.sha256(b"\0" * 8).hexdigest()
    assert "latent_seed" not in backend.requests[0] and backend.requests[0]["initial_latents_path"].endswith("noise.f32")
    plain = Generator(operation="generate_image")
    client, _ = client_for(tmp_path / "without", plain)
    body = client.post("/v1/tasks/generate_image", json={"request": {"prompt": "cat", "latent_seed": 3}}).json()
    assert body["trtmc_observation"]["latent_replay"] is False and "latent_seed" not in plain.requests[0]
    assert "latent_replay" not in client.post("/v1/tasks/generate_image", json={"request": {"prompt": "c"}}).json()["trtmc_observation"]


@pytest.mark.parametrize("base,override", [
    ({"prompt": "default"}, {"token_ids": [12, 45]}),
    ({"token_ids": [12, 45]}, {"prompt": "override"}),
    ({"prompt": "default"}, {"prompt": None, "token_ids": [12, 45]}),
    ({"token_ids": [12, 45]}, {"prompt": "override", "token_ids": None}),
])
def test_token_scores_replaces_the_catalog_text_source(tmp_path, base, override):
    backend = FakeBackend("token_scores")
    config = ServingConfig(base_request=base, records=tmp_path / "records.jsonl", scratch=tmp_path / "scratch")
    client = TestClient(create_app(backend, config))

    response = client.post("/v1/tasks/token_scores", json={"request": override})

    assert response.status_code == 200
    assert backend.requests[0]["request"] == {key: value for key, value in override.items() if value is not None}


def test_keep_artifacts_preserves_request_id_workdir_and_in_flight_remains_isolated(tmp_path):
    """R01: keep_artifacts=True writes outputs directly under scratch/<request_id> so downstream scoring finds them."""
    backend = FakeBackend("classify")
    config = ServingConfig(
        base_request={}, records=tmp_path / "records.jsonl",
        scratch=tmp_path / "scratch", keep_artifacts=True,
    )
    client = TestClient(create_app(backend, config))
    response = client.post(
        "/v1/tasks/classify",
        json={"request": {}},
        headers={"X-Request-ID": "req-keep-123"},
    )
    assert response.status_code == 200
    assert (tmp_path / "scratch" / "req-keep-123" / "output.audio.1.wav").read_bytes() == b"wav"
    assert list((tmp_path / "scratch").iterdir()) == [tmp_path / "scratch" / "req-keep-123"]
