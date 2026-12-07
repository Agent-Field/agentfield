import asyncio
import base64
import itertools
from types import SimpleNamespace

import pytest

from agentfield.agent_ai import AgentAI
from agentfield.types import AIConfig
from agentfield.media_providers import (
    WAVESPEED_BASE_URL,
    WaveSpeedProvider,
    get_provider,
)


class FakeContent:
    """Stand-in for ``aiohttp.StreamReader`` that yields a payload in chunks."""

    def __init__(self, payload):
        self.payload = payload
        self.chunks_read = 0

    async def iter_chunked(self, size):
        data = self.payload if isinstance(self.payload, bytes) else b""
        for start in range(0, len(data), size):
            self.chunks_read += 1
            yield data[start : start + size]


class FakeResponse:
    def __init__(self, payload, status=200, headers=None):
        self.payload = payload
        self.status = status
        self.headers = headers or {}
        self.content = FakeContent(payload)

    async def json(self):
        return self.payload

    async def read(self):
        return self.payload

    async def text(self):
        return str(self.payload)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class ScriptedSession:
    """Fake aiohttp session returning one POST response and queued GET responses."""

    def __init__(self, post_response, get_responses=()):
        self.post_response = post_response
        self.get_responses = list(get_responses)
        self.posts = []
        self.gets = []

    def post(self, url, **kwargs):
        self.posts.append((url, kwargs))
        return self.post_response

    def get(self, url, **kwargs):
        self.gets.append((url, kwargs))
        response = self.get_responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


def envelope(data, code=200, message="success"):
    return {"code": code, "message": message, "data": data}


def created(prediction_id="pred-1"):
    return FakeResponse(
        envelope({"id": prediction_id, "status": "created", "outputs": []})
    )


def completed(outputs, prediction_id="pred-1"):
    return FakeResponse(
        envelope({"id": prediction_id, "status": "completed", "outputs": outputs})
    )


@pytest.fixture
def no_sleep(monkeypatch):
    sleeps = []

    async def _sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr("asyncio.sleep", _sleep)
    return sleeps


def install(monkeypatch, session):
    monkeypatch.setattr("aiohttp.ClientSession", lambda **kwargs: session)


@pytest.mark.asyncio
async def test_generate_image_submits_default_model_and_polls_result(
    monkeypatch, no_sleep
):
    session = ScriptedSession(
        created(),
        [
            FakeResponse(
                envelope({"id": "pred-1", "status": "processing", "outputs": []})
            ),
            completed(["https://cdn.example.test/out.png"]),
        ],
    )
    install(monkeypatch, session)
    provider = WaveSpeedProvider(api_key="unit-value")

    result = await provider.generate_image(
        "A lighthouse at sunrise", aspect_ratio="16:9", resolution="2k"
    )

    url, kwargs = session.posts[0]
    assert url == f"{WAVESPEED_BASE_URL}/api/v3/bytedance/seedream-v5.5"
    assert kwargs["json"] == {
        "prompt": "A lighthouse at sunrise",
        "aspect_ratio": "16:9",
        "resolution": "2k",
    }
    assert kwargs["headers"]["Authorization"] == "Bearer unit-value"
    assert len(session.gets) == 2
    assert session.gets[0][0] == (
        f"{WAVESPEED_BASE_URL}/api/v3/predictions/pred-1/result"
    )
    assert [image.url for image in result.images] == [
        "https://cdn.example.test/out.png"
    ]
    assert result.raw_response["status"] == "completed"


@pytest.mark.asyncio
async def test_generate_image_strips_route_prefix_and_reads_env_key(
    monkeypatch, no_sleep
):
    session = ScriptedSession(created(), [completed(["https://x.test/a.jpeg"])])
    install(monkeypatch, session)
    monkeypatch.setenv("WAVESPEED_API_KEY", "env-value")
    provider = WaveSpeedProvider(base_url="https://proxy.example.test/")

    await provider.generate_image("A cat", model="wavespeed/vendor/some-model")

    url, kwargs = session.posts[0]
    assert url == "https://proxy.example.test/api/v3/vendor/some-model"
    assert kwargs["headers"]["Authorization"] == "Bearer env-value"


@pytest.mark.asyncio
async def test_missing_api_key_raises_before_any_request(monkeypatch):
    monkeypatch.delenv("WAVESPEED_API_KEY", raising=False)
    session = ScriptedSession(created())
    install(monkeypatch, session)

    with pytest.raises(ValueError, match="WAVESPEED_API_KEY"):
        await WaveSpeedProvider().generate_image("A cat")
    assert session.posts == []


@pytest.mark.asyncio
async def test_envelope_error_with_http_200_is_raised_without_polling(
    monkeypatch, no_sleep
):
    session = ScriptedSession(
        FakeResponse(envelope(None, code=400, message="prompt is required"))
    )
    install(monkeypatch, session)

    with pytest.raises(
        RuntimeError, match=r"submit failed \(400\): prompt is required"
    ):
        await WaveSpeedProvider(api_key="k").generate_image("")
    assert len(session.posts) == 1
    assert session.gets == []


@pytest.mark.asyncio
async def test_http_error_on_submit_is_not_retried(monkeypatch, no_sleep):
    session = ScriptedSession(FakeResponse({"message": "unauthorized"}, status=401))
    install(monkeypatch, session)

    with pytest.raises(RuntimeError, match=r"submit failed \(401\)"):
        await WaveSpeedProvider(api_key="k").generate_image("A cat")
    assert len(session.posts) == 1


@pytest.mark.asyncio
async def test_failed_prediction_raises_with_error(monkeypatch, no_sleep):
    session = ScriptedSession(
        created("pred-9"),
        [
            FakeResponse(
                envelope(
                    {
                        "id": "pred-9",
                        "status": "failed",
                        "outputs": [],
                        "error": "content rejected",
                    }
                )
            )
        ],
    )
    install(monkeypatch, session)

    with pytest.raises(RuntimeError, match="pred-9 failed: content rejected"):
        await WaveSpeedProvider(api_key="k").generate_image("A cat")


@pytest.mark.asyncio
async def test_transient_poll_errors_are_retried(monkeypatch, no_sleep):
    import aiohttp

    session = ScriptedSession(
        created(),
        [
            FakeResponse({"message": "bad gateway"}, status=502),
            aiohttp.ClientConnectionError("reset"),
            completed(["https://x.test/a.png"]),
        ],
    )
    install(monkeypatch, session)

    result = await WaveSpeedProvider(api_key="k").generate_image("A cat")

    assert len(session.posts) == 1
    assert len(session.gets) == 3
    assert result.images[0].url == "https://x.test/a.png"


@pytest.mark.asyncio
async def test_client_error_while_polling_is_raised(monkeypatch, no_sleep):
    session = ScriptedSession(
        created(), [FakeResponse({"message": "not found"}, status=404)]
    )
    install(monkeypatch, session)

    with pytest.raises(RuntimeError, match=r"result for pred-1 failed \(404\)"):
        await WaveSpeedProvider(api_key="k").generate_image("A cat")


@pytest.mark.asyncio
async def test_poll_timeout_raises(monkeypatch, no_sleep):
    processing = FakeResponse(
        envelope({"id": "pred-1", "status": "processing", "outputs": []})
    )
    session = ScriptedSession(created(), [processing] * 50)
    install(monkeypatch, session)
    clock = itertools.count(0.0, 1.0)
    monkeypatch.setattr("time.monotonic", lambda: next(clock))

    with pytest.raises(TimeoutError, match="pred-1"):
        await WaveSpeedProvider(api_key="k", timeout=2.0).generate_image("A cat")


@pytest.mark.asyncio
async def test_completed_without_outputs_raises(monkeypatch, no_sleep):
    session = ScriptedSession(created(), [completed([])])
    install(monkeypatch, session)

    with pytest.raises(RuntimeError, match="no outputs"):
        await WaveSpeedProvider(api_key="k").generate_image("A cat")


@pytest.mark.asyncio
async def test_invalid_submit_payload_raises(monkeypatch, no_sleep):
    session = ScriptedSession(FakeResponse(["not", "a", "dict"]))
    install(monkeypatch, session)

    with pytest.raises(RuntimeError, match="invalid response"):
        await WaveSpeedProvider(api_key="k").generate_image("A cat")


@pytest.mark.asyncio
async def test_generate_audio_uses_default_tts_inputs(monkeypatch, no_sleep, tmp_path):
    session = ScriptedSession(
        created(),
        [completed(["https://x.test/speech.mp3"]), FakeResponse(b"ID3-audio")],
    )
    install(monkeypatch, session)

    result = await WaveSpeedProvider(api_key="k").generate_audio(
        "Hello there", speed=1.0
    )

    url, kwargs = session.posts[0]
    assert url.endswith("/api/v3/wavespeed-ai/qwen3-tts/text-to-speech")
    assert kwargs["json"] == {
        "text": "Hello there",
        "language": "auto",
        "voice": "Vivian",
    }
    assert result.audio.url == "https://x.test/speech.mp3"
    assert result.audio.format == "mp3"
    # The output file is downloaded without the API key.
    download_url, download_kwargs = session.gets[-1]
    assert download_url == "https://x.test/speech.mp3"
    assert "headers" not in download_kwargs
    assert result.audio.get_bytes() == b"ID3-audio"
    target = tmp_path / "speech.mp3"
    result.audio.save(target)
    assert target.read_bytes() == b"ID3-audio"


@pytest.mark.asyncio
async def test_generate_audio_passes_voice_and_model_fields(monkeypatch, no_sleep):
    session = ScriptedSession(
        created(), [completed(["https://x.test/speech"]), FakeResponse(b"RIFF")]
    )
    install(monkeypatch, session)

    result = await WaveSpeedProvider(api_key="k").generate_audio(
        "Hallo",
        model="wavespeed/vendor/other-tts",
        voice="Ryan",
        format="wav",
        language="German",
        speed=1.25,
    )

    url, kwargs = session.posts[0]
    assert url.endswith("/api/v3/vendor/other-tts")
    assert kwargs["json"] == {
        "text": "Hallo",
        "voice": "Ryan",
        "speed": 1.25,
        "language": "German",
    }
    assert result.audio.format == "wav"


@pytest.mark.asyncio
async def test_generate_video_text_and_image_defaults(monkeypatch, no_sleep):
    session = ScriptedSession(created(), [completed(["https://x.test/clip.mp4"])])
    install(monkeypatch, session)

    result = await WaveSpeedProvider(api_key="k").generate_video(
        "Waves at night", duration=5.0, resolution="720p", generate_audio=False
    )

    url, kwargs = session.posts[0]
    assert url.endswith("/api/v3/alibaba/wan-3.0/text-to-video")
    assert kwargs["json"] == {
        "prompt": "Waves at night",
        "duration": 5,
        "resolution": "720p",
        "generate_audio": False,
    }
    assert result.videos[0].url == "https://x.test/clip.mp4"
    assert result.videos[0].filename == "clip.mp4"
    assert result.files[0].mime_type == "video/mp4"

    session = ScriptedSession(created(), [completed(["https://x.test/i2v.mp4"])])
    install(monkeypatch, session)

    await WaveSpeedProvider(api_key="k").generate_video(
        "Slow zoom", image_url="https://x.test/in.png"
    )

    url, kwargs = session.posts[0]
    assert url.endswith("/api/v3/alibaba/wan-3.0/image-to-video")
    assert kwargs["json"] == {"prompt": "Slow zoom", "image": "https://x.test/in.png"}


def test_registry_and_metadata():
    provider = get_provider("wavespeed", api_key="k")
    assert isinstance(provider, WaveSpeedProvider)
    assert provider.name == "wavespeed"
    assert set(provider.supported_modalities) == {"image", "audio", "video"}


def _agent_ai():
    ai_config = AIConfig(wavespeed_api_key="config-value")
    return AgentAI(SimpleNamespace(ai_config=ai_config))


@pytest.mark.asyncio
async def test_agent_ai_routes_wavespeed_prefix_for_image(monkeypatch, no_sleep):
    session = ScriptedSession(created(), [completed(["https://x.test/a.png"])])
    install(monkeypatch, session)
    ai = _agent_ai()

    result = await ai.ai_generate_image(
        "A cat", model="wavespeed/bytedance/seedream-v5.5"
    )

    url, kwargs = session.posts[0]
    assert url.endswith("/api/v3/bytedance/seedream-v5.5")
    # size/quality/response_format/style are interface-only and not sent.
    assert kwargs["json"] == {"prompt": "A cat"}
    assert kwargs["headers"]["Authorization"] == "Bearer config-value"
    assert result.images[0].url == "https://x.test/a.png"


@pytest.mark.asyncio
async def test_agent_ai_routes_wavespeed_prefix_for_audio_and_video(
    monkeypatch, no_sleep
):
    ai = _agent_ai()

    session = ScriptedSession(
        created(), [completed(["https://x.test/s.wav"]), FakeResponse(b"RIFF")]
    )
    install(monkeypatch, session)
    audio = await ai.ai_generate_audio(
        "Hello", model="wavespeed/wavespeed-ai/qwen3-tts/text-to-speech"
    )
    assert session.posts[0][1]["json"] == {
        "text": "Hello",
        "language": "auto",
        "voice": "Vivian",
    }
    assert audio.audio.format == "wav"
    assert audio.audio.data == base64.b64encode(b"RIFF").decode("ascii")

    session = ScriptedSession(created(), [completed(["https://x.test/v.mp4"])])
    install(monkeypatch, session)
    video = await ai.ai_generate_video(
        "Waves", model="wavespeed/alibaba/wan-3.0/text-to-video"
    )
    assert session.posts[0][0].endswith("/api/v3/alibaba/wan-3.0/text-to-video")
    assert video.videos[0].url == "https://x.test/v.mp4"


@pytest.mark.asyncio
async def test_empty_model_after_prefix_raises(monkeypatch):
    session = ScriptedSession(created())
    install(monkeypatch, session)

    with pytest.raises(ValueError, match="requires a model"):
        await WaveSpeedProvider(api_key="k").generate_image("A cat", model="wavespeed/")
    assert session.posts == []


@pytest.mark.asyncio
async def test_submit_without_prediction_id_raises(monkeypatch, no_sleep):
    session = ScriptedSession(FakeResponse(envelope({"status": "created"})))
    install(monkeypatch, session)

    with pytest.raises(RuntimeError, match="no prediction id"):
        await WaveSpeedProvider(api_key="k").generate_image("A cat")


@pytest.mark.asyncio
async def test_envelope_without_data_object_raises(monkeypatch, no_sleep):
    session = ScriptedSession(FakeResponse({"code": 200, "message": "success"}))
    install(monkeypatch, session)

    with pytest.raises(RuntimeError, match="invalid response"):
        await WaveSpeedProvider(api_key="k").generate_image("A cat")


@pytest.mark.asyncio
async def test_image_style_is_not_sent_and_b64_json_is_rejected(monkeypatch, no_sleep):
    session = ScriptedSession(created(), [completed(["https://x.test/a.png"])])
    install(monkeypatch, session)

    await WaveSpeedProvider(api_key="k").generate_image(
        "A cat", style="vivid", response_format="url", seed=7
    )
    assert session.posts[0][1]["json"] == {"prompt": "A cat", "seed": 7}

    session = ScriptedSession(created())
    install(monkeypatch, session)
    with pytest.raises(ValueError, match="URLs only"):
        await WaveSpeedProvider(api_key="k").generate_image(
            "A cat", response_format="b64_json"
        )
    assert session.posts == []


@pytest.mark.asyncio
async def test_throttled_polls_are_retried_with_retry_after(monkeypatch, no_sleep):
    session = ScriptedSession(
        created(),
        [
            FakeResponse(
                {"message": "too many"}, status=429, headers={"Retry-After": "3"}
            ),
            FakeResponse({"message": "timeout"}, status=408),
            completed(["https://x.test/a.png"]),
        ],
    )
    install(monkeypatch, session)

    result = await WaveSpeedProvider(api_key="k", poll_interval=1.0).generate_image(
        "A cat"
    )

    assert len(session.posts) == 1
    assert len(session.gets) == 3
    assert no_sleep == [1.0, 3.0, 1.0]
    assert result.images[0].url == "https://x.test/a.png"


@pytest.mark.asyncio
async def test_throttled_submit_is_not_retried(monkeypatch, no_sleep):
    session = ScriptedSession(
        FakeResponse({"message": "too many"}, status=429, headers={"Retry-After": "1"})
    )
    install(monkeypatch, session)

    with pytest.raises(RuntimeError, match=r"submit failed \(429\)"):
        await WaveSpeedProvider(api_key="k").generate_image("A cat")
    assert len(session.posts) == 1
    assert session.gets == []


@pytest.mark.asyncio
async def test_sleep_and_retry_after_are_bounded_by_deadline(monkeypatch, no_sleep):
    now = [0.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])

    async def _sleep(seconds):
        no_sleep.append(seconds)
        now[0] += seconds

    monkeypatch.setattr("asyncio.sleep", _sleep)
    session = ScriptedSession(
        created(),
        [FakeResponse({"message": "busy"}, status=429, headers={"Retry-After": "60"})],
    )
    install(monkeypatch, session)

    with pytest.raises(TimeoutError, match="pred-1"):
        await WaveSpeedProvider(
            api_key="k", timeout=5.0, poll_interval=2.0
        ).generate_image("A cat")
    # 2 s poll interval, then the 60 s Retry-After capped at the 3 s left.
    assert no_sleep == [2.0, 3.0]
    assert len(session.gets) == 1


@pytest.mark.asyncio
async def test_hanging_poll_request_is_bounded_by_timeout(monkeypatch):
    class HangingResponse(FakeResponse):
        async def __aenter__(self):
            await asyncio.Event().wait()

    session = ScriptedSession(created(), [HangingResponse(None)])
    install(monkeypatch, session)
    provider = WaveSpeedProvider(api_key="k", timeout=0.3, poll_interval=0.01)

    loop = asyncio.get_running_loop()
    started = loop.time()
    with pytest.raises(TimeoutError, match="pred-1"):
        await provider.generate_image("A cat")
    assert loop.time() - started < 2.0


@pytest.mark.asyncio
async def test_audio_download_failure_raises(monkeypatch, no_sleep):
    session = ScriptedSession(
        created(),
        [completed(["https://x.test/s.mp3"]), FakeResponse(b"", status=403)],
    )
    install(monkeypatch, session)

    with pytest.raises(RuntimeError, match="HTTP 403"):
        await WaveSpeedProvider(api_key="k").generate_audio("Hello")


# --- Hardening: redirects, download limits, terminal statuses, model ids ------


class EndlessContent:
    """A body that never ends, to prove the size limit is enforced mid-stream."""

    def __init__(self, chunk=b"xxxx"):
        self.chunk = chunk
        self.chunks_read = 0

    async def iter_chunked(self, size):
        while True:
            self.chunks_read += 1
            yield self.chunk


def redirect(location, status=302):
    return FakeResponse(b"", status=status, headers={"Location": location})


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [301, 302, 307, 308])
async def test_submit_redirect_is_never_followed_or_resent(
    monkeypatch, no_sleep, status
):
    session = ScriptedSession(
        FakeResponse({}, status=status, headers={"Location": "https://other.test/x"})
    )
    install(monkeypatch, session)

    with pytest.raises(RuntimeError, match="redirected"):
        await WaveSpeedProvider(api_key="k").generate_image("A cat")

    assert len(session.posts) == 1
    assert session.posts[0][1]["allow_redirects"] is False
    assert session.gets == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "location, match",
    [
        ("http://cdn.test/file.mp3", "non-HTTPS"),
        ("https://127.0.0.1/file.mp3", "private IP"),
        ("https://localhost/file.mp3", "localhost"),
        ("https://10.0.0.5/file.mp3", "private IP"),
    ],
)
async def test_audio_download_checks_every_redirect_hop(
    monkeypatch, no_sleep, location, match
):
    session = ScriptedSession(
        created(), [completed(["https://x.test/s.mp3"]), redirect(location)]
    )
    install(monkeypatch, session)

    with pytest.raises(RuntimeError, match=match):
        await WaveSpeedProvider(api_key="k").generate_audio("Hello")

    # One poll and one download request; the unsafe hop was never requested.
    assert [url for url, _ in session.gets][1:] == ["https://x.test/s.mp3"]
    assert all(kwargs["allow_redirects"] is False for _, kwargs in session.gets[1:])


@pytest.mark.asyncio
async def test_audio_download_follows_a_safe_redirect_without_credentials(
    monkeypatch, no_sleep
):
    session = ScriptedSession(
        created(),
        [
            completed(["https://x.test/s.mp3"]),
            redirect("/final/s.mp3"),
            FakeResponse(b"ID3-audio"),
        ],
    )
    install(monkeypatch, session)

    result = await WaveSpeedProvider(api_key="secret-key").generate_audio("Hello")

    assert result.audio.get_bytes() == b"ID3-audio"
    downloads = session.gets[1:]
    assert [url for url, _ in downloads] == [
        "https://x.test/s.mp3",
        "https://x.test/final/s.mp3",
    ]
    assert all("headers" not in kwargs for _, kwargs in downloads)


@pytest.mark.asyncio
async def test_audio_download_redirect_chain_is_capped(monkeypatch, no_sleep):
    session = ScriptedSession(
        created(),
        [completed(["https://x.test/s.mp3"])]
        + [redirect(f"https://x.test/hop{i}.mp3") for i in range(10)],
    )
    install(monkeypatch, session)

    with pytest.raises(RuntimeError, match="redirected more than"):
        await WaveSpeedProvider(api_key="k").generate_audio("Hello")

    # The first URL plus WAVESPEED_MAX_DOWNLOAD_REDIRECTS follow-ups, no more.
    assert len(session.gets) - 1 == 4


@pytest.mark.asyncio
async def test_audio_download_redirect_without_location_raises(monkeypatch, no_sleep):
    session = ScriptedSession(
        created(),
        [completed(["https://x.test/s.mp3"]), FakeResponse(b"", status=302)],
    )
    install(monkeypatch, session)

    with pytest.raises(RuntimeError, match="no Location"):
        await WaveSpeedProvider(api_key="k").generate_audio("Hello")


@pytest.mark.asyncio
async def test_audio_download_limit_is_enforced_while_streaming(monkeypatch, no_sleep):
    monkeypatch.setattr("agentfield.media_providers.MAX_AUDIO_B64_BYTES", 10)
    body = FakeResponse(b"")
    body.content = EndlessContent()
    session = ScriptedSession(created(), [completed(["https://x.test/s.mp3"]), body])
    install(monkeypatch, session)

    with pytest.raises(RuntimeError, match="byte limit"):
        await WaveSpeedProvider(api_key="k").generate_audio("Hello")

    # 4-byte chunks against a 10-byte limit: stopped at the third chunk.
    assert body.content.chunks_read == 3


@pytest.mark.asyncio
async def test_audio_download_content_length_over_limit_is_rejected(
    monkeypatch, no_sleep
):
    monkeypatch.setattr("agentfield.media_providers.MAX_AUDIO_B64_BYTES", 10)
    big = FakeResponse(b"x", headers={"Content-Length": "11"})
    session = ScriptedSession(created(), [completed(["https://x.test/s.mp3"]), big])
    install(monkeypatch, session)

    with pytest.raises(RuntimeError, match="too large"):
        await WaveSpeedProvider(api_key="k").generate_audio("Hello")

    assert big.content.chunks_read == 0


@pytest.mark.asyncio
async def test_audio_download_errors_do_not_leak_the_url_query(monkeypatch, no_sleep):
    session = ScriptedSession(
        created(),
        [
            completed(["https://x.test/s.mp3?Signature=SECRET-SIGNATURE"]),
            FakeResponse(b"", status=403),
        ],
    )
    install(monkeypatch, session)

    with pytest.raises(RuntimeError) as excinfo:
        await WaveSpeedProvider(api_key="k").generate_audio("Hello")

    assert "SECRET-SIGNATURE" not in str(excinfo.value)
    assert "x.test/s.mp3" in str(excinfo.value)
    assert "HTTP 403" in str(excinfo.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["cancelled", "canceled", "timeout", "deleted"])
async def test_terminal_failure_statuses_stop_polling_with_the_provider_error(
    monkeypatch, no_sleep, status
):
    stopped = FakeResponse(
        envelope(
            {
                "id": "pred-1",
                "status": status,
                "outputs": [],
                "error": "provider stopped",
            }
        )
    )
    session = ScriptedSession(created(), [stopped, completed(["https://x.test/a.png"])])
    install(monkeypatch, session)

    with pytest.raises(RuntimeError, match=f"{status}: provider stopped"):
        await WaveSpeedProvider(api_key="k").generate_image("A cat")

    assert len(session.gets) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        "../admin",
        "a/../b",
        "a/./b",
        "a?x=1",
        "a#frag",
        "a\\b",
        "a b",
        "a//b",
        "%2e%2e/x",
        ".hidden/x",
        "wavespeed/../x",
    ],
)
async def test_model_ids_that_could_change_the_request_path_are_rejected(
    monkeypatch, no_sleep, model
):
    session = ScriptedSession(created())
    install(monkeypatch, session)

    with pytest.raises(ValueError, match="Invalid WaveSpeedAI model id"):
        await WaveSpeedProvider(api_key="k").generate_image("A cat", model=model)

    assert session.posts == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        "bytedance/seedream-v5.5",
        "wavespeed-ai/z-image/turbo",
        "wavespeed/alibaba/wan-3.0/text-to-video",
        "vendor/model_name.v2",
    ],
)
async def test_catalogue_style_model_ids_are_accepted(monkeypatch, no_sleep, model):
    session = ScriptedSession(created(), [completed(["https://x.test/a.png"])])
    install(monkeypatch, session)

    await WaveSpeedProvider(api_key="k").generate_image("A cat", model=model)

    expected = model.removeprefix("wavespeed/")
    assert session.posts[0][0] == f"{WAVESPEED_BASE_URL}/api/v3/{expected}"


@pytest.mark.asyncio
@pytest.mark.parametrize("prediction_id", [".", ".."])
async def test_dot_segment_prediction_ids_are_rejected(
    monkeypatch, no_sleep, prediction_id
):
    session = ScriptedSession(created(prediction_id))
    install(monkeypatch, session)

    with pytest.raises(RuntimeError, match="invalid prediction id"):
        await WaveSpeedProvider(api_key="k").generate_image("A cat")

    assert session.gets == []


@pytest.mark.asyncio
@pytest.mark.parametrize("outputs", ["abc", {"0": "https://x.test/a.png"}, 5])
async def test_outputs_that_are_not_a_list_are_not_split_into_images(
    monkeypatch, no_sleep, outputs
):
    session = ScriptedSession(created(), [completed(outputs)])
    install(monkeypatch, session)

    with pytest.raises(RuntimeError, match="no outputs"):
        await WaveSpeedProvider(api_key="k").generate_image("A cat")


class SlowResponse(FakeResponse):
    """A response that takes ``delay`` seconds (real time) to arrive."""

    def __init__(self, *args, delay=0.05, **kwargs):
        super().__init__(*args, **kwargs)
        self.delay = delay

    async def __aenter__(self):
        await asyncio.sleep(self.delay)
        return self


@pytest.mark.asyncio
async def test_audio_download_timeout_covers_the_whole_redirect_chain(monkeypatch):
    hops = [
        SlowResponse(
            b"",
            status=302,
            headers={"Location": f"https://x.test/hop{i}.mp3"},
        )
        for i in range(3)
    ]
    session = ScriptedSession(
        created(),
        [completed(["https://x.test/s.mp3"])] + hops + [FakeResponse(b"ID3")],
    )
    install(monkeypatch, session)
    loop = asyncio.get_running_loop()
    started = loop.time()

    # Each hop is within the 0.12 s budget; together they are not.
    with pytest.raises(TimeoutError, match="did not finish"):
        await WaveSpeedProvider(
            api_key="k", poll_interval=0, timeout=0.12
        ).generate_audio("Hello")

    assert loop.time() - started < 2.0


@pytest.mark.asyncio
async def test_redirect_location_keeps_empty_path_segments(monkeypatch, no_sleep):
    session = ScriptedSession(
        created(),
        [
            completed(["https://x.test/base/s.mp3"]),
            redirect("dir//key/s.mp3"),
            FakeResponse(b"ID3"),
        ],
    )
    install(monkeypatch, session)

    await WaveSpeedProvider(api_key="k").generate_audio("Hello")

    # A relative Location resolves against the current URL without collapsing
    # the empty path segment, which is part of the object key.
    assert session.gets[-1][0] == "https://x.test/base/dir//key/s.mp3"


@pytest.mark.asyncio
async def test_unparseable_redirect_location_raises(monkeypatch, no_sleep):
    session = ScriptedSession(
        created(),
        [completed(["https://x.test/s.mp3"]), redirect("http://[bad")],
    )
    install(monkeypatch, session)

    with pytest.raises(RuntimeError, match="invalid Location"):
        await WaveSpeedProvider(api_key="k").generate_audio("Hello")


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", [True, "true", 1])
async def test_inline_base64_output_is_rejected_before_submitting(
    monkeypatch, no_sleep, flag
):
    session = ScriptedSession(created())
    install(monkeypatch, session)

    with pytest.raises(ValueError, match="base64"):
        await WaveSpeedProvider(api_key="k").generate_image(
            "A cat", enable_base64_output=flag
        )

    assert session.posts == []


@pytest.mark.asyncio
async def test_inline_base64_output_false_is_not_rejected(monkeypatch, no_sleep):
    session = ScriptedSession(created(), [completed(["https://x.test/a.png"])])
    install(monkeypatch, session)

    await WaveSpeedProvider(api_key="k").generate_image(
        "A cat", enable_base64_output=False
    )

    assert session.posts[0][1]["json"]["enable_base64_output"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra, at_least",
    [({}, 30.0), ({"enable_sync_mode": True}, 110.0)],
)
async def test_sync_mode_submit_waits_longer_than_a_plain_submit(
    monkeypatch, no_sleep, extra, at_least
):
    session = ScriptedSession(created(), [completed(["https://x.test/a.png"])])
    captured = []

    def factory(**kwargs):
        captured.append(kwargs)
        return session

    monkeypatch.setattr("aiohttp.ClientSession", factory)

    await WaveSpeedProvider(api_key="k").generate_image("A cat", **extra)

    sock_read = captured[0]["timeout"].sock_read
    assert sock_read >= at_least
    if not extra:
        assert sock_read < 110.0
