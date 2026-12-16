import asyncio
from unittest.mock import AsyncMock
from uuid import UUID

import aiohttp
import pytest

from agentfield import YirProvider
from agentfield.agent import Agent
from agentfield.media_providers import get_provider
from agentfield.types import AIConfig

URL = "https://" + "a" * 32 + ".r2.cloudflarestorage.com/path?sig=x%2Fy"
QUOTE = {
    "primary": {"amount": "0.005", "kind": "fixed"},
    "supply": {"available": True, "issues": []},
}
START = {"id": "job-1", "status": "queued", "error": None}


class Reply:
    def __init__(self, body=None, status=200, length=None):
        self.body = body
        self.status = status
        self.content_length = length
        self.content = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def json(self):
        return self.body

    async def iter_chunked(self, size):
        for chunk in self.body:
            yield chunk


@pytest.fixture
def wire(monkeypatch):
    requests, replies = [], []

    def send(self, url, **kwargs):
        assert kwargs["allow_redirects"] is False
        requests.append((str(url), kwargs))
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(aiohttp.ClientSession, "get", send)
    monkeypatch.setattr(aiohttp.ClientSession, "post", send)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    monkeypatch.setenv("YIR_API_KEY", "environment")
    return requests, replies


@pytest.mark.parametrize("kind", ["image", "video"])
async def test_agent_routes_one_submission_and_downloads_without_credentials(
    kind, wire
):
    requests, replies = wire
    mime = "image/png" if kind == "image" else "video/mp4"
    job = {
        "id": "job-1",
        "status": "succeeded",
        "error": None,
        "result": {
            "availability": "available",
            "files": [{"url": URL, "media_type": mime}],
        },
    }
    replies.extend(
        [
            Reply(QUOTE),
            Reply(START),
            Reply(status=503),
            aiohttp.ClientConnectionError(),
            Reply({"status": "delivering"}),
            Reply(job),
            Reply([b"one", b"two"]),
        ]
    )
    config = AIConfig(yir_api_key="configured")
    assert "configured" not in repr(config) and "yir_api_key" not in config.model_dump()
    app = object.__new__(Agent)
    app.ai_config = config
    app._ai_handler = None
    if kind == "image":
        result = await app.ai_generate_image("cup", model="yir/alibaba/z-image-turbo")
        assert result.images[0].get_bytes() == b"onetwo"
    else:
        result = await app.ai_handler.ai_generate_video(
            "cup", model="yir/google/veo-3.1-lite-generate-001", duration=4
        )
        assert result.videos[0].get_bytes() == result.files[0].get_bytes() == b"onetwo"
    assert result.raw_response == job
    assert requests[-1] == (URL, {"allow_redirects": False})
    base = "https://gateway.yir.ai/v1/"
    assert [r[0] for r in requests[:-1]] == [
        base + kind + "s/quotes",
        base + kind + "s/generations",
    ] + [base + "jobs/job-1"] * 4
    for _, opts in requests[:-1]:
        assert opts["headers"]["Authorization"] == "Bearer configured"
        assert opts["headers"]["User-Agent"].startswith("agentfield/")
    body = requests[0][1]["json"]
    assert body["model"] == (
        "alibaba/z-image-turbo"
        if kind == "image"
        else "google/veo-3.1-lite-generate-001"
    )
    assert body["input"] == {"type": "text", "prompt": "cup"}
    assert body["parameters"] == ({} if kind == "image" else {"duration": 4})
    assert requests[1][1]["json"] == {**body, "max_cost": "0.005"}
    assert UUID(requests[1][1]["headers"]["Idempotency-Key"]).version == 4


@pytest.mark.parametrize(
    "responses,match",
    [
        ([Reply({})], "quote"),
        ([Reply(QUOTE), Reply(status=307)], "307"),
        ([Reply(QUOTE), Reply({"id": "../bad"})], "job ID"),
        ([Reply(QUOTE), Reply(START), Reply(status=401)], "401"),
        (
            [
                Reply(QUOTE),
                Reply(START),
                Reply({"status": "failed", "error": {"code": "policy"}}),
            ],
            "policy",
        ),
    ],
)
async def test_failure_stops_submission(wire, responses, match):
    calls, replies = wire
    replies.extend(responses)
    provider = get_provider("yir")
    assert provider.name == "yir"
    with pytest.raises(RuntimeError, match=match):
        await provider.generate_image("cup")
    assert calls[0][1]["headers"]["Authorization"] == "Bearer environment"


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1/",
        URL.replace("https:", "http:"),
        URL.replace(".com/", ".com.invalid/"),
        URL.replace("https://", "https://user@"),
    ],
)
async def test_rejects_untrusted_output(url):
    with pytest.raises(RuntimeError, match="address"):
        await YirProvider._download(None, url, 4)


@pytest.mark.parametrize(
    "reply", [Reply(status=302), Reply(length=5), Reply([b"abc", b"de"]), Reply([])]
)
async def test_download_rejects_redirects_empty_and_oversize(wire, reply):
    wire[1].append(reply)
    async with aiohttp.ClientSession() as session:
        with pytest.raises(RuntimeError):
            await YirProvider._download(session, URL, 4)


async def test_validation_precedes_submission(wire, monkeypatch):
    provider = YirProvider()
    for options in ({"image_url": "https://example.com/"}, {"duration": 1.5}):
        with pytest.raises(ValueError):
            await provider.generate_video("cup", **options)
    for options in ({"n": 2}, {"size": "custom"}, {"response_format": "bad"}):
        with pytest.raises(ValueError):
            await provider.generate_image("cup", **options)
    monkeypatch.delenv("YIR_API_KEY")
    with pytest.raises(ValueError, match="YIR_API_KEY"):
        await provider.generate_image("cup")
    assert not wire[0]
