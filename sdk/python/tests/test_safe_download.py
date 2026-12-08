"""Tests for the guarded media download helper (issue #1275)."""

import pytest
import requests

from agentfield.multimodal_response import AudioOutput, ImageOutput, VideoOutput
from agentfield.safe_download import (
    assert_safe_download_url,
    fetch_bytes,
    redact_url,
)


class _Resp:
    def __init__(self, status_code=200, headers=None, body=b"ok"):
        self.status_code = status_code
        self.headers = headers or {}
        self._body = body
        self.closed = False

    def raise_for_status(self):
        if not 200 <= self.status_code < 300:
            raise requests.HTTPError(f"{self.status_code} Error")

    def iter_content(self, chunk_size=1):
        for start in range(0, len(self._body), chunk_size):
            yield self._body[start : start + chunk_size]

    def close(self):
        self.closed = True


@pytest.fixture
def scripted_get(monkeypatch):
    """Serve responses from a queue; record every requested URL and kwargs."""

    def install(*responses):
        queue = list(responses)
        calls = []

        def _get(url, **kwargs):
            calls.append((url, kwargs))
            return queue.pop(0)

        monkeypatch.setattr(requests, "get", _get)
        return calls

    return install


# --- URL policy -----------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://cdn.example.com/a.png",
        "ftp://cdn.example.com/a.png",
        "file:///etc/passwd",
    ],
)
def test_non_https_urls_are_refused(url):
    with pytest.raises(RuntimeError, match="non-HTTPS"):
        assert_safe_download_url(url, purpose="image")


@pytest.mark.parametrize(
    "url",
    [
        "https://localhost/a.png",
        "https://127.0.0.1/a.png",
        "https://10.0.0.5/a.png",
        "https://192.168.1.10/a.png",
        "https://169.254.169.254/latest/meta-data",
        "https://[::1]/a.png",
    ],
)
def test_private_and_local_targets_are_refused(url):
    with pytest.raises(RuntimeError, match="Refusing to download"):
        assert_safe_download_url(url, purpose="image")


def test_public_https_url_is_allowed():
    assert_safe_download_url("https://cdn.example.com/a.png", purpose="image")


def test_error_messages_never_contain_query_or_fragment():
    secret = "https://cdn.example.com/a.png?X-Amz-Signature=abc123#frag"
    with pytest.raises(RuntimeError) as exc:
        assert_safe_download_url(secret.replace("https", "http"), purpose="audio")
    message = str(exc.value)
    assert "X-Amz-Signature" not in message
    assert "abc123" not in message
    assert "#frag" not in message


def test_redact_url_drops_credentials_query_and_fragment():
    redacted = redact_url("https://user:pw@cdn.example.com/x.png?sig=1#f")
    assert redacted == "https://cdn.example.com/x.png"


def test_redact_url_keeps_port():
    assert (
        redact_url("https://cdn.example.com:8443/x.png?sig=1")
        == "https://cdn.example.com:8443/x.png"
    )


@pytest.mark.parametrize(
    "url",
    [
        "https://2130706433/x",  # decimal 127.0.0.1
        "https://0x7f000001/x",  # hex 127.0.0.1
        "https://127.1/x",  # shorthand 127.0.0.1
        "https://0177.0.0.1/x",  # octal 127.0.0.1
        "https://3232235777/x",  # decimal 192.168.1.1
        "https://2852039166/x",  # decimal 169.254.169.254
    ],
)
def test_alternate_ipv4_literal_forms_are_refused(url):
    with pytest.raises(RuntimeError, match="private IP"):
        assert_safe_download_url(url, purpose="image")


def test_cgnat_shared_space_is_refused():
    with pytest.raises(RuntimeError, match="private IP"):
        assert_safe_download_url("https://100.64.1.1/a.png", purpose="image")


def test_partial_content_is_refused(scripted_get):
    scripted_get(_Resp(status_code=206, body=b"partial"))

    with pytest.raises(RuntimeError, match="expected 200"):
        fetch_bytes("https://cdn.example.com/a.bin", max_bytes=1024)


def test_public_dotted_quad_is_allowed():
    assert_safe_download_url("https://8.8.8.8/a.png", purpose="image")


# --- fetch_bytes ----------------------------------------------------------


def test_fetch_returns_body_and_passes_timeout_and_no_auto_redirects(scripted_get):
    calls = scripted_get(_Resp(body=b"payload"))

    assert fetch_bytes("https://cdn.example.com/a.bin", max_bytes=1024) == b"payload"
    _, kwargs = calls[0]
    assert kwargs["allow_redirects"] is False
    assert kwargs["stream"] is True
    assert kwargs["timeout"] > 0


def test_oversized_declared_length_is_refused_before_reading(scripted_get):
    resp = _Resp(headers={"Content-Length": "2000"}, body=b"x" * 10)
    scripted_get(resp)

    with pytest.raises(RuntimeError, match="too large"):
        fetch_bytes("https://cdn.example.com/a.bin", max_bytes=1000)
    assert resp.closed


def test_oversized_streamed_body_is_refused(scripted_get):
    resp = _Resp(body=b"x" * 5000)
    scripted_get(resp)

    with pytest.raises(RuntimeError, match="exceeded 1000 byte limit"):
        fetch_bytes("https://cdn.example.com/a.bin", max_bytes=1000)
    assert resp.closed


def test_non_200_is_refused(scripted_get):
    scripted_get(_Resp(status_code=404))

    with pytest.raises(requests.HTTPError, match="404"):
        fetch_bytes("https://cdn.example.com/a.bin", max_bytes=1024)


def test_safe_redirect_is_followed_by_hand(scripted_get):
    calls = scripted_get(
        _Resp(status_code=302, headers={"Location": "https://edge.example.com/b.bin"}),
        _Resp(body=b"final"),
    )

    assert fetch_bytes("https://cdn.example.com/a.bin", max_bytes=1024) == b"final"
    assert [url for url, _ in calls] == [
        "https://cdn.example.com/a.bin",
        "https://edge.example.com/b.bin",
    ]


def test_redirect_to_private_address_is_refused(scripted_get):
    calls = scripted_get(
        _Resp(status_code=302, headers={"Location": "https://169.254.169.254/meta"}),
    )

    with pytest.raises(RuntimeError, match="private IP"):
        fetch_bytes("https://cdn.example.com/a.bin", max_bytes=1024)
    # Only the public hop was requested; the private target was never fetched.
    assert [url for url, _ in calls] == ["https://cdn.example.com/a.bin"]


def test_redirect_to_http_is_refused(scripted_get):
    scripted_get(
        _Resp(status_code=301, headers={"Location": "http://cdn.example.com/x"})
    )

    with pytest.raises(RuntimeError, match="non-HTTPS"):
        fetch_bytes("https://cdn.example.com/a.bin", max_bytes=1024)


def test_too_many_redirects_is_refused(scripted_get):
    hops = [
        _Resp(status_code=302, headers={"Location": f"https://cdn.example.com/{i}"})
        for i in range(4)
    ]
    scripted_get(*hops)

    with pytest.raises(RuntimeError, match="redirected more than 3 times"):
        fetch_bytes("https://cdn.example.com/start", max_bytes=1024, max_redirects=3)


def test_redirect_without_location_is_refused(scripted_get):
    scripted_get(_Resp(status_code=302, headers={}))

    with pytest.raises(RuntimeError, match="has no Location"):
        fetch_bytes("https://cdn.example.com/a.bin", max_bytes=1024)


def test_overall_deadline_is_enforced_between_chunks(scripted_get, monkeypatch):
    import agentfield.safe_download as sd

    # deadline set at t=0; pre-request check at t=0 passes; first chunk at t=1000 is late
    ticks = iter([0.0, 0.0, 1000.0])
    monkeypatch.setattr(sd.time, "monotonic", lambda: next(ticks))
    resp = _Resp(body=b"abcd")
    scripted_get(resp)

    with pytest.raises(RuntimeError, match="did not finish within"):
        fetch_bytes(
            "https://cdn.example.com/a.bin",
            max_bytes=1024,
            timeout=5,
        )
    assert resp.closed


def test_missing_requests_raises_helpful_import_error(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def _no_requests(name, *args, **kwargs):
        if name == "requests":
            raise ImportError("missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_requests)
    with pytest.raises(ImportError, match="pip install requests"):
        fetch_bytes("https://cdn.example.com/a.bin", max_bytes=1024)


# --- output classes are wired through the guard ---------------------------


def test_image_output_refuses_http_url_without_touching_network(monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError("network must not be touched for http URLs")

    monkeypatch.setattr(requests, "get", _boom)
    with pytest.raises(RuntimeError, match="non-HTTPS"):
        ImageOutput(url="http://cdn.example.com/a.png").get_bytes()


def test_audio_output_refuses_loopback(monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError("network must not be touched for loopback URLs")

    monkeypatch.setattr(requests, "get", _boom)
    with pytest.raises(RuntimeError, match="localhost"):
        AudioOutput(url="https://localhost/a.wav").get_bytes()


def test_video_output_download_is_capped(tmp_path, scripted_get):
    import agentfield.multimodal_response as mr

    original = mr.MAX_MEDIA_DOWNLOAD_BYTES
    mr.MAX_MEDIA_DOWNLOAD_BYTES = 8
    try:
        scripted_get(_Resp(body=b"0123456789"))
        with pytest.raises(RuntimeError, match="byte limit"):
            VideoOutput(url="https://cdn.example.com/v.mp4").save(tmp_path / "v.mp4")
        assert not (tmp_path / "v.mp4").exists()
    finally:
        mr.MAX_MEDIA_DOWNLOAD_BYTES = original
