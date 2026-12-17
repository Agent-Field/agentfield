import base64
import hashlib
import json
from datetime import datetime, timezone
from types import SimpleNamespace

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from agentfield.did_auth import (
    DIDAuthenticator,
    HEADER_CALLER_DID,
    HEADER_DID_NONCE,
    HEADER_DID_SIGNATURE,
    HEADER_DID_TIMESTAMP,
)
from agentfield.vc_generator import VCGenerator


def make_execution_context():
    return SimpleNamespace(
        execution_id="exec-1",
        workflow_id="wf-1",
        session_id="sess-1",
        caller_did="did:caller",
        target_did="did:target",
        agent_node_did="did:agent",
        timestamp=datetime.now(timezone.utc),
    )


def test_generate_execution_vc_success(monkeypatch):
    generator = VCGenerator("http://agentfield")
    generator.set_enabled(True)

    payload = {
        "vc_id": "vc-1",
        "execution_id": "exec-1",
        "workflow_id": "wf-1",
        "session_id": "sess-1",
        "issuer_did": "did:issuer",
        "target_did": "did:target",
        "caller_did": "did:caller",
        "vc_document": {"proof": {}},
        "signature": "sig",
        "input_hash": "hash-in",
        "output_hash": "hash-out",
        "status": "succeeded",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
    }

    def fake_post(url, json=None, headers=None, timeout=None):
        assert url.endswith("/execution/vc")
        return SimpleNamespace(status_code=200, json=lambda: payload)

    monkeypatch.setattr("agentfield.vc_generator.requests.post", fake_post)

    vc = generator.generate_execution_vc(
        make_execution_context(), {"x": 1}, {"y": 2}, status="succeeded"
    )
    assert vc.execution_id == "exec-1"


def test_generate_execution_vc_disabled():
    generator = VCGenerator("http://agentfield")
    generator.set_enabled(False)
    assert (
        generator.generate_execution_vc(
            make_execution_context(), None, None, status="succeeded"
        )
        is None
    )


def test_verify_vc(monkeypatch):
    generator = VCGenerator("http://agentfield")

    def fake_post(url, json=None, headers=None, timeout=None):
        return SimpleNamespace(status_code=200, json=lambda: {"valid": True})

    monkeypatch.setattr("agentfield.vc_generator.requests.post", fake_post)
    result = generator.verify_vc({"proof": {}})
    assert result == {"valid": True}


def test_create_workflow_vc(monkeypatch):
    generator = VCGenerator("http://agentfield")
    payload = {
        "workflow_id": "wf-1",
        "session_id": "sess-1",
        "component_vcs": ["vc-1"],
        "workflow_vc_id": "wvc-1",
        "status": "succeeded",
        "start_time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
        "end_time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
        "total_steps": 1,
        "completed_steps": 1,
    }

    def fake_post(url, json=None, headers=None, timeout=None):
        return SimpleNamespace(status_code=200, json=lambda: payload)

    monkeypatch.setattr("agentfield.vc_generator.requests.post", fake_post)
    vc = generator.create_workflow_vc("wf-1", "sess-1", ["vc-1"])
    assert vc.workflow_vc_id == "wvc-1"


def test_get_workflow_vc_chain(monkeypatch):
    generator = VCGenerator("http://agentfield")

    def fake_get(url, headers=None, timeout=None):
        return SimpleNamespace(status_code=200, json=lambda: {"chain": ["vc-1"]})

    monkeypatch.setattr("agentfield.vc_generator.requests.get", fake_get)
    chain = generator.get_workflow_vc_chain("wf-1")
    assert chain == {"chain": ["vc-1"]}


def test_serialize_data_for_json_base64():
    generator = VCGenerator("http://agentfield")
    generator.set_enabled(True)
    encoded = generator._serialize_data_for_json({"a": 1})
    decoded = base64.b64decode(encoded.encode()).decode()
    assert decoded == '{"a": 1}'


def _make_ed25519_jwk():
    private_key = Ed25519PrivateKey.generate()
    raw_priv = private_key.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    raw_pub = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    jwk = json.dumps(
        {
            "kty": "OKP",
            "crv": "Ed25519",
            "d": base64.urlsafe_b64encode(raw_priv).rstrip(b"=").decode("ascii"),
            "x": base64.urlsafe_b64encode(raw_pub).rstrip(b"=").decode("ascii"),
        }
    )
    return jwk, private_key.public_key()


def test_generate_execution_vc_signs_when_did_auth_configured(monkeypatch):
    jwk, public_key = _make_ed25519_jwk()
    agent_did = "did:web:localhost%3A8080:agents:test-agent"
    auth = DIDAuthenticator(did=agent_did, private_key_jwk=jwk)
    generator = VCGenerator("http://agentfield", api_key="secret", did_authenticator=auth)
    generator.set_enabled(True)

    response_payload = {
        "vc_id": "vc-signed",
        "execution_id": "exec-1",
        "workflow_id": "wf-1",
        "session_id": "sess-1",
        "issuer_did": "did:issuer",
        "target_did": "did:target",
        "caller_did": "did:caller",
        "vc_document": {"proof": {}},
        "signature": "sig",
        "input_hash": "hash-in",
        "output_hash": "hash-out",
        "status": "succeeded",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
    }

    captured = {}

    def fake_post(url, data=None, json=None, headers=None, timeout=None):
        captured["url"] = url
        captured["data"] = data
        captured["json"] = json
        captured["headers"] = dict(headers or {})
        return SimpleNamespace(status_code=200, json=lambda: response_payload)

    monkeypatch.setattr("agentfield.vc_generator.requests.post", fake_post)

    vc = generator.generate_execution_vc(
        make_execution_context(), {"x": 1}, {"y": 2}, status="succeeded"
    )
    assert vc is not None
    assert vc.vc_id == "vc-signed"
    assert captured["url"].endswith("/api/v1/execution/vc")
    assert captured["json"] is None
    assert isinstance(captured["data"], bytes)

    headers = captured["headers"]
    assert headers["X-API-Key"] == "secret"
    assert headers[HEADER_CALLER_DID] == agent_did
    assert HEADER_DID_SIGNATURE in headers
    assert HEADER_DID_TIMESTAMP in headers
    assert HEADER_DID_NONCE in headers

    # Verify the Ed25519 signature matches the exact bytes sent on the wire.
    body_hash = hashlib.sha256(captured["data"]).hexdigest()
    signed_payload = (
        f"{headers[HEADER_DID_TIMESTAMP]}:{headers[HEADER_DID_NONCE]}:{body_hash}"
    ).encode("utf-8")
    sig_bytes = base64.b64decode(headers[HEADER_DID_SIGNATURE])
    public_key.verify(sig_bytes, signed_payload)


def test_generate_execution_vc_omits_did_auth_headers_when_unconfigured(monkeypatch):
    generator = VCGenerator("http://agentfield", api_key="secret")
    generator.set_enabled(True)

    response_payload = {
        "vc_id": "vc-unsigned",
        "execution_id": "exec-1",
        "workflow_id": "wf-1",
        "session_id": "sess-1",
        "issuer_did": "did:issuer",
        "target_did": "did:target",
        "caller_did": "did:caller",
        "vc_document": {"proof": {}},
        "signature": "sig",
        "input_hash": "hash-in",
        "output_hash": "hash-out",
        "status": "succeeded",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
    }

    captured = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured["headers"] = dict(headers or {})
        return SimpleNamespace(status_code=200, json=lambda: response_payload)

    monkeypatch.setattr("agentfield.vc_generator.requests.post", fake_post)

    vc = generator.generate_execution_vc(
        make_execution_context(), {"x": 1}, {"y": 2}, status="succeeded"
    )
    assert vc is not None
    assert captured["headers"]["X-API-Key"] == "secret"
    for h in (
        HEADER_CALLER_DID,
        HEADER_DID_SIGNATURE,
        HEADER_DID_TIMESTAMP,
        HEADER_DID_NONCE,
    ):
        assert h not in captured["headers"]


def test_vc_generator_set_did_credentials_enables_signing(monkeypatch):
    jwk, _ = _make_ed25519_jwk()
    agent_did = "did:web:localhost%3A8080:agents:late-configured"
    generator = VCGenerator("http://agentfield")
    generator.set_enabled(True)
    assert generator.set_did_credentials(agent_did, jwk) is True

    response_payload = {
        "vc_id": "vc-late",
        "execution_id": "exec-1",
        "workflow_id": "wf-1",
        "session_id": "sess-1",
        "issuer_did": "did:issuer",
        "target_did": "did:target",
        "caller_did": "did:caller",
        "vc_document": {"proof": {}},
        "signature": "sig",
        "input_hash": "hash-in",
        "output_hash": "hash-out",
        "status": "succeeded",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
    }

    captured = {}

    def fake_post(url, data=None, headers=None, timeout=None):
        captured["headers"] = dict(headers or {})
        return SimpleNamespace(status_code=200, json=lambda: response_payload)

    monkeypatch.setattr("agentfield.vc_generator.requests.post", fake_post)

    vc = generator.generate_execution_vc(
        make_execution_context(), {"x": 1}, {"y": 2}, status="succeeded"
    )
    assert vc is not None
    assert captured["headers"][HEADER_CALLER_DID] == agent_did
    assert HEADER_DID_SIGNATURE in captured["headers"]


def test_agent_shares_did_authenticator_with_vc_generator(monkeypatch):
    from agentfield.agent import Agent

    jwk, _ = _make_ed25519_jwk()
    agent_did = "did:web:localhost%3A8080:agents:shared-auth-agent"

    agent = Agent(
        node_id="shared-auth-agent",
        agentfield_server="http://agentfield",
        auto_register=False,
        dev_mode=True,
    )
    assert agent.vc_generator is not None
    assert agent.vc_generator._did_authenticator is agent.client._did_authenticator

    agent.client.set_did_credentials(agent_did, jwk)
    agent.vc_generator.set_enabled(True)

    response_payload = {
        "vc_id": "vc-agent-shared",
        "execution_id": "exec-1",
        "workflow_id": "wf-1",
        "session_id": "sess-1",
        "issuer_did": "did:issuer",
        "target_did": "did:target",
        "caller_did": "did:caller",
        "vc_document": {"proof": {}},
        "signature": "sig",
        "input_hash": "hash-in",
        "output_hash": "hash-out",
        "status": "succeeded",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
    }

    captured = {}

    def fake_post(url, data=None, headers=None, timeout=None):
        captured["headers"] = dict(headers or {})
        return SimpleNamespace(status_code=200, json=lambda: response_payload)

    monkeypatch.setattr("agentfield.vc_generator.requests.post", fake_post)

    vc = agent.vc_generator.generate_execution_vc(
        make_execution_context(), {"x": 1}, {"y": 2}, status="succeeded"
    )
    assert vc is not None
    assert captured["headers"][HEADER_CALLER_DID] == agent_did
    assert HEADER_DID_SIGNATURE in captured["headers"]
