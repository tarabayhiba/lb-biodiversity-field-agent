import pytest
import requests

from agent.llm_client import LLMClientError, OllamaClient


class _FakeResponse:
    def __init__(self, json_data, status_ok=True):
        self._json = json_data
        self._status_ok = status_ok

    def raise_for_status(self):
        if not self._status_ok:
            raise requests.HTTPError("500")

    def json(self):
        return self._json


def test_complete_posts_expected_payload(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return _FakeResponse({"message": {"content": "hi"}})

    monkeypatch.setattr(requests, "post", fake_post)
    client = OllamaClient(model="qwen2.5:7b-instruct", host="http://localhost:11434")
    result = client.complete([{"role": "user", "content": "hello"}])

    assert result == "hi"
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["json"]["model"] == "qwen2.5:7b-instruct"
    assert captured["json"]["stream"] is False


def test_complete_raises_llm_client_error_on_connection_failure(monkeypatch):
    def fake_post(url, json, timeout):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests, "post", fake_post)
    client = OllamaClient()
    with pytest.raises(LLMClientError):
        client.complete([{"role": "user", "content": "hello"}])


def test_complete_raises_llm_client_error_on_unexpected_shape(monkeypatch):
    monkeypatch.setattr(requests, "post", lambda url, json, timeout: _FakeResponse({"unexpected": True}))
    client = OllamaClient()
    with pytest.raises(LLMClientError):
        client.complete([{"role": "user", "content": "hello"}])
