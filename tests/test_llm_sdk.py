"""LLM 官方 openai SDK 接入契约测试。

守护：_llm_propose_via_api 必须走官方 OpenAI client（非手写 urllib），
base_url 归一化、响应解析、空响应拒绝等边界行为不退化。
用 monkeypatch 注入假 client，不依赖外网。
"""
import sys
import types

import pytest

from single_asset import all_methods as am


class _FakeCompletions:
    def __init__(self, content):
        self._content = content
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        msg = types.SimpleNamespace(content=self._content)
        choice = types.SimpleNamespace(message=msg)
        return types.SimpleNamespace(choices=[choice])


class _FakeClient:
    def __init__(self, content):
        self.chat = types.SimpleNamespace(completions=_FakeCompletions(content))
        self.init_kwargs = None


def _patch_openai(monkeypatch, fake: _FakeClient):
    module = types.ModuleType("openai")
    captured = {}

    def _OpenAI(**kwargs):
        captured.update(kwargs)
        fake.init_kwargs = kwargs
        return fake

    module.OpenAI = _OpenAI
    monkeypatch.setitem(sys.modules, "openai", module)
    return captured


def test_uses_official_sdk_and_parses_expression(monkeypatch):
    fake = _FakeClient("```\nSub(Div(Ref($close,20),$close),1)\n```")
    captured = _patch_openai(monkeypatch, fake)
    out = am._llm_propose_via_api(["Add($close,$open)"], "https://api.x.com/v1", "sk-test", "gpt-x")
    assert out == "Sub(Div(Ref($close,20),$close),1)"
    # 官方 client 以 base_url/api_key/timeout 构造
    assert captured["api_key"] == "sk-test"
    assert captured["base_url"] == "https://api.x.com/v1"
    assert "timeout" in captured and "max_retries" in captured
    # 走 chat.completions.create，携带 model/messages/temperature/max_tokens
    call = fake.chat.completions.calls[0]
    assert call["model"] == "gpt-x"
    assert call["messages"][0]["role"] == "user"
    assert "Current good factors" in call["messages"][0]["content"]


def test_base_url_strips_chat_completions_suffix(monkeypatch):
    fake = _FakeClient("Ref($close,5)")
    captured = _patch_openai(monkeypatch, fake)
    am._llm_propose_via_api([], "https://api.x.com/v1/chat/completions/", "k", "m")
    assert captured["base_url"] == "https://api.x.com/v1"


def test_empty_response_rejected(monkeypatch):
    fake = _FakeClient("   \n\n  ")
    _patch_openai(monkeypatch, fake)
    with pytest.raises(ValueError, match="empty LLM response"):
        am._llm_propose_via_api([], "https://api.x.com/v1", "k", "m")


def test_no_urllib_import_path():
    """源码不应再包含手写 urllib 调用（守护改造完成）。"""
    src = open(am.__file__, encoding="utf-8").read()
    assert "urllib.request" not in src
    assert "from openai import OpenAI" in src
