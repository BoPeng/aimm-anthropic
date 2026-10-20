"""The configure chat's Anthropic tool and playbook (the anthropic client faked)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, Dict, List

import anthropic
import httpx2
import pytest
from ai_marketplace_monitor.ai import supported_ai_backends
from aimm_configure import ConfigTools, guide
from anthropic.types import ModelInfo

from aimm_anthropic import AnthropicBackend
from aimm_anthropic import configure as tools
from tests.conftest import KEY

SUPPORTED = {"supported": True}
UNSUPPORTED = {"supported": False}


def capabilities(*levels: str, images: bool = True) -> Dict[str, Any]:
    """The capabilities of a model, as the Models API returns them."""
    effort = {
        level: (SUPPORTED if level in levels else UNSUPPORTED)
        for level in ("low", "medium", "high", "max")
    }
    effort["xhigh"] = SUPPORTED if "xhigh" in levels else UNSUPPORTED
    return {
        "batch": SUPPORTED,
        "citations": SUPPORTED,
        "code_execution": SUPPORTED,
        "context_management": {"supported": True},
        "effort": {"supported": bool(levels), **effort},
        "image_input": SUPPORTED if images else UNSUPPORTED,
        "pdf_input": SUPPORTED,
        "server_tools": {"supported": True, "code_execution": SUPPORTED, "web_search": SUPPORTED},
        "structured_outputs": SUPPORTED,
        "thinking": {
            "supported": True,
            "types": {
                "adaptive": SUPPORTED,
                "between_tools": SUPPORTED,
                "disabled": SUPPORTED,
                "enabled": SUPPORTED,
            },
        },
    }


def model(model_id: str, name: str, lifecycle: str = "active", **caps: Any) -> Any:
    """A model as the anthropic package returns it (``capabilities=None`` for none)."""
    data: Dict[str, Any] = {
        "id": model_id,
        "display_name": name,
        "created_at": "2026-01-01T00:00:00Z",
        "lifecycle": lifecycle,
        "type": "model",
    }
    if caps.get("capabilities", True) is not None:
        data["capabilities"] = caps.get("capabilities") or capabilities(
            *caps.get("levels", ("low", "medium", "high", "xhigh", "max"))
        )
    return ModelInfo.model_validate(data)


MODELS = [
    model("claude-sonnet-5-5", "Claude Sonnet 5.5"),
    model("claude-opus-4-5", "Claude Opus 4.5", levels=("low", "medium", "high")),
    model("claude-haiku-4-5", "Claude Haiku 4.5", levels=()),
    model("claude-old-3", "Claude Old 3", lifecycle="deprecated", capabilities=None),
    model("claude-gone-2", "Claude Gone 2", lifecycle="retired"),
]


class ModelsClient:
    """``anthropic.Anthropic`` with a models list: records how it was made and each list."""

    made: ClassVar[List["ModelsClient"]] = []
    answer: Any = MODELS

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.lists: List[Dict[str, Any]] = []
        self.models = SimpleNamespace(list=self.list)
        type(self).made.append(self)

    def list(self, **kwargs: Any) -> Any:
        self.lists.append(kwargs)
        if isinstance(type(self).answer, Exception):
            raise type(self).answer
        return iter(type(self).answer)


@pytest.fixture
def made(monkeypatch: pytest.MonkeyPatch) -> List[ModelsClient]:
    """The clients the tool makes; none reaches the network."""
    ModelsClient.made = []
    ModelsClient.answer = MODELS
    monkeypatch.setattr(anthropic, "Anthropic", ModelsClient)
    return ModelsClient.made


def status_error(status: int, text: str) -> Exception:
    url = "https://api.anthropic.com/v1/models"
    response = httpx2.Response(status, request=httpx2.Request("GET", url), json={"error": text})
    return anthropic.AuthenticationError(
        f"Error code: {status} - {text}", response=response, body=None
    )


# ------------------------------------------------------------------------------ the hooks


def test_the_provider_offers_its_tool() -> None:
    assert supported_ai_backends["anthropic"] is AnthropicBackend
    (tool,) = AnthropicBackend.configure_tools("anthropic")
    assert tool["name"] == "list_models" and callable(tool["run"])
    assert tool["help"] and tool["args"] == {"match": tool["args"]["match"]}
    assert not tool.get("confirm")


def test_the_playbook() -> None:
    text = AnthropicBackend.playbook("ai")
    assert "anthropic.list_models" in text and "ANTHROPIC_API_KEY" in text
    assert "claude-sonnet-5-5" in text and "base_url" in text
    assert AnthropicBackend.playbook("notification") == ""


# ------------------------------------------------------------------------------ list_models


def test_list_models(monkeypatch: pytest.MonkeyPatch, made: List[ModelsClient]) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    result = tools.list_models({})
    assert result["models"] == [
        {
            "model": "claude-sonnet-5-5",
            "name": "Claude Sonnet 5.5",
            "effort": ["low", "medium", "high", "xhigh", "max"],
            "images": True,
        },
        {
            "model": "claude-opus-4-5",
            "name": "Claude Opus 4.5",
            "effort": ["low", "medium", "high"],
            "images": True,
        },
        {"model": "claude-haiku-4-5", "name": "Claude Haiku 4.5", "effort": [], "images": True},
        # the API says nothing of its capabilities; a retired model is left out
        {"model": "claude-old-3", "name": "Claude Old 3", "lifecycle": "deprecated"},
    ]
    assert "effort" in result["note"]
    (client,) = made
    assert client.kwargs == {
        "api_key": KEY,
        "base_url": None,
        "timeout": tools.TIMEOUT,
        "max_retries": 0,
    }


def test_list_models_matches(monkeypatch: pytest.MonkeyPatch, made: List[ModelsClient]) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    assert [m["model"] for m in tools.list_models({}, match="HAIKU")["models"]] == [
        "claude-haiku-4-5"
    ]
    assert [m["model"] for m in tools.list_models({}, match="opus 4.5")["models"]] == [
        "claude-opus-4-5"
    ]


def test_list_models_of_a_section(made: List[ModelsClient]) -> None:
    tools.list_models({"api_key": KEY, "base_url": "https://proxy.example"})
    assert made[0].kwargs["base_url"] == "https://proxy.example"
    assert made[0].kwargs["api_key"] == KEY


def test_list_models_of_the_environment_server(
    monkeypatch: pytest.MonkeyPatch, made: List[ModelsClient]
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://env-proxy.example")
    tools.list_models({})
    assert made[0].kwargs["base_url"] == "https://env-proxy.example"


def test_list_models_needs_a_key(
    monkeypatch: pytest.MonkeyPatch, made: List[ModelsClient]
) -> None:
    with pytest.raises(ValueError, match="No Anthropic API key"):
        tools.list_models({})
    # a section with its own server needs its own key, even with one in the environment
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    with pytest.raises(ValueError, match="needs its own api_key"):
        tools.list_models({"base_url": "https://proxy.example"})
    assert made == []


def test_a_refused_key(monkeypatch: pytest.MonkeyPatch, made: List[ModelsClient]) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    ModelsClient.answer = status_error(401, f"invalid x-api-key {KEY}")
    with pytest.raises(RuntimeError, match="Anthropic returned 401") as e:
        tools.list_models({})
    assert KEY not in str(e.value)


# ------------------------------------------------------------------------------ in the chat


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A config file of a user, in a home of the test's own."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AIMM_HOME", str(tmp_path / "aimm"))
    path = tmp_path / "config.toml"
    path.write_text('[ai.claude]\nprovider = "anthropic"\napi_key = "${MY_CLAUDE_KEY}"\n', "utf-8")
    return path


async def test_the_chat_runs_the_tool(
    config: Path, monkeypatch: pytest.MonkeyPatch, made: List[ModelsClient]
) -> None:
    monkeypatch.setenv("MY_CLAUDE_KEY", KEY)
    chat = ConfigTools(config)
    assert "anthropic.list_models" in chat.plugin_tools
    result = await chat.call("anthropic.list_models", {"match": "sonnet"})
    assert result["tool"] == "anthropic.list_models"
    assert [m["model"] for m in result["models"]] == ["claude-sonnet-5-5"]
    # the section's ${MY_CLAUDE_KEY} is read from the environment
    assert made[0].kwargs["api_key"] == KEY
    assert "anthropic.list_models" in guide.playbook("ai", {})


async def test_the_chat_returns_an_error(
    config: Path, monkeypatch: pytest.MonkeyPatch, made: List[ModelsClient]
) -> None:
    monkeypatch.setenv("MY_CLAUDE_KEY", KEY)
    ModelsClient.answer = status_error(401, f"invalid x-api-key {KEY}")
    result = await ConfigTools(config).call("anthropic.list_models", {"section": "ai.claude"})
    assert "Anthropic returned 401" in result["error"]
    assert KEY not in result["error"]
