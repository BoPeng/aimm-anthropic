"""Anthropic: [ai.*] sections, and requests to the Messages API (faked)."""

from __future__ import annotations

import base64
import subprocess
import sys
from typing import Any, List

import anthropic
import httpx2
import pytest
from aimm_core import ai as core_ai
from aimm_core.ai import (
    EVALUATE_SYSTEM,
    IMAGE_NOTE,
    SUMMARY_SYSTEM,
    SUMMARY_TIMEOUT,
    ListingImage,
    ai_backend_class,
    ai_section,
    retry_after,
    supported_ai_backends,
)
from aimm_core.marketplaces.base import ItemConfig, MarketplaceConfig
from aimm_core.testing import demo_listing

from aimm_anthropic import AnthropicBackend, AnthropicConfig, RequestError
from aimm_anthropic.ai import DEFAULT_TIMEOUT
from tests.conftest import KEY, FakeAnthropic, message

URL = "https://api.anthropic.com/v1/messages"
PHOTO = ListingImage("image/jpeg", base64.b64encode(b"jpeg").decode())


def backend(name: str = "anthropic", **values: Any) -> core_ai.AIBackend:
    config = ai_section(name, values)
    return ai_backend_class(config)(config)


def status_error(cls: Any, status: int, text: str, **headers: str) -> Exception:
    """An error of the anthropic package for a response with ``status``."""
    response = httpx2.Response(
        status, headers=headers, request=httpx2.Request("POST", URL), json={"error": text}
    )
    return cls(f"Error code: {status} - {text}", response=response, body=None)


# ------------------------------------------------------------------------------ sections


def test_the_provider_is_registered() -> None:
    assert supported_ai_backends["anthropic"] is AnthropicBackend


def test_a_section_by_name_reads_its_key_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, clients: List[FakeAnthropic]
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    config = ai_section("anthropic", {})
    assert isinstance(config, AnthropicConfig)
    assert (config.provider, config.api_key) == ("anthropic", KEY)
    ai = ai_backend_class(config)(config)
    assert isinstance(ai, AnthropicBackend) and ai.model == "claude-sonnet-5-5"
    ai.connect()
    (client,) = clients
    assert client.kwargs == {
        "api_key": KEY,
        "base_url": None,
        "timeout": DEFAULT_TIMEOUT,
        # every request goes through aimm's retries
        "max_retries": 0,
    }
    # one client, until a failed request drops it
    ai.connect()
    assert len(clients) == 1


def test_provider_selects_anthropic() -> None:
    config = ai_section("claude", {"provider": "Anthropic", "api_key": KEY, "model": "claude-x"})
    assert config.provider == "anthropic" and ai_backend_class(config) is AnthropicBackend


def test_a_key_is_required() -> None:
    with pytest.raises(ValueError, match=r"requires a string api_key.*ANTHROPIC_API_KEY"):
        ai_section("anthropic", {})
    # unless the section is disabled
    assert ai_section("anthropic", {"enabled": False}).api_key is None


def test_a_sections_own_key_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    assert ai_section("anthropic", {"api_key": " sk-own "}).api_key == "sk-own"


def test_the_base_url_of_the_environment(
    monkeypatch: pytest.MonkeyPatch, clients: List[FakeAnthropic]
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://proxy.example")
    backend().connect()
    assert clients[0].kwargs["base_url"] == "https://proxy.example"
    assert clients[0].kwargs["api_key"] == KEY


def test_a_sections_base_url_needs_its_own_key(
    monkeypatch: pytest.MonkeyPatch, clients: List[FakeAnthropic]
) -> None:
    # the key in the environment is not sent to another server
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://proxy.example")
    with pytest.raises(ValueError, match="sets base_url, so it requires its own api_key"):
        ai_section("anthropic", {"base_url": "https://other.example"})
    backend(base_url="https://other.example", api_key="own").connect()
    assert clients[0].kwargs["base_url"] == "https://other.example"
    assert clients[0].kwargs["api_key"] == "own"


def test_options_are_checked() -> None:
    with pytest.raises(ValueError, match="effort must be"):
        ai_section("anthropic", {"api_key": KEY, "effort": "none"})
    with pytest.raises(ValueError, match="max_tokens must be"):
        ai_section("anthropic", {"api_key": KEY, "max_tokens": 0})
    # an option of another provider is not one of this provider
    with pytest.raises(ValueError, match="no option image_detail"):
        ai_section("anthropic", {"api_key": KEY, "image_detail": "low"})


def test_hooks() -> None:
    assert AnthropicBackend.starter_config() == (
        '[ai.anthropic]\n# api_key = "${ANTHROPIC_API_KEY}"\nmodel = "claude-sonnet-5-5"\n'
    )
    assert AnthropicBackend.starter_config("claude").startswith("[ai.claude]\n")
    assert "ANTHROPIC_BASE_URL" in AnthropicBackend.option_help()["base_url"]
    assert AnthropicBackend.display_name == "Anthropic"


def test_importing_the_plugin_does_not_load_anthropic() -> None:
    code = (
        "import sys, aimm_anthropic\n"
        "from aimm_core.ai import supported_ai_backends\n"
        "assert 'anthropic' in supported_ai_backends\n"
        "print('anthropic' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


# ------------------------------------------------------------------------------ requests


def test_a_request(clients: List[FakeAnthropic]) -> None:
    ai = backend(api_key=KEY)
    ai.connect()
    assert ai.complete("system", "prompt", timeout=30) == "Rating 4: Good match."
    (request,) = clients[0].requests
    assert request == {
        "model": "claude-sonnet-5-5",
        "max_tokens": 4096,
        "system": "system",
        "messages": [{"role": "user", "content": "prompt"}],
        "timeout": 30,
        "output_config": {"effort": "low"},
    }
    ai.complete("system", "prompt")
    assert clients[0].requests[1]["timeout"] == DEFAULT_TIMEOUT


def test_effort_can_be_left_to_the_model(clients: List[FakeAnthropic]) -> None:
    ai = backend(api_key=KEY, model="claude-haiku-4-5", effort="", max_tokens=1024)
    ai.connect()
    ai.complete("system", "prompt")
    (request,) = clients[0].requests
    assert "output_config" not in request
    assert (request["model"], request["max_tokens"]) == ("claude-haiku-4-5", 1024)


def test_a_request_with_the_photo(clients: List[FakeAnthropic]) -> None:
    ai = backend(api_key=KEY)
    ai.connect()
    ai.complete("system", "prompt", PHOTO)
    content = clients[0].requests[0]["messages"][0]["content"]
    assert content == [
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": PHOTO.data},
        },
        {"type": "text", "text": "prompt"},
    ]


def test_a_request_with_several_photos(clients: List[FakeAnthropic]) -> None:
    other = ListingImage("image/png", base64.b64encode(b"second").decode())
    ai = backend(api_key=KEY)
    ai.connect()
    ai.complete("system", "prompt", PHOTO, images=[other])
    content = clients[0].requests[0]["messages"][0]["content"]
    assert [part["type"] for part in content] == ["image", "image", "text"]
    assert [part["source"]["data"] for part in content[:2]] == [PHOTO.data, other.data]
    assert content[1]["source"]["media_type"] == "image/png"


def test_use_images_a_number_sends_that_many_photos(
    clients: List[FakeAnthropic], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(core_ai, "fetch_listing_image", lambda url, max_side: PHOTO)
    ai = backend(api_key=KEY, use_images=3)
    listing = demo_listing("1", "Trek", image="https://demo.example/1.jpg")
    listing.images = [f"https://demo.example/{i}.jpg" for i in (1, 2, 3, 4)]
    ai.evaluate(listing, ITEM, MARKET)
    content = clients[0].requests[0]["messages"][0]["content"]
    assert [part["type"] for part in content] == ["image", "image", "image", "text"]


def test_token_usage_is_reported(clients: List[FakeAnthropic]) -> None:
    ai = backend(api_key=KEY)
    ai.connect()
    clients[0].answers = [message(input_tokens=120, output_tokens=30)]
    ai.complete("system", "prompt")
    assert ai.last_usage == (120, 30)


def test_a_refusal_is_an_error(clients: List[FakeAnthropic]) -> None:
    ai = backend(api_key=KEY)
    ai.connect()
    clients[0].answers = [message("", stop_reason="refusal")]
    with pytest.raises(RuntimeError, match="declined"):
        ai.complete("system", "prompt")


@pytest.mark.parametrize(
    ("error", "detail"),
    [
        (
            status_error(anthropic.AuthenticationError, 401, f"invalid x-api-key {KEY}"),
            "Anthropic returned 401: Error code: 401 - invalid x-api-key <redacted>",
        ),
        (
            anthropic.APIConnectionError(request=httpx2.Request("POST", URL)),
            "Anthropic failed (APIConnectionError): Connection error.",
        ),
        (ValueError(f"bad {KEY}"), "Anthropic failed (ValueError): bad <redacted>"),
    ],
)
def test_errors_never_show_the_key(
    clients: List[FakeAnthropic], error: Exception, detail: str
) -> None:
    ai = backend(api_key=KEY)
    ai.connect()
    clients[0].answers = [error]
    with pytest.raises(RequestError) as raised:
        ai.complete("system", "prompt")
    assert str(raised.value) == detail and KEY not in str(raised.value)
    # nor does the error it replaces show in a traceback
    assert raised.value.__cause__ is None and raised.value.__suppress_context__


def test_a_rate_limited_request_says_how_long_to_wait(clients: List[FakeAnthropic]) -> None:
    ai = backend(api_key=KEY)
    ai.connect()
    clients[0].answers = [
        status_error(anthropic.RateLimitError, 429, "slow down", **{"retry-after": "12"})
    ]
    with pytest.raises(RequestError) as raised:
        ai.complete("system", "prompt")
    assert raised.value.status_code == 429 and retry_after(raised.value) == 12


# ----------------------------------------------------------- through aimm's AI layer


ITEM = ItemConfig(name="bike", search_phrases=["road bike"])
MARKET = MarketplaceConfig(name="home")


def test_evaluate(clients: List[FakeAnthropic]) -> None:
    ai = backend(api_key=KEY)
    res = ai.evaluate(demo_listing("1", "Trek road bike"), ITEM, MARKET)
    assert (res.score, res.comment, res.name) == (4, "Good match.", "anthropic")
    (request,) = clients[0].requests
    assert request["system"] == EVALUATE_SYSTEM
    assert "Trek road bike" in request["messages"][0]["content"]


def test_evaluate_sends_a_small_photo(
    clients: List[FakeAnthropic], monkeypatch: pytest.MonkeyPatch
) -> None:
    sizes: List[int] = []

    def fetch(url: str, max_side: int) -> ListingImage:
        sizes.append(max_side)
        return PHOTO

    monkeypatch.setattr(core_ai, "fetch_listing_image", fetch)
    ai = backend(api_key=KEY)
    ai.evaluate(demo_listing("1", "Trek", image="https://demo.example/1.jpg"), ITEM, MARKET)
    photo, text = clients[0].requests[0]["messages"][0]["content"]
    assert photo["source"]["data"] == PHOTO.data and IMAGE_NOTE in text["text"]
    assert sizes == [400]


def test_evaluate_retries_after_a_rate_limit(
    clients: List[FakeAnthropic], monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: List[float] = []
    monkeypatch.setattr(core_ai.time, "sleep", sleeps.append)
    ai = backend(api_key=KEY)
    ai.connect()
    clients[0].answers = [
        status_error(anthropic.RateLimitError, 429, "slow", **{"retry-after": "3"})
    ]
    res = ai.evaluate(demo_listing("1", "Trek"), ITEM, MARKET)
    assert res.score == 4 and sleeps == [3]
    # a failed request makes a new client
    assert len(clients) == 2


def test_summarize(clients: List[FakeAnthropic]) -> None:
    ai = backend(api_key=KEY)
    ai.connect()
    clients[0].answers = [message("  The Trek looks good.  ")]
    assert ai.summarize("Summarize the day") == "The Trek looks good."
    request = clients[0].requests[0]
    assert request["system"] == SUMMARY_SYSTEM
    assert request["timeout"] == SUMMARY_TIMEOUT
