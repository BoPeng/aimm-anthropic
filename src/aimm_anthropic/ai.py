"""Anthropic's Claude, through the Messages API.

The ``anthropic`` package is imported when a section first connects, not when aimm starts.
"""

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Mapping, Sequence, Type

from aimm_core.ai import AIBackend, AIConfig, ListingImage
from aimm_core.utils import hilight

if TYPE_CHECKING:
    from anthropic import Anthropic

API_KEY_ENV = "ANTHROPIC_API_KEY"
BASE_URL_ENV = "ANTHROPIC_BASE_URL"
# seconds a request may take when the section sets no timeout
DEFAULT_TIMEOUT = 120
EFFORTS = ("low", "medium", "high", "xhigh", "max")


def redact(text: str, secret: str | None) -> str:
    """``text`` without ``secret``."""
    return text.replace(secret, "<redacted>") if secret else text


class RequestError(RuntimeError):
    """A request Anthropic did not answer.

    It keeps the ``status_code`` and ``response`` of the error it replaces, so that aimm waits
    as long as a rate-limited (429) request asks. Its message never includes the key.
    """

    def __init__(
        self: "RequestError", message: str, status_code: int | None = None, response: Any = None
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response = response


def request_error(error: Exception, api_key: str | None) -> RequestError:
    """A ``RequestError`` for an error of the anthropic package, without the key."""
    status = getattr(error, "status_code", None)
    detail = redact(str(error), api_key)[:300] or type(error).__name__
    what = f"returned {status}" if status is not None else f"failed ({type(error).__name__})"
    return RequestError(f"Anthropic {what}: {detail}", status, getattr(error, "response", None))


@dataclass
class AnthropicConfig(AIConfig):
    """An ``[ai.*]`` section of Anthropic: its key is ANTHROPIC_API_KEY unless it sets api_key."""

    api_key_env: ClassVar[str | None] = API_KEY_ENV
    requires_api_key: ClassVar[bool] = True

    # the longest answer, in tokens, thinking included
    max_tokens: int = 4096
    # how much the model thinks before it answers; "" leaves it to the model (for models
    # without effort, such as Claude Haiku 4.5)
    effort: str = "low"

    def handle_api_key(self: "AnthropicConfig") -> None:
        # the key in the environment goes with the environment's server: a section that
        # sends its requests elsewhere (base_url) sets its own key
        if self.base_url is not None and self.api_key is None and self.enabled is not False:
            raise ValueError(
                f"AI service {hilight(self.name)} sets base_url, so it requires its own "
                f'api_key, e.g. api_key = "${{{API_KEY_ENV}}}".'
            )
        super().handle_api_key()

    def handle_max_tokens(self: "AnthropicConfig") -> None:
        if not isinstance(self.max_tokens, int) or self.max_tokens <= 0:
            raise ValueError(
                f"AI service {hilight(self.name)} max_tokens must be a positive integer."
            )

    def handle_effort(self: "AnthropicConfig") -> None:
        if not isinstance(self.effort, str) or self.effort not in ("", *EFFORTS):
            raise ValueError(
                f"AI service {hilight(self.name)} effort must be {', '.join(EFFORTS)}, or \"\" "
                "for a model without effort."
            )


class AnthropicBackend(AIBackend):
    """Anthropic's Messages API."""

    display_name = "Anthropic"
    type_description = "Anthropic's Claude models"
    config_class = AnthropicConfig
    default_model = "claude-sonnet-5-5"
    # Anthropic charges about width x height / 750 tokens for a photo and has no detail
    # option, so a smaller photo keeps it near the cost of OpenAI's low detail
    image_max_side = 400
    multiple_images = True
    config: AnthropicConfig
    client: "Anthropic | None"

    @classmethod
    def starter_config(cls: Type["AnthropicBackend"], provider: str = "") -> str:
        return (
            f"[ai.{provider or 'anthropic'}]\n"
            f'# api_key = "${{{API_KEY_ENV}}}"\n'
            f'model = "{cls.default_model}"\n'
        )

    @classmethod
    def option_help(cls: Type["AnthropicBackend"]) -> Mapping[str, Any]:
        return {
            "model": f"The Claude model to use; {cls.default_model} by default.",
            "api_key": (
                f"The Anthropic API key; by default the environment variable {API_KEY_ENV}, "
                "unless the section sets base_url."
            ),
            "base_url": (
                f"Another address of the Messages API, such as a proxy; by default "
                f"{BASE_URL_ENV}, else Anthropic's own."
            ),
            "max_tokens": "The longest answer in tokens, thinking included; 4096 by default.",
            "effort": (
                "How much the model thinks before it answers: low (the default, enough to rate "
                'a listing), medium, high, xhigh or max; "" for a model without effort, such '
                "as Claude Haiku 4.5."
            ),
        }

    @classmethod
    def configure_tools(cls: Type["AnthropicBackend"], provider: str) -> List[Dict[str, Any]]:
        """The tools of aimm's configure chat: list the models of the key."""
        from .configure import ai_tools

        return ai_tools()

    @classmethod
    def playbook(cls: Type["AnthropicBackend"], kind: str) -> str:
        """How to set up an Anthropic ``[ai.*]`` section, for aimm's configure chat."""
        from .configure import ai_playbook

        return ai_playbook(cls.default_model) if kind == "ai" else ""

    @property
    def base_url(self: "AnthropicBackend") -> str | None:
        """Where requests go: the section's base_url, else ANTHROPIC_BASE_URL, else Anthropic's."""
        return self.config.base_url or os.environ.get(BASE_URL_ENV) or None

    def connect(self: "AnthropicBackend") -> None:
        if self.client is None:
            from anthropic import Anthropic

            # no retries in the client: aimm retries, and spaces requests by rate_limit
            self.client = Anthropic(
                api_key=self.config.api_key,
                base_url=self.base_url,
                timeout=DEFAULT_TIMEOUT,
                max_retries=0,
            )
            if self.logger:
                self.logger.info(f"""{hilight("[AI]", "name")} {self.config.name} connected.""")

    def complete(
        self: "AnthropicBackend",
        system: str,
        prompt: str,
        image: ListingImage | None = None,
        timeout: float | None = None,
        images: Sequence[ListingImage] = (),
    ) -> str:
        assert self.client is not None
        content: Any = prompt
        if image is not None:
            content = [
                *(
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": x.media_type, "data": x.data},
                    }
                    for x in (image, *images)
                ),
                {"type": "text", "text": prompt},
            ]
        options: Dict[str, Any] = {}
        if self.config.effort:
            options["output_config"] = {"effort": self.config.effort}
        try:
            response: Any = self.client.messages.create(
                model=self.model or "",
                max_tokens=self.config.max_tokens,
                system=system,
                messages=[{"role": "user", "content": content}],
                timeout=timeout or DEFAULT_TIMEOUT,
                **options,
            )
        except Exception as e:
            # the error of the anthropic package may quote the key; this one never does
            raise request_error(e, self.config.api_key) from None
        usage = getattr(response, "usage", None)
        sent = getattr(usage, "input_tokens", None)
        received = getattr(usage, "output_tokens", None)
        if isinstance(sent, int) and isinstance(received, int):
            self.last_usage = (sent, received)
        if response.stop_reason == "refusal":
            raise RuntimeError("Anthropic declined to answer")
        # the answer is in the text blocks; thinking blocks are the model's own
        return "".join(block.text for block in response.content if block.type == "text")
