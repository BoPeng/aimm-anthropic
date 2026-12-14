"""What aimm's configure chat can ask Anthropic: the models of the key, and their efforts.

aimm-configure offers it as ``anthropic.list_models`` (see ``AnthropicBackend.configure_tools``).
It only reads: it finds a model that the chat's AI then sets in the section. It is a plain
function; aimm-configure is optional.
"""

import os
from typing import Any, Dict, List, Mapping, Tuple

from .ai import API_KEY_ENV, BASE_URL_ENV, EFFORTS, request_error

# seconds the list may take
TIMEOUT = 30
# the most models a list returns
MAX_MODELS = 100
CONSOLE = "https://console.anthropic.com/settings/keys"


def section_client(section: Mapping[str, Any]) -> Tuple[Any, str]:
    """A client for the key and server of a section (or of the environment), and the key."""
    from anthropic import Anthropic

    base_url = section.get("base_url") or os.environ.get(BASE_URL_ENV) or None
    api_key = section.get("api_key")
    if not (isinstance(api_key, str) and api_key.strip()):
        if section.get("base_url"):
            # as in a section: the key in the environment goes with the environment's server
            raise ValueError(
                f'The section sets base_url, so it needs its own api_key, e.g. "${{{API_KEY_ENV}}}".'
            )
        api_key = os.environ.get(API_KEY_ENV, "").strip()
    if not api_key:
        raise ValueError(f"No Anthropic API key: set {API_KEY_ENV} (create a key at {CONSOLE}).")
    return (
        Anthropic(api_key=api_key.strip(), base_url=base_url, timeout=TIMEOUT, max_retries=0),
        api_key.strip(),
    )


def supported(capability: Any) -> bool | None:
    """Whether a capability of a model is supported; None if the API does not say."""
    value = getattr(capability, "supported", None)
    return value if isinstance(value, bool) else None


def efforts(capabilities: Any) -> List[str] | None:
    """The effort levels a model takes; [] for none, None if the API does not say."""
    effort = getattr(capabilities, "effort", None)
    if supported(effort) is None:
        return None
    if not supported(effort):
        return []
    return [level for level in EFFORTS if supported(getattr(effort, level, None))]


def describe(model: Any) -> Dict[str, Any]:
    """A model as the chat sees it: plain, small data."""
    found: Dict[str, Any] = {"model": model.id}
    name = getattr(model, "display_name", None)
    if name:
        found["name"] = name
    lifecycle = getattr(model, "lifecycle", None)
    if lifecycle and lifecycle != "active":
        found["lifecycle"] = lifecycle
    capabilities = getattr(model, "capabilities", None)
    levels = efforts(capabilities)
    if levels is not None:
        found["effort"] = levels
    images = supported(getattr(capabilities, "image_input", None))
    if images is not None:
        found["images"] = images
    return found


def list_models(section: Mapping[str, Any], match: str = "") -> Dict[str, Any]:
    """The models the key may use (``GET /v1/models``), newest first, without retired ones."""
    client, api_key = section_client(section)
    models: List[Dict[str, Any]] = []
    try:
        for model in client.models.list(limit=MAX_MODELS):
            if getattr(model, "lifecycle", None) == "retired":
                continue
            if match and match.lower() not in f"{model.id} {model.display_name}".lower():
                continue
            models.append(describe(model))
            if len(models) >= MAX_MODELS:
                break
    except Exception as e:
        # the error of the anthropic package may quote the key; this one never does
        raise request_error(e, api_key) from None
    return {
        "models": models,
        "note": (
            "effort lists the levels a model takes: set effort to one of them (low is enough "
            'to rate a listing), or to "" for a model whose effort is []. use_images needs a '
            "model with images true; a number (use_images = 3) sends up to that many photos."
        ),
    }


def ai_tools() -> List[Dict[str, Any]]:
    """The tools of an ``[ai.*]`` section of Anthropic."""
    return [
        {
            "name": "list_models",
            "help": (
                "The Claude models the section's key may use, newest first, with the effort "
                "levels and whether each takes images, for the model and effort options."
            ),
            "args": {"match": "(optional) part of a model id or name, e.g. sonnet"},
            "run": list_models,
        }
    ]


def ai_playbook(default_model: str) -> str:
    """How to set up an Anthropic ``[ai.*]`` section."""
    return (
        f"The key is an Anthropic API key (sk-ant-...): the user creates one at {CONSOLE} and "
        f"sets it as the environment variable {API_KEY_ENV}, which the section reads by default; "
        'api_key is only a reference such as "${MY_KEY}". A section with base_url (a proxy, '
        f"else {BASE_URL_ENV}) needs its own api_key. model defaults to {default_model}; "
        "anthropic.list_models lists the models of the key with the effort levels each takes "
        '(effort low by default; "" for a model without effort, such as Claude Haiku 4.5) '
        "and fails if the key is refused, so it also checks the key."
    )
