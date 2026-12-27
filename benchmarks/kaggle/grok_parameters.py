"""Grok transport repair: only supply missing parameterless function schemas."""

from copy import deepcopy
from typing import Literal


class GrokProtocol(KaggleProtocol):
    target_transport: Literal["chat-completions-empty-parameters"] = (
        "chat-completions-empty-parameters"
    )
    transport_sha256: str


def normalize_tools(request):
    changed = deepcopy(request)
    for tool in changed.get("tools", []):
        if tool.get("type") != "function" or not isinstance(tool.get("function"), dict):
            raise ValueError("Unexpected non-function tool")
        tool["function"].setdefault(
            "parameters", {"type": "object", "properties": {}, "required": []}
        )
    return changed


def validate_grok(base, current):
    clean = current.model_dump(exclude={"target_transport", "transport_sha256"})
    validate_original(base, OriginalProtocol.model_validate(clean))
    if current.transport_sha256 != GROK_ADAPTER_SHA256:
        raise ValueError("Changed Grok adapter")


@kbench.task(name="duma-v4-grok-parameters-preflight")
def grok_preflight(llm):
    global \
        KaggleProtocol, \
        V4_CONFIG, \
        validate_configuration, \
        validate_original, \
        OriginalProtocol
    if str(getattr(llm, "model", llm.name)) != "xai/grok-4.7":
        return {"skipped": "Grok-only compatibility; no inference or score"}
    OriginalProtocol, validate_original = KaggleProtocol, validate_configuration
    old_config = V4_CONFIG
    create = llm.client.chat.completions.create
    wire = Path("/kaggle/working/grok-effective-wire")
    wire.mkdir(exist_ok=True)
    index = 0

    def normalized(*args, **kwargs):
        nonlocal index
        if args:
            raise ValueError("Unexpected positional request")
        if kwargs.get("model") != "xai/grok-4.7":
            return create(**kwargs)
        index += 1
        effective = normalize_tools(kwargs)
        event = {"original": kwargs, "effective": effective}
        try:
            return create(**effective)
        except Exception as exc:
            event.update(error_type=type(exc).__name__, error_message=str(exc)[:2000])
            raise
        finally:
            write_checkpoint(wire / f"{index:06d}.json", event)

    try:
        KaggleProtocol = GrokProtocol
        V4_CONFIG = {**old_config, "transport_sha256": GROK_ADAPTER_SHA256}
        validate_configuration = validate_grok
        llm.client.chat.completions.create = normalized
        return v4_current.func(llm)
    finally:
        KaggleProtocol, V4_CONFIG, validate_configuration = (
            OriginalProtocol,
            old_config,
            validate_original,
        )
        llm.client.chat.completions.create = create


if __name__ == "__main__":
    grok_preflight.run(kbench.llm)
