"""Apply the authorized low fallback after Grok's explicit none rejection."""


def validate_grok_low(base, current):
    expected = base.model_dump()
    expected["user"]["model"] = "google/gemini-3.8-flash"
    expected["target_reasoning_overrides"]["xai/grok-4.7"] = "low"
    if base.fingerprint != V4_LEGACY_HASH or current.model_dump() != expected:
        raise ValueError("Unexpected Grok low configuration")
    if kbench.__version__ != "0.6.3":
        raise ValueError("Unexpected SDK")
    current.require_service_models()


@kbench.task(name="duma-v4-grok-low-preflight")
def grok_low(llm):
    global V4_CONFIG, validate_configuration
    if str(getattr(llm, "model", llm.name)) != "xai/grok-4.7":
        return {"skipped": "Grok-only compatibility; no inference or score"}
    old, validator = V4_CONFIG, validate_configuration
    try:
        V4_CONFIG = deepcopy(old)
        V4_CONFIG["target_reasoning_overrides"]["xai/grok-4.7"] = "low"
        validate_configuration = validate_grok_low
        return grok_preflight.func(llm)
    finally:
        V4_CONFIG, validate_configuration = old, validator
        path = Path("/kaggle/working/v4-current-execution.json")
        if path.exists():
            event = read_checkpoint(path, None)
            event.update(
                reasoning_policy_sha256=GROK_LOW_SHA256,
                none_rejection_audit_hash="b32c737bbc14435965df848d21d720ab96dee7403515144bdacf73bc5118dd14",
            )
            write_checkpoint(path, event)


if __name__ == "__main__":
    grok_low.run(kbench.llm)
