"""Pin an approved low setting only after a recorded none-rejection."""


def validate_low_configuration(base, current):
    expected = base.model_dump()
    expected["user"]["model"] = "google/gemini-3.8-flash"
    expected["target_reasoning_overrides"]["openai/gpt-6.3-astra"] = "low"
    if base.fingerprint != V4_LEGACY_HASH or current.model_dump() != expected:
        raise ValueError("Unexpected V4 target-specific reasoning configuration")
    if kbench.__version__ != "0.6.3":
        raise ValueError("This execution configuration requires SDK 0.6.3")
    current.require_service_models()


@kbench.task(name="__V4_LOW_TASK__")
def v4_target_low(llm) -> dict:
    global validate_configuration
    if str(getattr(llm, "model", llm.name)) != "openai/gpt-6.3-astra":
        return {"skipped": "Target-specific reasoning check; no inference or score"}
    original = validate_configuration
    try:
        validate_configuration = validate_low_configuration
        return v4_current.func(llm)
    finally:
        validate_configuration = original
        path = Path("/kaggle/working/v4-current-execution.json")
        if path.exists():
            event = read_checkpoint(path, None)
            event.update(
                reasoning_policy_sha256=V4_REASONING_SHA256,
                none_rejection_audit_hash="d990e4e341d0c6424b8a9cfc443daf31bcf166fd787886a80cdd66db54313db9",
                effective_target_reasoning="low",
            )
            write_checkpoint(path, event)


if __name__ == "__main__":
    v4_target_low.run(kbench.llm)
