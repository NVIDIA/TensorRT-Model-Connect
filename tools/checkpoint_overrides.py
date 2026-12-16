_CHECKPOINT_OVERRIDE_ALIASES = {
    "timm_xcit": ("TRTMC_TIMM_TIMM_XCIT_MODEL_DIR",),
}


def checkpoint_override_names(family: str) -> tuple[str, ...]:
    return (f"TRTMC_{family.upper()}_MODEL_DIR", *_CHECKPOINT_OVERRIDE_ALIASES.get(family, ()))
