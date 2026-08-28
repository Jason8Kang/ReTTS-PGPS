"""Shared Qwen-VL model-family detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


SUPPORTED_MODEL_FAMILIES = ("qwen2_vl", "qwen2_5_vl", "qwen3_vl")


def _family_from_config(config: Any) -> str | None:
    model_type = str(getattr(config, "model_type", "") or "").lower()
    if model_type in SUPPORTED_MODEL_FAMILIES:
        return model_type

    architectures = getattr(config, "architectures", None) or []
    architecture_text = " ".join(str(item).lower() for item in architectures)
    if "qwen2_5_vl" in architecture_text or "qwen2_5vl" in architecture_text:
        return "qwen2_5_vl"
    if "qwen2vl" in architecture_text or "qwen2_vl" in architecture_text:
        return "qwen2_vl"
    if "qwen3vl" in architecture_text or "qwen3_vl" in architecture_text:
        return "qwen3_vl"
    return None


def detect_model_family(model_name_or_path: str, trust_remote_code: bool = False) -> str:
    """Detect Qwen-VL family from model metadata, with name matching as fallback."""
    model_path = Path(model_name_or_path)
    local_config = model_path / "config.json"
    if local_config.is_file():
        with local_config.open("r", encoding="utf-8") as file:
            config_data = json.load(file)
        family = _family_from_config(type("Config", (), config_data)())
        if family:
            return family

    try:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
        family = _family_from_config(config)
        if family:
            return family
    except Exception:
        pass

    model_name = model_name_or_path.lower()
    if "qwen2.5-vl" in model_name or "qwen2_5_vl" in model_name:
        return "qwen2_5_vl"
    if "qwen2-vl" in model_name or "qwen2_vl" in model_name:
        return "qwen2_vl"
    if "qwen3-vl" in model_name or "qwen3_vl" in model_name or "qwen3" in model_name:
        return "qwen3_vl"

    supported = ", ".join(SUPPORTED_MODEL_FAMILIES)
    raise ValueError(
        f"Cannot detect the model family for '{model_name_or_path}'. "
        f"Supported config model_type values: {supported}."
    )
