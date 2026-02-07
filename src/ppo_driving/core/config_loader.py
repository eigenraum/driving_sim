from __future__ import annotations

from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text())
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping, got {type(data)}")
    return data


def apply_config(target: Any, data: dict[str, Any]) -> None:
    if not isinstance(data, dict):
        return
    if not is_dataclass(target):
        raise TypeError("apply_config expects a dataclass instance")
    for field in fields(target):
        if field.name not in data:
            continue
        value = data[field.name]
        current = getattr(target, field.name)
        if is_dataclass(current):
            if isinstance(value, dict):
                apply_config(current, value)
        else:
            setattr(target, field.name, value)
