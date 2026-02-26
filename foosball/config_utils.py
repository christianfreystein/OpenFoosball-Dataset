from __future__ import annotations

from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar


T = TypeVar("T")


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except Exception as e:
        raise ImportError(
            "PyYAML is required to load .yaml config files. Please install pyyaml in your environment."
        ) from e

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a YAML mapping/object at the top level: {path}")
    return data


def _filter_keys_for_dataclass(data: dict[str, Any], cls: type) -> dict[str, Any]:
    allowed = {f.name for f in fields(cls)}
    return {k: v for k, v in data.items() if k in allowed}


def load_config(config_path: str) -> dict[str, Any]:
    path = Path(config_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")

    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        return _read_yaml(path)

    raise ValueError(f"Unsupported config extension: {suffix}. Expected .yaml/.yml")


def load_dataclass_from_yaml(config_path: str, cls: type[T]) -> T:
    if not is_dataclass(cls):
        raise TypeError("cls must be a dataclass type")

    raw = load_config(config_path)
    filtered = _filter_keys_for_dataclass(raw, cls)

    return cls(**filtered)
