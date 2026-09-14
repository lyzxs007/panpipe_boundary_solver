from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .errors import ConfigError
from .utils import require

SUPPORTED_SCHEMA = "chunkpipe-boundary-input/v1"


@dataclass(frozen=True)
class InputConfig:
    path: Path
    raw: dict[str, Any]

    def section(self, name: str) -> dict[str, Any]:
        value = require(self.raw, name, "root")
        if not isinstance(value, dict):
            raise ConfigError(f"{name} must be a mapping")
        return value


def load_yaml(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    try:
        data = yaml.safe_load(source.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ConfigError(f"configuration file does not exist: {source}") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"invalid YAML in {source}: {error}") from error
    if not isinstance(data, dict):
        raise ConfigError("input YAML root must be a mapping")
    return data


def load_config(path: str | Path) -> InputConfig:
    source = Path(path).expanduser().resolve()
    raw = load_yaml(source)
    version = require(raw, "schema_version", "root")
    if version != SUPPORTED_SCHEMA:
        raise ConfigError(f"unsupported schema_version {version!r}; expected {SUPPORTED_SCHEMA!r}")
    for name in ("model", "training", "parallel", "workload_model", "chunking", "solver", "artifacts"):
        value = require(raw, name, "root")
        if not isinstance(value, dict):
            raise ConfigError(f"{name} must be a mapping")
    return InputConfig(path=source, raw=raw)
