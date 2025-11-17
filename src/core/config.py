from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class AppConfig:
    raw: Dict[str, Any]

    def get(self, section: str, key: str, default: Any | None = None) -> Any:
        section_data = self.raw.get(section) or {}
        return section_data.get(key, default)


def load_config() -> AppConfig:
    cfg_path = Path("config/app_config.yaml")
    if not cfg_path.exists():
        cfg_path = Path("config/app_config.example.yaml")
    if not cfg_path.exists():
        raise FileNotFoundError("No config/app_config.yaml or app_config.example.yaml found.")
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return AppConfig(raw=data)


CONFIG: AppConfig = load_config()
