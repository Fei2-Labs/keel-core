"""User configuration and data directory resolution."""
from __future__ import annotations

import json
import os
from pathlib import Path

CONFIG_DIR = Path.home() / ".config" / "keel"
CONFIG_PATH = CONFIG_DIR / "config.json"
DEFAULT_DATA_DIR = Path.home() / "Keel"


def load_config() -> dict:
    if not CONFIG_PATH.exists():
        return {}
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def save_config(cfg: dict) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def get_data_dir() -> Path:
    env_dir = os.environ.get("KEEL_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    cfg = load_config()
    if cfg.get("data_dir"):
        return Path(cfg["data_dir"]).expanduser().resolve()
    repo_default = Path(__file__).resolve().parent.parent
    if (repo_default / "projects" / "_template").exists():
        return repo_default
    return DEFAULT_DATA_DIR


def is_initialized() -> bool:
    if os.environ.get("KEEL_DATA_DIR"):
        return True
    cfg = load_config()
    return bool(cfg.get("initialized") and cfg.get("data_dir"))


# ── Model routing by tier ──────────────────────────────────────────

DEFAULT_MODEL_TIERS = {"fast": None, "capable": None}  # None = use default client


def get_model_routing() -> dict[str, str | None]:
    """Return {tier: model_name_or_None} from user config."""
    return {**DEFAULT_MODEL_TIERS, **load_config().get("model_routing", {})}


def set_model_routing(tier: str, model: str | None) -> dict[str, str | None]:
    """Set a tier→model mapping and persist."""
    cfg = load_config()
    routing = cfg.get("model_routing", {})
    if model:
        routing[tier] = model
    else:
        routing.pop(tier, None)
    cfg["model_routing"] = routing
    save_config(cfg)
    return {**DEFAULT_MODEL_TIERS, **routing}


def get_approval_config() -> dict:
    """The `approval` object of the user config: `thresholds`, `tiers`, `write_roots` (all optional)."""
    cfg = load_config().get("approval")
    return cfg if isinstance(cfg, dict) else {}


def initialize(data_dir: str | Path, copy_example: bool = True, folder_template: str = "") -> dict:
    from shutil import copytree

    target = Path(data_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    (target / "projects").mkdir(parents=True, exist_ok=True)

    repo_root = Path(__file__).resolve().parent.parent
    repo_template = repo_root / "projects" / "_template"
    user_template = target / "projects" / "_template"
    if repo_template.exists() and not user_template.exists():
        copytree(repo_template, user_template)

    # Apply folder structure template to _template
    if folder_template:
        from core.project_templates import scaffold_folders
        scaffold_folders(user_template, folder_template)

    if copy_example:
        repo_example = repo_root / "projects" / "example-alpha-launch"
        user_example = target / "projects" / "example-alpha-launch"
        if repo_example.exists() and not user_example.exists():
            copytree(repo_example, user_example)

    cfg = {
        "data_dir": str(target),
        "initialized": True,
        "folder_template": folder_template,
    }
    save_config(cfg)
    return cfg
