"""Hierarchical configuration.

``configs/`` is a tree of YAML files. Each folder is a *group* and each file in it an *option*::

    configs/
      config.yaml                     root: chooses one option per group
      model/scorer/modernbert_small.yaml
      train/scorer/default.yaml
      experiment/smoke.yaml           a bundle of overrides for one run

A file may start with a ``defaults`` list. In ``config.yaml`` each entry picks an option for a
group (``model/scorer: modernbert_small``) and the option's content is mounted at the matching
key path (``model.scorer``). Inside a group file an entry is a bare option name from the same
folder that the file inherits from. ``_self_`` marks where the file's own keys are merged
(last by default).

Command-line overrides:

``model/scorer=modernbert_base``   pick another option for a group
``train.scorer.lr=1e-4``           set one value
``experiment=smoke``               merge ``configs/experiment/smoke.yaml`` over everything; the
                                   file may hold a ``defaults`` list of group choices of its own
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from jccgym.runtime import repo_root

SELF = "_self_"


def config_dir() -> Path:
    return repo_root() / "configs"


def _read(path: Path) -> tuple[list, DictConfig]:
    if not path.is_file():
        folder = path.parent
        options = sorted(p.stem for p in folder.glob("*.yaml")) if folder.is_dir() else []
        raise FileNotFoundError(f"config option not found: {path} (available: {options})")
    cfg = OmegaConf.load(path)
    if cfg is None:
        cfg = OmegaConf.create({})
    defaults = list(OmegaConf.to_container(cfg.pop("defaults", OmegaConf.create([]))))
    return defaults, cfg


def _load_option(root: Path, group: str, option: str) -> DictConfig:
    """Load one option of a group, following same-folder inheritance."""
    defaults, own = _read(root / group / f"{option}.yaml")
    if SELF not in defaults:
        defaults.append(SELF)
    merged = OmegaConf.create({})
    for entry in defaults:
        if entry == SELF:
            merged = OmegaConf.merge(merged, own)
        elif isinstance(entry, str):
            merged = OmegaConf.merge(merged, _load_option(root, group, entry))
        else:
            raise ValueError(f"{group}/{option}.yaml: a group file may only inherit bare option names, got {entry!r}")
    return merged


def _mount(group: str, content: DictConfig) -> DictConfig:
    out: Any = content
    for key in reversed(group.split("/")):
        out = OmegaConf.create({key: out})
    return out


def _group_choices(defaults: list, where: str) -> dict[str, str]:
    choices: dict[str, str] = {}
    for entry in defaults:
        if entry == SELF:
            continue
        if not isinstance(entry, dict) or len(entry) != 1:
            raise ValueError(f"{where}: defaults entries must look like `group: option`, got {entry!r}")
        ((group, option),) = entry.items()
        choices[str(group)] = str(option)
    return choices


def load_config(overrides: list[str] | None = None, root: Path | str | None = None) -> DictConfig:
    """Compose the configuration tree and apply ``overrides``."""
    root = Path(root) if root is not None else config_dir()
    overrides = list(overrides or [])

    defaults, own = _read(root / "config.yaml")
    choices = _group_choices(defaults, "config.yaml")

    group_overrides: dict[str, str] = {}
    value_overrides: list[str] = []
    experiment: str | None = None
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override {item!r} is not of the form key=value")
        key, value = item.split("=", 1)
        key = key.lstrip("+")
        if key == "experiment":
            experiment = value
        elif (root / key).is_dir():
            group_overrides[key] = value
        else:
            value_overrides.append(f"{key}={value}")

    exp_cfg = OmegaConf.create({})
    if experiment is not None:
        exp_defaults, exp_cfg = _read(root / "experiment" / f"{experiment}.yaml")
        choices.update(_group_choices(exp_defaults, f"experiment/{experiment}.yaml"))
    choices.update(group_overrides)

    cfg = OmegaConf.create({})
    for group, option in choices.items():
        cfg = OmegaConf.merge(cfg, _mount(group, _load_option(root, group, option)))
    cfg = OmegaConf.merge(cfg, own, exp_cfg)
    if value_overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(value_overrides))
    cfg = OmegaConf.merge(cfg, {"choices": dict(choices), "experiment_name": experiment or "default"})
    OmegaConf.resolve(cfg)
    return cfg


def to_dict(cfg: DictConfig) -> dict:
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]


def save_config(cfg: DictConfig, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, path)
