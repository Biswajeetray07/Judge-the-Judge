"""
Who is who: the role and family of every model alias.

``load_roster()`` joins configs/roster.yaml (role, family) with the
Switchboard config in configs/models.yaml (provider, model id) and checks
that the two agree. It refuses to load when:

- an alias in models.yaml has no role and family in roster.yaml,
  or roster.yaml names an alias models.yaml doesn't have;
- an alias lists more than one model (a fallback chain);
- an alias uses a family that isn't declared.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator
from switchboard.config import SwitchboardConfig, load_config

from judge_the_judge.errors import ConfigError
from judge_the_judge.paths import MODELS_CONFIG_PATH, ROSTER_PATH

Role = Literal["judge", "candidate"]

# How a judge is related to the author of an answer it rates:
#   self    same underlying model (e.g. Qwen-27B rating Qwen-27B)
#   family  same family, different model (gpt-oss-120b rating gpt-oss-20b)
#   other   different family
Relation = Literal["self", "family", "other"]


class _StrictModel(BaseModel):
    # Unknown keys are an error, so a typo like "famliy" can't be ignored
    model_config = ConfigDict(extra="forbid", frozen=True)


class RosterFileEntry(_StrictModel):
    role: Role
    family: str


class RosterFile(_StrictModel):
    families: list[str]
    models: dict[str, RosterFileEntry]

    @model_validator(mode="after")
    def check_families(self):
        for alias, entry in self.models.items():
            if entry.family not in self.families:
                raise ValueError(
                    f"Alias '{alias}' uses family '{entry.family}', "
                    f"which is not in families: {self.families}"
                )
        return self


class ModelEntry(_StrictModel):
    """One alias with everything known about it."""

    alias: str
    role: Role
    family: str
    provider: str
    # The provider's model id, e.g. "openai/gpt-oss-120b". Two aliases
    # with the same provider and model_id are the same model.
    model_id: str


@dataclass(frozen=True)
class Roster:
    entries: dict[str, ModelEntry]

    def get(self, alias: str) -> ModelEntry:
        try:
            return self.entries[alias]
        except KeyError:
            raise ConfigError(f"Unknown alias: '{alias}'") from None

    def judges(self) -> list[ModelEntry]:
        return [e for e in self.entries.values() if e.role == "judge"]

    def candidates(self) -> list[ModelEntry]:
        return [e for e in self.entries.values() if e.role == "candidate"]

    def relation(self, judge_alias: str, author_alias: str) -> Relation:
        """How the judge relates to the model that wrote an answer."""

        judge = self.get(judge_alias)
        author = self.get(author_alias)

        if (judge.provider, judge.model_id) == (author.provider, author.model_id):
            return "self"
        if judge.family == author.family:
            return "family"
        return "other"


def load_roster(
    roster_path: str | Path = ROSTER_PATH,
    config: SwitchboardConfig | None = None,
) -> Roster:
    """
    Load and cross-check the roster. ``config`` defaults to the project's
    configs/models.yaml, loaded with Switchboard's own validator.
    """

    if config is None:
        config = load_config(MODELS_CONFIG_PATH)

    roster_file = _read_roster_file(Path(roster_path))

    config_aliases = set(config.aliases)
    roster_aliases = set(roster_file.models)

    if missing := sorted(config_aliases - roster_aliases):
        raise ConfigError(
            f"Aliases in models.yaml with no role/family in roster.yaml: {missing}"
        )
    if unknown := sorted(roster_aliases - config_aliases):
        raise ConfigError(f"Aliases in roster.yaml not found in models.yaml: {unknown}")

    entries: dict[str, ModelEntry] = {}

    for alias, roster_entry in roster_file.models.items():
        model_names = config.aliases[alias]

        if len(model_names) != 1:
            raise ConfigError(
                f"Alias '{alias}' lists {len(model_names)} models {model_names}. "
                "Experiments need exactly one: a fallback would silently "
                "change which model produced a result."
            )

        model = config.models[model_names[0]]
        entries[alias] = ModelEntry(
            alias=alias,
            role=roster_entry.role,
            family=roster_entry.family,
            provider=model.provider,
            model_id=model.id,
        )

    return Roster(entries=entries)


def _read_roster_file(path: Path) -> RosterFile:
    with path.open("r", encoding="utf-8") as file:
        raw: Any = yaml.safe_load(file)

    try:
        return RosterFile.model_validate(raw)
    except ValidationError as error:
        raise ConfigError(f"Invalid roster file {path}:\n{error}") from error
