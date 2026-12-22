"""Vendor registry and answer settings used by the runners."""

from __future__ import annotations

from dataclasses import dataclass

from brao.config.calibration import StudySettings
from brao.config.category import EntityRegistry, RequirementsFile
from brao.config.loader import LoadedConfig


@dataclass
class AgentPack:
    config: LoadedConfig
    model: StudySettings
    vendors: EntityRegistry


@dataclass
class Pack(AgentPack):
    """Fixed case panels additionally use a catalog of requirements."""

    requirements: RequirementsFile
