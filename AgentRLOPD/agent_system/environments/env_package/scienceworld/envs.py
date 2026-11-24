"""ScienceWorld environment exports; simulator itself stays CPU-importable."""
from agent_system.scienceworld_simulator import (
    ScienceWorldWorker, ScienceWorldMultiProcessEnv,
    scienceworld_projection, canonicalize_observation,
)
