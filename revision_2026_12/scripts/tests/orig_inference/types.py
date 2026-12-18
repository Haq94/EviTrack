# Minimal stubs of the original inference/types.py (not recovered).
from dataclasses import dataclass, field
from typing import Any, List
@dataclass
class Hypothesis:
    z_t: Any; wm_z_state: Any; wm_x_state: Any; q_z_state: Any; q_x_state: Any
    J: Any; E: Any; J_tbd: Any
@dataclass
class CostCounter:
    proposal: int = 0; transition: int = 0; emission: int = 0
    def add_proposal(self, n): self.proposal += n
    def add_transition(self, n): self.transition += n
    def add_emission(self, n): self.emission += n
@dataclass
class EviTrackState:
    hyps: List; t: int; cost: CostCounter
@dataclass
class StepStats:
    t: int; kept: int; candidates: int; cost: Any; extra: Any
