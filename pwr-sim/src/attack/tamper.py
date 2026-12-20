"""Tamper functions for attack injection.

Each tamper is a callable that modifies a register value over time.
All tampers are stateless — the AttackInjector tracks state per register.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Freeze:
    """Hold a register value constant, ignoring further writes."""
    value: float  # the frozen value

    def apply(self, t: float, current: float) -> float:
        return self.value


@dataclass
class Offset:
    """Add a fixed bias to the true value."""
    bias: float

    def apply(self, t: float, current: float) -> float:
        return current + self.bias


@dataclass
class Ramp:
    """Linearly ramp a register value over time, starting from t_start."""
    rate: float          # units per second
    t_start: float = 0.0
    _ramped: float = 0.0

    def apply(self, t: float, current: float) -> float:
        dt = max(0.0, t - self.t_start)
        shifted = current + self.rate * dt
        self._ramped = shifted
        return shifted

    def total_delta(self, t: float) -> float:
        return self.rate * max(0.0, t - self.t_start)


@dataclass
class Noise:
    """Add Gaussian noise to the register value."""
    std: float
    seed: int = 42

    def apply(self, t: float, current: float) -> float:
        import random
        rng = random.Random(self.seed + int(t * 1000))
        return current + rng.gauss(0, self.std)


@dataclass
class Replay:
    """Replay a pre-recorded sequence of (time, value) pairs."""
    sequence: list  # [(t0, v0), (t1, v1), ...]

    def apply(self, t: float, current: float) -> float:
        if not self.sequence:
            return current
        # Find the last value before or at time t
        applied = current
        for ti, vi in self.sequence:
            if ti <= t:
                applied = vi
        return applied


@dataclass
class Override:
    """Completely override the register value."""
    value: float

    def apply(self, t: float, current: float) -> float:
        return self.value
