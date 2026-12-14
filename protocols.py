"""Training conditions. Time is in integer 1 ms steps throughout."""

from dataclasses import dataclass

MAIN_STEPS = 400_000
LONG_STEPS = 4_000_000
STOPS = [
    0,
    1000,
    5000,
    10000,
    20000,
    50000,
    100000,
    150000,
    200000,
    250000,
    300000,
    350000,
    400000,
]
ON_RATE = 0.53836008
OFF_RATE = 0.14859943
ANNEAL = (
    (0, 1.0),
    (600_000, 0.8),
    (1_000_000, 0.6),
    (1_400_000, 0.4),
    (1_800_000, 0.2),
)
FIXED = {f"fixed-{x:g}": x for x in (0.0, 0.25, 0.5, 0.75, 1.0)}
ABLATIONS = ("same-scale", "no-recurrence", *FIXED)
SCHEDULES = ("off", "on", "annealed")


@dataclass(frozen=True)
class Protocol:
    name: str
    duration: int
    schedule: tuple
    circuit: str = "full"
    coefficient: float = ON_RATE

    def theta_at(self, step):
        return next(value for start, value in reversed(self.schedule) if step >= start)

    def settings(self, seed, steps, smoke):
        info = dict(
            smoke=smoke,
            seed=seed,
            theta=self.theta_at(0),
            steps=steps,
            coefficient=self.coefficient,
            backend="neural_dynamics",
            adaptation="retained",
            query_steps=2800,
            region_horizon=self.duration,
        )
        if self.name != "main":
            info.update(
                condition=self.name,
                circuit=self.circuit,
                schedule=[list(pair) for pair in self.schedule],
            )
        return info


def protocol(name, theta=None):
    if name == "main" and theta in (0, 1):
        return Protocol(
            name, MAIN_STEPS, ((0, theta),), coefficient=ON_RATE if theta else OFF_RATE
        )
    if name in ABLATIONS:
        return Protocol(
            name,
            MAIN_STEPS,
            ((0, FIXED.get(name, 1.0)),),
            "full" if name in FIXED else name,
        )
    if name in SCHEDULES:
        return Protocol(
            name,
            LONG_STEPS,
            ANNEAL if name == "annealed" else ((0, float(name == "on")),),
        )
    raise ValueError(f"Unknown protocol {name} or missing theta")
