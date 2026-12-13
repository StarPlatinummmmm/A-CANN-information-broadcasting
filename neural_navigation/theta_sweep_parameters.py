"""Constants used by the fixed five-module main circuit."""

from __future__ import annotations

import math

THETA_CYCLE_STEPS = 100

NUM_MEC_MODULES = 3

MEC_SPACING_RATIO = math.sqrt(math.e)

MEC_REFERENCE_SPACING_MAX = 0.9

MEC_REFERENCE_MODULE_COUNT = 5

MEC_SPACING_MAX = MEC_REFERENCE_SPACING_MAX / MEC_SPACING_RATIO ** 2

MEC_SPACINGS = tuple(
    MEC_REFERENCE_SPACING_MAX
    * MEC_SPACING_RATIO ** (index - (MEC_REFERENCE_MODULE_COUNT - 1))
    for index in range(NUM_MEC_MODULES)
)

MEC_ANGLES = tuple(
    index * math.pi / (3.0 * MEC_REFERENCE_MODULE_COUNT)
    for index in range(NUM_MEC_MODULES)
)

MEC_MBAR = (4.0,) * NUM_MEC_MODULES

MEC_DIRECTION_GAIN = 1.00

MEC_DIRECTION_SHIFT = 0.190

MEC_LINEAR_SPEED_MIN = 2.0e-6

MEC_LINEAR_SPEED_MAX = 5.0e-5

HDC_MBAR_MODULES = (6.0, 7.0, 8.0)

MEC_PHASE_BUMP_WIDTH = 1.0

HPC_GRID_SIZE = 80

HPC_CONTEXT_GAIN = 120.0

HPC_CONTEXT_SCALE_SQUARED = False

HPC_PROJECTION_STRENGTH = 1.0

HPC_PROJECTION_STRENGTH_MODULES = tuple(96.0 * MEC_SPACINGS[-1] / spacing for spacing in MEC_SPACINGS)

HPC_TAU = 1.0

HPC_TAU_ADAPTATION = 2.0

HPC_ADAPTATION_MBAR = 1.0

HPC_ADAPTATION_STRENGTH = HPC_ADAPTATION_MBAR * HPC_TAU / HPC_TAU_ADAPTATION

HPC_RATE_BASELINE = 1.0

HPC_RATE_INHIBITION_REF = 0.10

HPC_RATE_INHIBITION_PER_NEURON = 0.0001

ACTIVITY_PRIOR = 200.0

def hpc_widths() -> tuple[float, ...]:
    """Match each dominant MEC recurrent kernel's physical standard deviation."""
    return tuple(MEC_PHASE_BUMP_WIDTH * s / (2.0 * math.pi) for s in MEC_SPACINGS)

def hpc_projection_widths(source_phase_widths=None) -> tuple[tuple[float, ...], ...]:
    """Phase-space projection width equals each source MEC's recurrent sigma."""
    widths = ((MEC_PHASE_BUMP_WIDTH,) * NUM_MEC_MODULES
              if source_phase_widths is None else tuple(source_phase_widths))
    if len(widths) != NUM_MEC_MODULES:
        raise ValueError(f"{NUM_MEC_MODULES} source MEC phase widths are required")
    if any(not math.isfinite(float(x)) or x <= 0 for x in widths):
        raise ValueError("Source phase widths must be finite and positive")
    return tuple(tuple(float(x) for x in widths) for _ in range(NUM_MEC_MODULES))

def hpc_inhibitions() -> tuple[float, ...]:
    """Convert the shared neuron-sum coefficient to the CANN's field units."""
    density = float((HPC_GRID_SIZE - 1) ** 2)
    return (HPC_RATE_INHIBITION_PER_NEURON * density,) * NUM_MEC_MODULES

HPC_PHASE_PROJECTION_WIDTH_MATRIX = hpc_projection_widths()

HPC_PHASE_PROJECTION_WIDTHS = tuple(HPC_PHASE_PROJECTION_WIDTH_MATRIX[i][i] for i in range(NUM_MEC_MODULES))

HPC_RECURRENT_STRENGTHS = (2.0,) * NUM_MEC_MODULES

def hpc_grid_sizes() -> tuple[int, ...]:
    """Five equal 80x80 (6400-neuron) whole-world place sheets."""

    return (HPC_GRID_SIZE,) * NUM_MEC_MODULES
