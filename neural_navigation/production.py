import numpy as np
import brainpy.math as bm
from .config import DefaultConfig
from .models_theta_sweep_multi import ThetaSweepMultiModuleNet


class MainNetwork(ThetaSweepMultiModuleNet):
    def hpc_input_weights(self):
        weights = super().hpc_input_weights()
        main = np.diag(weights).copy()
        weights[:] = np.asarray([90.0, 60.0, 60.0, 60.0, 60.0])[:, None] / 4
        np.fill_diagonal(weights, main)
        return weights


def circuit_config(circuit):
    cfg = DefaultConfig()
    if circuit == "same-scale":
        # Repeat the middle spacing and its inverse-spacing projection gain.
        # The explicit geometry also sets each corresponding place-field width.
        cfg.mec_spacings = [cfg.mec_spacings[2]] * 5
        cfg.hpc_projection_strength_modules = [
            cfg.hpc_projection_strength_modules[2]
        ] * 5
    elif circuit == "no-recurrence":
        cfg.hpc_recurrent_strength_modules = [0.0] * 5
    elif circuit != "full":
        raise ValueError(circuit)
    return cfg


def build_model(theta=1, seed=42, *, circuit="full"):
    if not 0 <= theta <= 1:
        raise ValueError("theta must be in [0, 1]")
    cfg = circuit_config(circuit)
    bm.set_dt(1.0)
    bm.random.seed(seed)
    model = MainNetwork(
        cfg,
        theta_strength_hd=theta,
        theta_strength_gc=theta,
        theta_phase_offset_gc=cfg.theta_phase_offset_gc,
        enable_sensory_decoder=False,
    )
    model.env = 0
    model.train = 0
    model.is_integrate = 1
    model.is_view_limit = 0
    model.light = "on"
    model.ratio_x = 1.0
    model.ratio_y = 1.0
    model.noise_stre = 0.0
    model.HPC_model.noise_stre = 0.0
    model.HPC_model.rec_plastic = False
    assert all(h.m == 0.5 for h in model.HPC_model_list)
    assert all(m.Grid.m == 0.5 for m in model.MEC_model_list)
    return model
