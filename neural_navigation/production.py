import numpy as np
import brainpy.math as bm
from .config import DefaultConfig
from .models_theta_sweep_multi import ThetaSweepMultiModuleNet
class MainNetwork(ThetaSweepMultiModuleNet):
    def hpc_input_weights(self):
        weights=super().hpc_input_weights()
        main=np.diag(weights).copy()
        weights[:]=np.asarray([90.,60.,60.,60.,60.])[:,None]/4
        np.fill_diagonal(weights,main)
        return weights

def build_model(theta=1,seed=42):
    if theta not in (0,1):raise ValueError("theta must be 0 or 1")
    cfg=DefaultConfig();bm.set_dt(1.);bm.random.seed(seed)
    model=MainNetwork(cfg,theta_strength_hd=theta,theta_strength_gc=theta,
        theta_phase_offset_gc=cfg.theta_phase_offset_gc,enable_sensory_decoder=False)
    model.env=0;model.train=0;model.is_integrate=1;model.is_view_limit=0
    model.light="on";model.ratio_x=1.;model.ratio_y=1.;model.noise_stre=0.
    model.HPC_model.noise_stre=0.;model.HPC_model.rec_plastic=False
    assert all(h.m==.5 for h in model.HPC_model_list)
    assert all(m.Grid.m==.5 for m in model.MEC_model_list)
    return model
