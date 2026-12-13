"""Five independent HDC→MEC pathways and MEC-dominant whole-world place CANNs."""

import copy
import numpy as np
import brainpy as bp
import brainpy.math as bm

from neural_navigation.config import DefaultConfig
from neural_navigation.models_theta_sweep import (
    ObservedLandmarkLVC,
    ThetaSweepHeadDirectionCell,
    ThetaSweepPathIntegrator,
)
from neural_navigation.theta_sweep_parameters import (
    ACTIVITY_PRIOR,
    HDC_MBAR_MODULES,
    HPC_CONTEXT_GAIN,
    HPC_CONTEXT_SCALE_SQUARED,
    HPC_PHASE_PROJECTION_WIDTHS,
    HPC_PROJECTION_STRENGTH,
    HPC_PROJECTION_STRENGTH_MODULES,
    HPC_RATE_BASELINE,
    HPC_RATE_INHIBITION_PER_NEURON,
    HPC_RATE_INHIBITION_REF,
    HPC_RECURRENT_STRENGTHS,
    HPC_TAU,
    HPC_TAU_ADAPTATION,
    HPC_ADAPTATION_STRENGTH,
    MEC_ANGLES,
    MEC_DIRECTION_GAIN,
    MEC_DIRECTION_SHIFT,
    MEC_LINEAR_SPEED_MAX,
    MEC_LINEAR_SPEED_MIN,
    MEC_MBAR,
    MEC_SPACING_MAX,
    MEC_SPACING_RATIO,
    NUM_MEC_MODULES,
    THETA_CYCLE_STEPS,
    hpc_grid_sizes,
    hpc_widths,
    hpc_inhibitions,
    hpc_projection_widths,
)
from neural_navigation.place_cann import (
    AnalyticalGaussianPhaseProjection,
    MultiPlaceHPC,
    NonPeriodicPlaceCANN,
)

__all__ = ["ThetaSweepMultiModuleNet"]

def _hpc_independent_coefficients(main_strengths, auxiliary_total):
    """Absolute main strengths and a separately specified auxiliary total."""
    main = np.asarray(main_strengths, dtype=float)
    if (main.ndim != 1 or main.size < 2 or not np.all(np.isfinite(main))
            or np.any(main <= 0) or not np.isfinite(auxiliary_total)
            or auxiliary_total < 0):
        raise ValueError("Require positive main strengths and a finite nonnegative auxiliary total")
    weights = np.full((main.size, main.size), float(auxiliary_total)/(main.size-1))
    np.fill_diagonal(weights, main)
    return weights

_PHASE_LATTICE_SHIFTS = np.asarray(
    [(i, j) for i in (-1.0, 0.0, 1.0) for j in (-1.0, 0.0, 1.0)],
    dtype=np.float32,
) * (2.0 * np.pi)

def _nearest_world_phase_offset(phase_delta, phase_proj_inv):
    """Choose the nearest world-space branch of an oblique phase lattice."""
    wrapped = phase_delta - 2.0 * bm.pi * bm.round(
        phase_delta / (2.0 * bm.pi)
    )
    candidates = wrapped[None, :] + _PHASE_LATTICE_SHIFTS
    world_offsets = bm.matmul(candidates, bm.transpose(phase_proj_inv))
    nearest = bm.argmin(bm.sum(bm.square(world_offsets), axis=1))
    return world_offsets[nearest], candidates[nearest]

def _build_hdc_shift_fourier_bank(
    hdc_angles,
    proj_k1,
    proj_k2,
    phase_shift,
    num_y,
    num_x,
):
    """Precompute exact toroidal translations for every HDC preference.

    Entry j shifts the current bump by a fixed intrinsic phase-plane length
    (radians). Unit projection axes retain each module's orientation, but
    their 2*pi/spacing scale is removed. World displacements therefore grow
    with spacing; the connection never specifies a common world shift.
    """
    angles = np.asarray(hdc_angles, dtype=np.float64).reshape(-1)
    directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    if not np.isfinite(phase_shift) or phase_shift < 0:
        raise ValueError("phase_shift must be finite and non-negative")
    projection = np.stack([
        np.asarray(proj_k1, dtype=np.float64).reshape(2),
        np.asarray(proj_k2, dtype=np.float64).reshape(2),
    ])
    norms = np.linalg.norm(projection, axis=1)
    if not np.all(np.isfinite(projection)) or np.any(norms <= 0):
        raise ValueError("phase projection axes must be finite and nonzero")
    unit_axes = projection / norms[:, None]
    delta_phase = float(phase_shift) * directions @ unit_axes.T
    delta_x, delta_y = delta_phase[:, 0], delta_phase[:, 1]
    kx = np.fft.fftfreq(int(num_x), d=1.0 / float(num_x))
    ky = np.fft.fftfreq(int(num_y), d=1.0 / float(num_y))
    phase = -1j * (
        delta_y[:, None, None] * ky[None, :, None]
        + delta_x[:, None, None] * kx[None, None, :]
    )
    return np.exp(phase).astype(np.complex64)

def _hdc_weighted_shift_current_bump(
    current_rate,
    hdc_rate,
    shift_fourier_bank,
    num_y,
    num_x,
):
    """Compute sum_j h_j T_j r_MEC using an exact circular FFT shift."""
    field = bm.asarray(current_rate, dtype=bm.float32).reshape((int(num_y), int(num_x)))
    hdc = bm.maximum(bm.asarray(hdc_rate, dtype=bm.float32).reshape(-1), 0.0)
    weighted_shift = bm.einsum(
        "h,hyx->yx", hdc, bm.asarray(shift_fourier_bank, dtype=bm.complex64),
    )
    shifted = bm.real(
        bm.fft.ifft2(bm.fft.fft2(field) * weighted_shift)
    )

    return bm.maximum(shifted.reshape(-1), 0.0)

def _theta_anchor_gain(cos_phase, theta_strength):
    """Return the pure, speed-independent theta anchor gate.

    ``G(phi, theta) = 1 + theta * (cos(phi) - 1) / 2``.

    For ``theta`` in ``[0, 1]`` the gate ranges from ``1 - theta`` to
    ``1``.
    """
    drive = 0.5 * float(theta_strength) * (
        bm.asarray(cos_phase, dtype=bm.float32) - 1.0
    )
    return 1.0 + drive, drive

def _hdc_anchor_gain(cos_phase, theta_strength):
    """HDC uses exactly the same pure theta gate as every MEC module."""
    return _theta_anchor_gain(
        cos_phase=cos_phase,
        theta_strength=theta_strength,
    )

class ThetaSweepMultiModuleNet(bp.DynamicalSystemNS):
    """One HDC and place CANN per MEC module."""

    def __init__(
        self,
        cfg=None,
        env_type="normal",
        env_num=1,
        theta_cycle_steps=THETA_CYCLE_STEPS,
        theta_strength_hd=0.0,
        theta_strength_gc=0.0,
        theta_phase_offset_gc=0.0,
        enable_sensory_decoder=True,
    ):
        super().__init__()

        self.cfg = cfg if cfg is not None else DefaultConfig()
        self.env_type = env_type
        self.env_num = env_num

        self.num_module = int(getattr(
            self.cfg, "num_module", NUM_MEC_MODULES,
        ))
        explicit_spacings = getattr(self.cfg, "mec_spacings", None)
        self.explicit_geometry = explicit_spacings is not None
        if not self.explicit_geometry and self.num_module != NUM_MEC_MODULES:
            raise ValueError(f"production theta-sweep requires {NUM_MEC_MODULES} MEC modules")
        spacing_max = float(getattr(
            self.cfg, "mec_spacing_max", MEC_SPACING_MAX,
        ))
        self.mec_spacing_max = spacing_max
        self.mec_spacing_ratio = float(getattr(
            self.cfg, "mec_spacing_ratio", MEC_SPACING_RATIO,
        ))
        if not self.explicit_geometry and not (
            np.isfinite(self.mec_spacing_max)
            and self.mec_spacing_max > 0.0
            and np.isfinite(self.mec_spacing_ratio)
            and np.isclose(
                self.mec_spacing_ratio, MEC_SPACING_RATIO,
                rtol=0.0, atol=1e-12,
            )
        ):
            raise ValueError(
                "MEC spacings require a positive base and adjacent ratio sqrt(e)"
            )
        spacing_min = (
            self.mec_spacing_max
            / self.mec_spacing_ratio ** (self.num_module - 1)
        )
        self.spacing_bank = (
            spacing_min * self.mec_spacing_ratio ** np.arange(self.num_module)
        ).astype(np.float32)
        self.angle_bank = np.asarray(MEC_ANGLES, dtype=np.float32)
        if self.explicit_geometry:
            spacings = np.asarray(explicit_spacings, dtype=float)
            angles = np.asarray(getattr(self.cfg, "mec_angles", ()), dtype=float)
            if (self.num_module < 2 or spacings.shape != (self.num_module,)
                    or not np.all(np.isfinite(spacings)) or np.any(spacings <= 0)
                    or np.any(np.diff(spacings) < 0)):
                raise ValueError("mec_spacings must give one positive nondecreasing spacing per module")
            if angles.shape != spacings.shape or not np.all(np.isfinite(angles)):
                raise ValueError("mec_angles must give one finite angle per explicit module")
            self.spacing_bank = spacings.astype(np.float32)
            self.angle_bank = angles.astype(np.float32)
            self.mec_spacing_max = float(spacings[-1])
            self.mec_spacing_ratio = None

        self.LVCs = ObservedLandmarkLVC(
            cfg=self.cfg,
            env_type=self.env_type,
            num_hd=getattr(self.cfg, "num_hd", 128),
        )
        self.LVC_model_list = bm.NodeList([self.LVCs])
        self.num_sen = self.LVCs.n_population * self.LVCs.N_dis * self.LVCs.N_theta
        self.num_lbc = self.LVCs.n_population * self.LVCs.N_lbc_theta

        self.MEC_model_list = bm.NodeList([])
        self.num_grid_per_module = None
        configured_mbar = getattr(self.cfg, "mec_mbar_modules", None)
        if configured_mbar is None:
            configured_mbar = MEC_MBAR
        self.mec_mbar_modules = np.asarray(
            configured_mbar, dtype=np.float64,
        ).reshape(-1)
        if self.mec_mbar_modules.size != self.num_module:
            raise ValueError(
                "mec_mbar_modules must contain exactly "
                f"{self.num_module} values"
            )
        if (
            not np.all(np.isfinite(self.mec_mbar_modules))
            or np.any(self.mec_mbar_modules < 0.0)
        ):
            raise ValueError("all MEC mbar values must be finite and non-negative")
        configured_anchors = getattr(self.cfg, "mec_anchor_amplitudes", None)
        if configured_anchors is None:
            configured_anchors = [self.cfg.A_grid] * self.num_module
        self.mec_anchor_amplitudes = np.asarray(configured_anchors, dtype=np.float64).reshape(-1)
        if self.mec_anchor_amplitudes.size != self.num_module:
            raise ValueError(f"mec_anchor_amplitudes must contain exactly {self.num_module} values")
        if not np.all(np.isfinite(self.mec_anchor_amplitudes)) or np.any(self.mec_anchor_amplitudes <= 0):
            raise ValueError("all MEC anchor amplitudes must be finite and positive")
        for spacing, angle, module_mbar, module_anchor in zip(
            self.spacing_bank, self.angle_bank, self.mec_mbar_modules, self.mec_anchor_amplitudes,
        ):
            mec_model = ThetaSweepPathIntegrator(
                cfg=self.cfg,
                spacing=float(spacing),
                angle=float(angle),
                env_type=self.env_type,
                is_HM_plastic=False,
            )

            mec_model.Grid.m = (
                float(module_mbar)
                * float(mec_model.Grid.tau)
                / float(mec_model.Grid.tau_v)
            )
            mec_model.Grid.A = float(module_anchor)
            self.MEC_model_list.append(mec_model)
            if self.num_grid_per_module is None:
                self.num_grid_per_module = int(mec_model.num_grid)
        self.total_grid = self.num_module * self.num_grid_per_module
        self.mec_i_dir_gain = float(getattr(
            self.cfg, "mec_i_dir_gain", MEC_DIRECTION_GAIN,
        ))
        self.mec_i_dir_shift = float(getattr(
            self.cfg, "mec_i_dir_shift", MEC_DIRECTION_SHIFT,
        ))
        if getattr(self.cfg, "mec_i_dir_shift_space", "intrinsic_phase_radians") != "intrinsic_phase_radians":
            raise ValueError("mec_i_dir_shift requires intrinsic_phase_radians, not world units")
        self.mec_linear_speed_min = float(getattr(
            self.cfg, "mec_linear_speed_min", MEC_LINEAR_SPEED_MIN,
        ))
        self.mec_linear_speed_max = float(getattr(
            self.cfg, "mec_linear_speed_max", MEC_LINEAR_SPEED_MAX,
        ))

        if not np.isfinite(self.mec_i_dir_gain) or self.mec_i_dir_gain < 0.0:
            raise ValueError("mec_i_dir_gain must be finite and non-negative")
        if not np.isfinite(self.mec_i_dir_shift) or self.mec_i_dir_shift < 0.0:
            raise ValueError("mec_i_dir_shift must be finite and non-negative")
        if not (
            np.isfinite(self.mec_linear_speed_min)
            and np.isfinite(self.mec_linear_speed_max)
            and 0.0 < self.mec_linear_speed_min < self.mec_linear_speed_max
        ):
            raise ValueError("MEC linear speeds must be finite, positive, and ordered")

        self.phase_proj_inv_list = []
        self.proj_k_bank = []
        for mec_model in self.MEC_model_list:
            p1 = bm.asarray(mec_model.Band_1.proj_k, dtype=bm.float32)
            p2 = bm.asarray(mec_model.Band_2.proj_k, dtype=bm.float32)
            self.proj_k_bank.append((p1, p2))

            projection = np.stack([np.asarray(p1), np.asarray(p2)])
            self.phase_proj_inv_list.append(
                bm.asarray(np.linalg.inv(projection), dtype=bm.float32)
            )

        self.hpc_world_widths = np.asarray(hpc_widths(), dtype=np.float64)
        self.hpc_grid_sizes = np.asarray(hpc_grid_sizes(), dtype=np.int32)
        if self.explicit_geometry:
            self.hpc_world_widths = np.asarray([
                float(m.Grid.a) * float(s) / (2*np.pi)
                for m, s in zip(self.MEC_model_list, self.spacing_bank)
            ])
            self.hpc_grid_sizes = np.full(self.num_module, int(getattr(self.cfg, "hpc_grid_size", 80)))
        if self.hpc_world_widths.size != self.num_module:
            raise ValueError("one HPC place sheet is required per MEC module")

        inhibitions = hpc_inhibitions()
        strengths = np.asarray(getattr(self.cfg, "hpc_recurrent_strength_modules", HPC_RECURRENT_STRENGTHS), dtype=float)
        if strengths.shape != (self.num_module,) or not np.all(np.isfinite(strengths)) or np.any(strengths < 0):
            raise ValueError("one finite nonnegative HPC recurrent strength is required per module")
        if self.explicit_geometry:
            k_sum = float(getattr(self.cfg, "hpc_rate_inhibition_per_neuron", HPC_RATE_INHIBITION_PER_NEURON))
            inhibitions = k_sum * (self.hpc_grid_sizes - 1) ** 2
        place_modules = []
        for i, (grid_size, width) in enumerate(zip(self.hpc_grid_sizes, self.hpc_world_widths)):
            inhibition = inhibitions[i]
            place_modules.append(NonPeriodicPlaceCANN(
                grid_size=int(grid_size),
                bump_width=float(width),
                tau=HPC_TAU,
                recurrent_strength=strengths[i],
                rate_baseline=HPC_RATE_BASELINE,
                inhibition=inhibition,
                tau_v=HPC_TAU_ADAPTATION,
                adaptation_strength=HPC_ADAPTATION_STRENGTH,
            ))
        self.HPC_model = MultiPlaceHPC(
            modules=place_modules,
            num_sen=self.num_sen * env_num,
            activity_prior=ACTIVITY_PRIOR,
            enable_decoder=enable_sensory_decoder,
        )
        self.HPC_model_list = self.HPC_model.module_list
        self.num_hpc = self.HPC_model.num
        self.hpc_context_gain = float(getattr(
            self.cfg, "hpc_context_gain", HPC_CONTEXT_GAIN,
        ))
        if not np.isfinite(self.hpc_context_gain) or self.hpc_context_gain < 0.0:
            raise ValueError("HPC absolute auxiliary strength must be finite and nonnegative")
        self.hpc_context_scale_squared = bool(getattr(
            self.cfg, "hpc_context_scale_squared", HPC_CONTEXT_SCALE_SQUARED,
        ))
        if self.hpc_context_scale_squared:
            raise ValueError("The linear HPC model requires hpc_context_scale_squared=False")

        self.hpc_context_exponents_override = None
        self.hpc_projection_strength = float(getattr(
            self.cfg, "hpc_projection_strength", HPC_PROJECTION_STRENGTH,
        ))
        self.hpc_projection_strength_modules = np.asarray(getattr(
            self.cfg, "hpc_projection_strength_modules", HPC_PROJECTION_STRENGTH_MODULES,
        ), dtype=float)
        if (self.hpc_projection_strength_modules.shape != (self.num_module,)
                or not np.all(np.isfinite(self.hpc_projection_strength_modules))
                or np.any(self.hpc_projection_strength_modules <= 0)):
            raise ValueError("one positive finite Jgp is required per receiving HPC module")
        phase_widths = np.tile(
            [float(mec.Grid.a) for mec in self.MEC_model_list], (self.num_module, 1),
        )
        configured_widths = getattr(self.cfg, "hpc_phase_projection_width_matrix", None)
        if configured_widths is not None and (
            np.shape(configured_widths) != phase_widths.shape
            or not np.allclose(configured_widths, phase_widths, rtol=1e-6, atol=1e-10)
        ):
            raise ValueError("Cross phase widths must equal the source MEC recurrent phase widths")

        projection_cache = {}
        self.mec_hpc_projection_bank = []
        for i, hpc_model in enumerate(self.HPC_model_list):
            row = []
            for j, mec_model in enumerate(self.MEC_model_list):
                key = (j, hpc_model.grid_size, float(phase_widths[i, j]))
                if key not in projection_cache:
                    projection_cache[key] = AnalyticalGaussianPhaseProjection(
                        mec_model, hpc_model.coordinates, phase_widths[i, j],
                        self.hpc_projection_strength,
                    )
                row.append(projection_cache[key])
            self.mec_hpc_projection_bank.append(row)

        self.I_mec = bm.Variable(bm.zeros(self.num_hpc, dtype=bm.float32))
        self.I_mec_modules = bm.Variable(bm.zeros((self.num_module, self.num_hpc), dtype=bm.float32))
        self.mec_module_output_norms = bm.Variable(bm.zeros(self.num_module, dtype=bm.float32))
        self.I_sen_back = bm.Variable(bm.zeros(self.num_sen * env_num, dtype=bm.float32))
        self.I_lvc = bm.Variable(bm.zeros(self.num_sen, dtype=bm.float32))
        self.I_lbc = bm.Variable(bm.zeros(self.num_lbc, dtype=bm.float32))
        self.I_sen = bm.Variable(bm.zeros(self.num_hpc, dtype=bm.float32))
        self.hd_theta = bm.Variable(bm.zeros(1, dtype=bm.float32))
        self.hd_theta_modules = bm.Variable(bm.zeros(self.num_module, dtype=bm.float32))
        self.hd_center_bear = bm.Variable(bm.zeros(1, dtype=bm.float32))

        self.decoded_loc_grid = bm.Variable(bm.zeros(2, dtype=bm.float32))
        self.decoded_loc = bm.Variable(bm.zeros(2, dtype=bm.float32))
        self.decoded_loc_hpc_modules = bm.Variable(
            bm.zeros((self.num_module, 2), dtype=bm.float32)
        )
        self.theta_input_center = bm.Variable(bm.zeros(2, dtype=bm.float32))
        self.grid_center_modules = bm.Variable(bm.zeros((self.num_module, 2), dtype=bm.float32))
        self.decoded_loc_grid_modules = bm.Variable(bm.zeros((self.num_module, 2), dtype=bm.float32))
        self.world_theta_sweep_direction = bm.Variable(bm.zeros(2, dtype=bm.float32))
        self.world_theta_sweep_direction_modules = bm.Variable(bm.zeros((self.num_module, 2), dtype=bm.float32))
        self.world_theta_sweep_offset = bm.Variable(bm.zeros(2, dtype=bm.float32))
        self.world_lvc_sweep_offset = bm.Variable(bm.zeros(2, dtype=bm.float32))

        self.theta_phase = bm.Variable(bm.zeros(1, dtype=bm.float32))
        self.theta_mod_hd = bm.Variable(bm.ones(1, dtype=bm.float32))
        self.theta_mod_gc = bm.Variable(bm.ones(1, dtype=bm.float32))
        self.theta_mod_gc_modules = bm.Variable(bm.ones(self.num_module, dtype=bm.float32))
        self.hdc_directional_gate = bm.Variable(bm.zeros(self.num_module, dtype=bm.float32))
        self.theta_step_count = bm.Variable(bm.zeros(1, dtype=bm.float32))

        self.theta_cycle_steps = int(theta_cycle_steps)
        self.theta_strength_hd = float(theta_strength_hd)
        self.theta_strength_gc = float(theta_strength_gc)
        self.theta_phase_offset_gc = float(theta_phase_offset_gc)
        for name, value in (
            ("theta_strength_hd", self.theta_strength_hd),
            ("theta_strength_gc", self.theta_strength_gc),
        ):
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{name} must satisfy 0 <= theta <= 1; received {value}"
                )
        self.hdc_mbar_modules = np.asarray(
            getattr(self.cfg, "hdc_mbar_modules", HDC_MBAR_MODULES), dtype=float,
        )
        if (self.hdc_mbar_modules.shape != (self.num_module,)
                or not np.all(np.isfinite(self.hdc_mbar_modules))
                or np.any(self.hdc_mbar_modules < 0)):
            raise ValueError(f"hdc_mbar_modules requires {self.num_module} finite nonnegative values")
        self.HDC_model_list = bm.NodeList([])
        for mbar in self.hdc_mbar_modules:
            hdc_cfg = copy.copy(self.cfg)
            hdc_cfg.mbar_hd = hdc_cfg.mbar_hd_sweep = hdc_cfg.mbar_hd_anchor = float(mbar)
            self.HDC_model_list.append(ThetaSweepHeadDirectionCell(
                num_LBC=self.num_lbc, env_num=env_num, cfg=hdc_cfg,
                theta_strength_hd=self.theta_strength_hd,
            ))
        self.mec_hdc_shift_fourier_banks = [
            bm.asarray(_build_hdc_shift_fourier_bank(
                hdc_angles=np.asarray(hdc.x),
                proj_k1=np.asarray(proj_pair[0]),
                proj_k2=np.asarray(proj_pair[1]),
                phase_shift=self.mec_i_dir_shift,
                num_y=mec_model.Grid.num_y,
                num_x=mec_model.Grid.num_x,
            ), dtype=bm.complex64)
            for hdc, mec_model, proj_pair in zip(
                self.HDC_model_list, self.MEC_model_list, self.proj_k_bank,
            )
        ]

        self.env = 0
        self.train = 0
        self.is_integrate = int(getattr(self.cfg, 'mec_anchor_mode', 'path_integration') == 'path_integration')
        self.is_view_limit = 0
        self.light = "on"
        self.ratio_x = 1.0
        self.ratio_y = 1.0
        self.noise_stre = 0.0
        self.dynamics_only = False

    @property
    def HDC_model(self):
        """Scalar interface for HDC1; HDC_model_list contains all modules."""
        return self.HDC_model_list[0]

    def hpc_input_exponents(self):
        raise ValueError("Use hpc_input_weights() for linear input coefficients")

    def hpc_input_weights(self):
        """Absolute source coefficients; Jgp scales the main source only."""
        if self.hpc_context_scale_squared or self.hpc_context_exponents_override is not None:
            raise ValueError("Product exponents/scale compensation cannot be used by the linear HPC model")
        return _hpc_independent_coefficients(self.hpc_projection_strength_modules, self.hpc_context_gain)

    def initialize_path(self, position):
        """Initialize band phases at a known position before the next action."""
        for mec_model in self.MEC_model_list:
            mec_model.initialize_anchor(bm.asarray(position, dtype=bm.float64))

    def reset_state(self):
        self.HPC_model.reset_state()
        for hdc in self.HDC_model_list:
            hdc.reset_state()
        for mec_model in self.MEC_model_list:
            mec_model.reset_state()
        self.LVCs.reset_lvc()

        self.I_mec.value = bm.zeros(self.num_hpc, dtype=bm.float32)
        self.I_mec_modules.value = bm.zeros((self.num_module, self.num_hpc), dtype=bm.float32)
        self.mec_module_output_norms.value = bm.zeros(self.num_module, dtype=bm.float32)
        self.I_sen_back.value = bm.zeros(self.num_sen * self.env_num, dtype=bm.float32)
        self.I_lvc.value = bm.zeros(self.num_sen, dtype=bm.float32)
        self.I_lbc.value = bm.zeros(self.num_lbc, dtype=bm.float32)
        self.I_sen.value = bm.zeros(self.num_hpc, dtype=bm.float32)
        self.hd_theta.value = bm.zeros(1, dtype=bm.float32)
        self.hd_theta_modules.value = bm.zeros(self.num_module, dtype=bm.float32)
        self.hd_center_bear.value = bm.zeros(1, dtype=bm.float32)

        self.decoded_loc_grid.value = bm.zeros(2, dtype=bm.float32)
        self.decoded_loc.value = bm.zeros(2, dtype=bm.float32)
        self.decoded_loc_hpc_modules.value = bm.zeros((self.num_module, 2), dtype=bm.float32)
        self.theta_input_center.value = bm.zeros(2, dtype=bm.float32)
        self.grid_center_modules.value = bm.zeros((self.num_module, 2), dtype=bm.float32)
        self.decoded_loc_grid_modules.value = bm.zeros((self.num_module, 2), dtype=bm.float32)
        self.world_theta_sweep_direction.value = bm.zeros(2, dtype=bm.float32)
        self.world_theta_sweep_direction_modules.value = bm.zeros((self.num_module, 2), dtype=bm.float32)
        self.world_theta_sweep_offset.value = bm.zeros(2, dtype=bm.float32)
        self.world_lvc_sweep_offset.value = bm.zeros(2, dtype=bm.float32)

        self.theta_phase.value = bm.zeros(1, dtype=bm.float32)
        self.theta_mod_hd.value = bm.ones(1, dtype=bm.float32)
        self.theta_mod_gc.value = bm.ones(1, dtype=bm.float32)
        self.theta_mod_gc_modules.value = bm.ones(self.num_module, dtype=bm.float32)
        self.hdc_directional_gate.value = bm.zeros(self.num_module, dtype=bm.float32)
        self.theta_step_count.value = bm.zeros(1, dtype=bm.float32)

    def decode_hpc_to_lvc_all(self):

        return self.HPC_model.read()

    def frozen_scaffold_arrays(self):
        """Fixed neural kernels and projections, shared maps only once."""
        arrays = [self.hpc_projection_strength_modules, self.hpc_input_weights()]
        seen = set()
        for row in self.mec_hpc_projection_bank:
            for projection in row:
                if id(projection) not in seen:
                    arrays.extend(projection.frozen_arrays())
                    seen.add(id(projection))
        for module in self.HPC_model_list:
            arrays.append(module.coordinates)
            arrays.append(module.recurrent_kernel)
        return arrays

    def _update_theta_modulation(self):
        phase_frac = bm.remainder(self.theta_step_count[0], self.theta_cycle_steps) / float(self.theta_cycle_steps)
        theta_phase = phase_frac * 2.0 * bm.pi - bm.pi
        theta_phase_gc = theta_phase + self.theta_phase_offset_gc
        cos_theta_hd = bm.cos(theta_phase)
        cos_theta_gc = bm.cos(theta_phase_gc)

        theta_mod_hd, _ = _hdc_anchor_gain(
            cos_phase=cos_theta_hd,
            theta_strength=self.theta_strength_hd,
        )
        theta_mod_gc_modules, _ = _theta_anchor_gain(
            cos_theta_gc,
            self.theta_strength_gc,
        )
        theta_mod_gc_modules = bm.ones(self.num_module, dtype=bm.float32) * theta_mod_gc_modules

        self.theta_phase.value = bm.array([theta_phase], dtype=bm.float32)
        self.theta_mod_hd.value = bm.array([theta_mod_hd], dtype=bm.float32)
        self.theta_mod_gc.value = bm.array([bm.mean(theta_mod_gc_modules)], dtype=bm.float32)
        self.theta_mod_gc_modules.value = theta_mod_gc_modules
        self.theta_step_count.value = self.theta_step_count + 1.0

    def _decode_loc_grid_from_true_loc(self, grid_center, loc_true, proj_k1, proj_k2, phase_proj_inv):
        true_phase = bm.array([
            bm.dot(proj_k1, loc_true),
            bm.dot(proj_k2, loc_true),
        ], dtype=bm.float32)
        phase_delta = grid_center - true_phase
        offset, phase_delta = _nearest_world_phase_offset(
            phase_delta, phase_proj_inv,
        )
        decoded_loc_grid = bm.asarray(loc_true, dtype=bm.float32) + offset
        decoded_loc_grid = bm.clip(decoded_loc_grid, -0.5, 1.5)
        return decoded_loc_grid, phase_delta

    def update(
        self,
        velocity,
        angular_velocity=None,
        loc=None,
        loc_land=None,
        head_direction=None,
        observed_lvc=None,
    ):
        if loc is None:
            raise ValueError("loc is required for ThetaSweepMultiModuleNet.update().")
        if angular_velocity is None:
            angular_velocity = 0.0

        speed = bm.linalg.norm(velocity)
        if head_direction is None:
            motion_heading = bm.arctan2(velocity[1], velocity[0])
            moving_target = self.HDC_model.circle_period(
                motion_heading + angular_velocity * bm.dt,
            )
            stationary_target = self.HDC_model.circle_period(
                self.HDC_model.previous_hd_input[0]
                + angular_velocity * bm.dt,
            )
            beta = bm.where(speed > 1e-8, moving_target, stationary_target)
        else:
            beta = self.HDC_model.circle_period(
                bm.asarray(head_direction, dtype=bm.float32).reshape(()),
            )

        self._update_theta_modulation()

        for hdc in self.HDC_model_list:
            hdc.generate_theta(HD=beta, theta_mod_hd=self.theta_mod_hd[0])
        self.hd_theta_modules.value = bm.stack([h.center.reshape(()) for h in self.HDC_model_list])

        self.hd_theta.value = self.HDC_model.center
        self.hd_center_bear.value = bm.zeros(1, dtype=bm.float32)

        directions = []
        for hdc in self.HDC_model_list:
            hdc_rate = bm.maximum(hdc.r, 0.0)
            direction = bm.array([bm.sum(hdc_rate * bm.cos(hdc.x)),
                                  bm.sum(hdc_rate * bm.sin(hdc.x))], dtype=bm.float32)
            directions.append(direction / (bm.sqrt(bm.sum(bm.square(direction))) + 1e-8))
        self.world_theta_sweep_direction_modules.value = bm.stack(directions)
        sweep_direction = directions[0]

        self.hdc_directional_gate.value = (
            bm.ones(self.num_module, dtype=bm.float32) * self.theta_strength_gc
        )
        self.world_theta_sweep_direction.value = sweep_direction
        self.world_theta_sweep_offset.value = bm.zeros(2, dtype=bm.float32)

        decoded_loc_modules = []
        theta_input_centers = []
        grid_centers = []
        for idx, (mec_model, phase_proj_inv, proj_pair) in enumerate(
            zip(self.MEC_model_list, self.phase_proj_inv_list, self.proj_k_bank)
        ):
            proj_k1, proj_k2 = proj_pair

            hdc_activity = self.HDC_model_list[idx].r
            directional_current_override = (
                float(self.mec_i_dir_gain)
                * self.theta_strength_gc
                * _hdc_weighted_shift_current_bump(
                    current_rate=mec_model.Grid.r,
                    hdc_rate=hdc_activity,
                    shift_fourier_bank=self.mec_hdc_shift_fourier_banks[idx],
                    num_y=mec_model.Grid.num_y,
                    num_x=mec_model.Grid.num_x,
                )
            )
            mec_model.generate_theta(
                velocity=velocity, loc=loc,
                theta_mod_gc=self.theta_mod_gc_modules[idx],
                directional_current=directional_current_override,
            )
            decoded_loc_grid, _ = self._decode_loc_grid_from_true_loc(
                grid_center=mec_model.Grid.center,
                loc_true=loc,
                proj_k1=proj_k1,
                proj_k2=proj_k2,
                phase_proj_inv=phase_proj_inv,
            )
            decoded_loc_modules.append(decoded_loc_grid)
            theta_input_centers.append(mec_model.theta_input_center)
            grid_centers.append(mec_model.Grid.center)

        decoded_loc_modules = bm.stack(decoded_loc_modules, axis=0)
        theta_input_centers = bm.stack(theta_input_centers, axis=0)
        grid_centers = bm.stack(grid_centers, axis=0)
        module_norms = bm.sqrt(
            bm.stack([
                bm.sum(bm.square(mec_model.Grid.r))
                for mec_model in self.MEC_model_list
            ]) + 1e-12
        )
        self.mec_module_output_norms.value = module_norms

        self.world_theta_sweep_offset.value = bm.mean(
            decoded_loc_modules - bm.asarray(loc, dtype=bm.float32)[None, :], axis=0,
        )

        if self.dynamics_only:
            self.decoded_loc_grid_modules.value = decoded_loc_modules
            self.grid_center_modules.value = grid_centers
            self.decoded_loc_grid.value = bm.mean(decoded_loc_modules, axis=0)
            self.decoded_loc.value = self.decoded_loc_grid
            self.theta_input_center.value = theta_input_centers[-1]
            return

        coefficients = self.hpc_input_weights()
        source_contributions = [[] for _ in range(self.num_module)]
        hpc_inputs = []
        projected_fields = {}
        for hpc_idx, projection_row in enumerate(self.mec_hpc_projection_bank):
            currents = []
            for mec_idx, projection in enumerate(projection_row):
                key = id(projection)
                if key not in projected_fields:
                    projected_fields[key] = projection.project(
                        self.MEC_model_list[mec_idx].Grid.r,
                    )
                current = float(coefficients[hpc_idx, mec_idx]) * projected_fields[key]
                currents.append(current)
                source_contributions[mec_idx].append(current)
            hpc_inputs.append(bm.sum(bm.stack(currents, axis=0), axis=0))

        self.I_mec_modules.value = bm.stack([
            bm.concatenate(source_contributions[mec_idx])
            for mec_idx in range(self.num_module)
        ], axis=0)
        self.I_mec.value = bm.concatenate(hpc_inputs)

        self.world_lvc_sweep_offset.value = bm.zeros(2, dtype=bm.float32)
        I_OVCs_all = self.LVCs.observe(loc, observed_lvc).reshape(-1)
        self.I_lvc.value = I_OVCs_all

        self.decoded_loc_grid_modules.value = decoded_loc_modules
        self.grid_center_modules.value = grid_centers

        self.decoded_loc_grid.value = bm.mean(decoded_loc_modules, axis=0)
        self.decoded_loc.value = self.decoded_loc_grid
        self.theta_input_center.value = theta_input_centers[-1]

        if self.env_num == 1:
            r_sen_full = I_OVCs_all
        else:
            zeros_sen = bm.zeros(self.num_sen, dtype=bm.float32)
            r_sen_full = bm.concatenate(
                [
                    bm.where(self.env == env_idx, I_OVCs_all, zeros_sen)
                    for env_idx in range(self.env_num)
                ]
            )

        self.HPC_model.update(
            module_inputs=hpc_inputs,
            target=r_sen_full,
            train=self.train,
            theta_phase=self.theta_phase[0] + self.theta_phase_offset_gc,
        )
        self.decoded_loc_hpc_modules.value = self.HPC_model.decoded_positions
        self.I_sen_back.value = self.decode_hpc_to_lvc_all()
