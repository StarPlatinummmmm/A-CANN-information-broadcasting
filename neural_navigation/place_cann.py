import math
import numpy as np
import brainpy as bp
import brainpy.math as bm
import jax.numpy as jnp
from jax.scipy.signal import fftconvolve
from .theta_memory import ThetaPhaseErrorDecoder

def _wrap_phase(value):
    return (value + np.pi) % (2.0 * np.pi) - np.pi

class AnalyticalGaussianPhaseProjection:
    """Gaussian projection weights on the 2D phase torus.

    W(x, theta) = J_gp sqrt(det G)/(2*pi*sigma**2)
                  exp(-d_G(theta, psi(x))**2/(2*sigma**2)).
    The prefactor normalizes the *unbounded* Gaussian in phase-coordinate
    area, not the sampled row sum. Periodic distance uses the nearest oblique
    lattice image. Density times quadrature area converts W to discrete
    synaptic weights. Neither rate normalization nor interpolation is used.

    The production caller sets sigma to the source MEC's Grid.a. Its world
    equivalent is sigma*lambda_source/(2*pi), not a target HPC width.
    """

    convention = "analytic_gaussian_2d_phase_density_sum_v1"

    def __init__(self, mec_model, place_coordinates, phase_width, strength):
        self.phase_width = float(phase_width)
        self.strength = float(strength)
        if not np.isfinite(self.phase_width) or self.phase_width <= 0:
            raise ValueError("Cross-population phase width must be finite and positive")
        if not np.isfinite(self.strength) or self.strength < 0:
            raise ValueError("Cross-population strength must be finite and nonnegative")
        grid = mec_model.Grid
        self.num_x, self.num_y = int(grid.num_x), int(grid.num_y)
        self.phase_cell_area = float(grid.x_range * grid.y_range / grid.num)
        self.source_density = 1.0 / self.phase_cell_area
        self.source_measure = self.source_density * self.phase_cell_area
        coordinates = np.asarray(place_coordinates, dtype=np.float64)
        phase_cells = np.asarray(grid.value_grid, dtype=np.float64)
        projection = np.stack([
            np.asarray(mec_model.Band_1.proj_k, dtype=np.float64),
            np.asarray(mec_model.Band_2.proj_k, dtype=np.float64),
        ])
        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError("Place coordinates must have shape (N, 2)")
        if not np.isfinite(coordinates).all() or not np.isfinite(projection).all():
            raise ValueError("Projection geometry must be finite")
        wave_numbers = np.linalg.norm(projection, axis=1)
        if np.any(wave_numbers <= 0) or not np.isclose(wave_numbers[0], wave_numbers[1], rtol=1e-6):
            raise ValueError("MEC projection axes must have the same nonzero wave number")
        self.source_spacing = float(2*np.pi/wave_numbers[0])
        self.world_width = self.phase_width*self.source_spacing/(2*np.pi)
        if not np.allclose([grid.x_range, grid.y_range], 2*np.pi):
            raise ValueError("Analytic phase projection requires a 2*pi phase torus")

        self.metric_determinant = 4.0 / 3.0
        self.gaussian_prefactor = (
            self.strength * math.sqrt(self.metric_determinant)
            / (2.0 * np.pi * self.phase_width**2)
        )
        weights = np.empty((len(coordinates), len(phase_cells)), dtype=np.float32)
        for start in range(0, len(coordinates), 256):
            phase = _wrap_phase(coordinates[start:start+256] @ projection.T)
            delta = _wrap_phase(phase[:, None, :] - phase_cells[None, :, :])
            distance2 = np.full(delta.shape[:2], np.inf)
            for sx in (-1, 0, 1):
                for sy in (-1, 0, 1):
                    x = delta[..., 0] + sx * 2*np.pi
                    y = (delta[..., 1] + sy * 2*np.pi - 0.5*x) * (2/np.sqrt(3))
                    distance2 = np.minimum(distance2, x*x + y*y)
            weights[start:start+256] = (
                self.source_measure * self.gaussian_prefactor
                * np.exp(-distance2 / (2*self.phase_width**2))
            )
        self.weights = weights

    def project(self, mec_rate):
        return bm.matmul(bm.asarray(self.weights, dtype=bm.float32), bm.asarray(mec_rate, dtype=bm.float32).reshape(-1))

    def frozen_arrays(self):
        return (self.weights,)

class NonPeriodicPlaceCANN(bp.DynamicalSystemNS):
    """A two-dimensional place-cell CANN with zero, non-periodic boundaries."""

    def __init__(
        self,
        grid_size,
        bump_width,
        tau,
        recurrent_strength,
        rate_baseline,
        inhibition,
        *,
        tau_v=100.0,
        adaptation_strength=0.0,
    ):
        super().__init__()
        self.grid_size = int(grid_size)
        self.num = self.grid_size ** 2
        self.bump_width = float(bump_width)
        self.tau = float(tau)
        self.recurrent_strength = float(recurrent_strength)
        self.rate_baseline = float(rate_baseline)
        self.inhibition = float(inhibition)
        self.tau_v = float(tau_v)
        self.m = float(adaptation_strength)
        if self.grid_size < 4 or self.bump_width <= 0 or self.tau <= 0:
            raise ValueError("invalid place-CANN geometry or time constant")
        if not np.isfinite(self.tau_v) or self.tau_v <= 0 or not np.isfinite(self.m) or self.m < 0:
            raise ValueError("place-CANN adaptation requires finite tau_v>0 and m>=0")

        axis = np.linspace(0.0, 1.0, self.grid_size, dtype=np.float32)
        yy, xx = np.meshgrid(axis, axis, indexing="ij")
        self.coordinates = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=1)
        self.cell_area = float(1.0 / (self.grid_size - 1) ** 2)

        self.neuron_density = 1.0 / self.cell_area

        dx = 1.0 / (self.grid_size - 1)
        radius = max(1, int(math.ceil(4.0 * self.bump_width / dx)))
        offsets = np.arange(-radius, radius + 1, dtype=np.float64) * dx
        ky, kx = np.meshgrid(offsets, offsets, indexing="ij")
        kernel = np.exp(-0.5 * (kx * kx + ky * ky) / self.bump_width ** 2)

        kernel /= 2.0 * np.pi * self.bump_width ** 2
        self.recurrent_kernel = kernel.astype(np.float32)

        self.u = bm.Variable(bm.zeros(self.num, dtype=bm.float32))
        self.v = bm.Variable(bm.zeros(self.num, dtype=bm.float32))
        self.r = bm.Variable(bm.zeros(self.num, dtype=bm.float32))
        self.external_input = bm.Variable(bm.zeros(self.num, dtype=bm.float32))
        self.decoded_position = bm.Variable(bm.ones(2, dtype=bm.float32) * 0.5)
        self.rate_mass = bm.Variable(bm.zeros(1, dtype=bm.float32))

    def reset_state(self):
        self.u.value = bm.zeros(self.num, dtype=bm.float32)
        self.v.value = bm.zeros(self.num, dtype=bm.float32)
        self.r.value = bm.zeros(self.num, dtype=bm.float32)
        self.external_input.value = bm.zeros(self.num, dtype=bm.float32)
        self.decoded_position.value = bm.ones(2, dtype=bm.float32) * 0.5
        self.rate_mass.value = bm.zeros(1, dtype=bm.float32)

    @property
    def rate_inhibition_per_neuron(self):
        return self.inhibition / self.neuron_density

    def firing_rate(self, synaptic_input):
        square = bm.square(synaptic_input)
        denominator = self.rate_baseline + self.rate_inhibition_per_neuron * bm.sum(square)
        return square / denominator

    def update(self, external_input):

        external = bm.asarray(external_input, dtype=bm.float32).reshape(self.num)
        recurrent = fftconvolve(
            self.r.reshape((self.grid_size, self.grid_size)),
            bm.asarray(self.recurrent_kernel, dtype=bm.float32),
            mode="same",
        ).reshape(-1) * self.cell_area
        du = (
            -self.u
            + self.recurrent_strength * recurrent
            + external
            - self.v
        ) / self.tau

        dv = (-self.v + self.m * self.u) / self.tau_v
        self.u.value = bm.maximum(self.u + du * bm.dt, 0.0)
        self.v.value = self.v + dv * bm.dt
        self.r.value = self.firing_rate(self.u)
        mass = bm.sum(self.r) + 1e-8
        self.external_input.value = external
        self.rate_mass.value = bm.array([mass], dtype=bm.float32)
        self.decoded_position.value = bm.matmul(
            self.r, bm.asarray(self.coordinates, dtype=bm.float32),
        ) / mass

class MultiPlaceHPC(bp.DynamicalSystemNS):
    """MEC-dominant place CANNs with phase-modulated shared-error sensory learning."""

    def __init__(self, modules, num_sen, activity_prior, enable_decoder=True):
        super().__init__()
        self.module_list = bm.NodeList(list(modules))
        self.module_sizes = tuple(int(module.num) for module in self.module_list)
        self.num = int(sum(self.module_sizes))
        self.num_sen = int(num_sen)
        self.fixed_hash = False
        self.rec_plastic = False
        self.noise_stre = 0.0
        self.w_back_learning_rule = ThetaPhaseErrorDecoder.learning_rule
        self.r = bm.Variable(bm.zeros(self.num, dtype=bm.float32))
        self.u = bm.Variable(bm.zeros(self.num, dtype=bm.float32))
        self.v = bm.Variable(bm.zeros(self.num, dtype=bm.float32))
        self.decoded_positions = bm.Variable(bm.zeros((len(self.module_sizes), 2), dtype=bm.float32))
        self.decoder = ThetaPhaseErrorDecoder(
            num_features=self.num,
            num_sen=self.num_sen,
            prior_count=activity_prior,
            enabled=enable_decoder,
        )

    @property
    def W_sen_back(self):
        return self.decoder.W_sen_back

    @property
    def w_back_activity_mass(self):
        return self.decoder.w_back_activity_mass

    @property
    def w_back_feature_energy(self):
        return self.decoder.w_back_feature_energy

    @property
    def w_back_prior_count(self):
        return self.decoder.w_back_prior_count

    def reset_state(self):
        for module in self.module_list:
            module.reset_state()
        self.r.value = bm.zeros(self.num, dtype=bm.float32)
        self.u.value = bm.zeros(self.num, dtype=bm.float32)
        self.v.value = bm.zeros(self.num, dtype=bm.float32)
        self.decoded_positions.value = bm.zeros((len(self.module_sizes), 2), dtype=bm.float32)

    def update(self, module_inputs, target=None, train=False, theta_phase=0.0):
        for module, current in zip(self.module_list, module_inputs):
            module.update(current)
        self.r.value = bm.concatenate([module.r for module in self.module_list])
        self.u.value = bm.concatenate([module.u for module in self.module_list])
        self.v.value = bm.concatenate([module.v for module in self.module_list])
        self.decoded_positions.value = bm.stack(
            [module.decoded_position for module in self.module_list], axis=0,
        )
        if train:
            if target is None:
                raise ValueError("LVC target is required when updating W_sen_back")
            self.decoder.learn(self.r, target, theta_phase=theta_phase)

    def read(self, query=None):
        return self.decoder.read(self.r if query is None else query)
