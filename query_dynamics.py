"""Stationary MEC and HPC dynamics for batched query positions."""

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.signal import fftconvolve

DT = 1.0


class ThetaZeroDynamics:
    def __init__(self, model):
        self.model = model
        self.hd = model.HDC_model
        self.grids = [m.Grid for m in model.MEC_model_list]
        self.hpcs = list(model.HPC_model_list)
        self.neural_bands = (
            model.MEC_model_list[0].band_integration_backend == "neural_dynamics"
        )
        self.band = model.MEC_model_list[0].Band_1
        self.projections = [
            np.stack([np.asarray(m.Band_1.proj_k), np.asarray(m.Band_2.proj_k)])
            for m in model.MEC_model_list
        ]
        self.weights = [np.asarray(p.weights) for p in model.mec_hpc_projection_bank[0]]
        self.coefficients = model.hpc_input_weights()
        self.teacher = jax.jit(
            lambda locations: jnp.asarray(
                model.LVCs._allo_view_batch(locations)
            ).reshape((locations.shape[0], -1))
        )

    def anchors(self, position):
        phases = jnp.stack(
            [
                jnp.stack(
                    [position @ jnp.asarray(p[0]), position @ jnp.asarray(p[1])],
                    axis=-1,
                )
                for p in self.projections
            ],
            axis=1,
        )
        return self.anchors_from_phases(phases)

    def anchors_from_phases(self, phases):
        result = []
        for m, grid in enumerate(self.grids):
            phase = jnp.asarray(phases[:, m], dtype=jnp.float32)
            phase = (phase + jnp.pi) % (2 * jnp.pi) - jnp.pi
            delta = (
                phase[:, None, :] - jnp.asarray(grid.value_grid)[None] + jnp.pi
            ) % (2 * jnp.pi) - jnp.pi
            x = delta[..., 0]
            y = (
                (delta[..., 1] - 0.5 * x)
                * 2
                / jnp.sqrt(jnp.asarray(3.0, dtype=grid.u.dtype))
            )
            distance = jnp.sqrt(x * x + y * y)
            result.append(
                grid.A
                * jnp.exp(-grid.input_gaussian_factor * jnp.square(distance / grid.a))
            )
        return jnp.stack(result, axis=1)

    def initial_bands(self, position):
        """Match the first native update's known-position initialization."""
        phase = jnp.einsum("mji,bi->bmj", jnp.asarray(self.projections), position)
        x = jnp.asarray(self.band.x)
        d = (x - phase[..., None] + jnp.pi) % (2 * jnp.pi) - jnp.pi
        u = 30 * jnp.exp(-d * d / (4 * self.band.a**2))
        return u, u * u / (1 + self.band.k * jnp.sum(u * u, axis=-1, keepdims=True))

    def stationary_band_step(self, state):
        """Return this step's neural anchor and the next zero-velocity state."""
        from neural_navigation.band_dynamics import neural_band_step

        u, r = state
        x = jnp.asarray(self.band.x)
        phase = jnp.arctan2(jnp.sum(r * jnp.sin(x), -1), jnp.sum(r * jnp.cos(x), -1))
        un, rn, _ = neural_band_step(
            u,
            r,
            jnp.zeros(r.shape[:-1], dtype=r.dtype),
            jnp.asarray(self.band.conn_mat),
            jnp.asarray(self.band.positive),
            jnp.asarray(self.band.negative),
            k=self.band.k,
            tau=self.band.tau,
            gain=self.band.gain,
            dt=DT,
        )
        return self.anchors_from_phases(phase), (un, rn)

    def mec_step(self, state, anchor):
        u, v, r = state
        us, vs, rs = [], [], []
        for m, grid in enumerate(self.grids):
            recurrent = r[:, m] @ jnp.asarray(grid.conn_mat).T
            un = jnp.maximum(
                u[:, m]
                + (-u[:, m] + anchor[:, m] + recurrent - v[:, m]) / grid.tau * DT,
                0.0,
            )
            vn = v[:, m] + (-v[:, m] + grid.m * u[:, m]) / grid.tau_v * DT
            square = un * un
            rn = square / (1 + grid.k * jnp.sum(square, axis=-1, keepdims=True))
            us.append(un)
            vs.append(vn)
            rs.append(rn)
        return tuple(jnp.stack(x, axis=1) for x in (us, vs, rs))

    def project(self, r):

        for row in self.model.mec_hpc_projection_bank:
            for j, p in enumerate(row):
                np.testing.assert_array_equal(np.asarray(p.weights), self.weights[j])
        source = [r[:, m] @ jnp.asarray(w).T for m, w in enumerate(self.weights)]
        return jnp.stack(
            [
                sum(
                    float(self.coefficients[i, j]) * source[j]
                    for j in range(len(source))
                )
                for i in range(len(self.hpcs))
            ],
            axis=1,
        )

    def hpc_step(self, state, current):
        u, v, r = state
        us, vs, rs = [], [], []
        for m, h in enumerate(self.hpcs):
            kernel = jnp.asarray(h.recurrent_kernel)
            size = int(h.grid_size)
            recurrent = (
                fftconvolve(
                    r[:, m].reshape(-1, size, size),
                    jnp.broadcast_to(kernel, (r.shape[0], *kernel.shape)),
                    mode="same",
                    axes=(1, 2),
                ).reshape(-1, size * size)
                * h.cell_area
            )
            un = jnp.maximum(
                u[:, m]
                + (
                    -u[:, m]
                    + h.recurrent_strength * recurrent
                    + current[:, m]
                    - v[:, m]
                )
                / h.tau
                * DT,
                0.0,
            )
            vn = v[:, m] + (-v[:, m] + h.m * u[:, m]) / h.tau_v * DT
            square = un * un
            rn = square / (
                h.rate_baseline
                + h.rate_inhibition_per_neuron * jnp.sum(square, axis=-1, keepdims=True)
            )
            us.append(un)
            vs.append(vn)
            rs.append(rn)
        return tuple(jnp.stack(x, axis=1) for x in (us, vs, rs))
