"""Double-precision band CANNs with fixed shifted recurrent connections.

Velocity controls branch amplitudes. Decoded phase is an output of the neural
field and is never accumulated or used to reconstruct that field during motion.
"""
import numpy as np
from .precision import configure_precision
import brainpy as bp
import brainpy.math as bm
import jax
import jax.numpy as jnp

def neural_band_step(u, rate, phase_velocity, kernel, positive, negative,
                     *, k, tau, gain, dt):
    """Euler step; leading dimensions may batch independent band populations."""
    recurrent = jnp.matmul(rate, kernel.T, precision=jax.lax.Precision.HIGHEST)
    spectrum = jnp.fft.fft(recurrent, axis=-1)
    shifted_positive = jnp.fft.ifft(spectrum * positive, axis=-1).real
    shifted_negative = jnp.fft.ifft(spectrum * negative, axis=-1).real
    velocity = jnp.asarray(phase_velocity, dtype=u.dtype)
    wp = tau * jnp.maximum(velocity, 0.) * gain
    wn = tau * jnp.maximum(-velocity, 0.) * gain
    current = ((1. - wp - wn)[..., None] * recurrent
               + wp[..., None] * shifted_positive
               + wn[..., None] * shifted_negative)
    updated = jnp.maximum(u + (dt / tau) * (-u + current), 0.)
    square = updated * updated
    rate = square / (1. + k * jnp.sum(square, axis=-1, keepdims=True))
    return updated, rate, current

class NeuralBandCells(bp.DynamicalSystem):
    """Autonomous periodic bump dynamics; position is used only to initialize."""

    def __init__(self, size, angle, spacing, *, shift=.05, tau=1., k=5e-4,
                 a=2*np.pi/9, recurrent_factor=1.1):
        super().__init__()
        if size < 8 or not 0. < shift < np.pi:
            raise ValueError('Band population size and fixed shift are invalid')
        if not all(np.isfinite(v) and v > 0 for v in (spacing, tau, k, a, recurrent_factor)):
            raise ValueError('Band parameters must be finite and positive')

        configure_precision()
        self.num = int(size)
        self.size = int(size)
        self.tau, self.k, self.a = float(tau), float(k), float(a)
        self.spacing, self.shift = float(spacing), float(shift)
        self.gain = self.shift / np.sin(self.shift)**2
        self.rho = self.num / (2*np.pi)
        self.J = recurrent_factor * np.sqrt(8*np.sqrt(2*np.pi)*self.k*self.a/self.rho)
        axis = np.linspace(-np.pi, np.pi, self.num, endpoint=False, dtype=np.float64)
        distance = (axis[:, None]-axis[None, :]+np.pi) % (2*np.pi)-np.pi
        kernel = self.J * np.exp(-.5*(distance/self.a)**2) / (np.sqrt(2*np.pi)*self.a)
        self.x = bm.asarray(axis, dtype=bm.float64)
        self.conn_mat = bm.asarray(kernel, dtype=bm.float64)
        self.proj_k = bm.asarray(2*np.pi/self.spacing * np.array([
            np.cos(float(angle)-np.pi/2), np.sin(float(angle)-np.pi/2)
        ]), dtype=bm.float64)
        frequencies = np.fft.fftfreq(self.num, d=1/self.num)
        self.positive = bm.asarray(np.exp(-1j*self.shift*frequencies), dtype=bm.complex128)
        self.negative = bm.asarray(np.exp(1j*self.shift*frequencies), dtype=bm.complex128)
        self.u = bm.Variable(bm.zeros(self.num, dtype=bm.float64))
        self.r = bm.Variable(bm.zeros(self.num, dtype=bm.float64))
        self.input = bm.Variable(bm.zeros(self.num, dtype=bm.float64))
        self.center = bm.Variable(bm.zeros(1, dtype=bm.float64))

    def get_input_by_phase(self, phase):
        distance = bm.remainder(self.x-phase+np.pi, 2*np.pi)-np.pi
        return 30.*bm.exp(-distance**2/(4*self.a**2))

    def initial_state(self, phase):
        u = self.get_input_by_phase(phase)
        square = u*u
        return u, square/(1.+self.k*bm.sum(square))

    def decode(self, rate):
        return bm.arctan2(bm.sum(rate*bm.sin(self.x)), bm.sum(rate*bm.cos(self.x)))

    def initialize(self, phase):
        self.u.value, self.r.value = self.initial_state(phase)
        self.input.value = self.u.value
        self.center.value = bm.reshape(self.decode(self.r), (1,))

    def step_state(self, velocity):
        return neural_band_step(
            self.u.value, self.r.value,
            bm.dot(bm.asarray(velocity, dtype=bm.float64), self.proj_k),
            bm.as_jax(self.conn_mat), bm.as_jax(self.positive), bm.as_jax(self.negative),
            k=self.k, tau=self.tau, gain=self.gain, dt=bm.dt)

    def reset_state(self):
        self.u.value = bm.zeros_like(self.u)
        self.r.value = bm.zeros_like(self.r)
        self.input.value = bm.zeros_like(self.input)
        self.center.value = bm.zeros_like(self.center)
