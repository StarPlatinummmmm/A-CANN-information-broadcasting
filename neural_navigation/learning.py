"""Shared normalized delta rule, with an exact blocked evaluation of sequential updates."""
import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular

def joint_feature(raw, num_modules, grid_size, beta):
    single = jnp.asarray(raw, dtype=jnp.float32).ndim == 1
    h = jnp.maximum(raw, 0.).reshape((-1, num_modules, grid_size * grid_size))
    peak = h.max(-1, keepdims=True)
    mass = h.sum(-1, keepdims=True)
    soft = jax.nn.softmax(beta * (h / jnp.maximum(peak, 1e-30) - 1.), axis=-1)
    result = (soft * mass / jnp.maximum(mass.sum(1, keepdims=True), 1e-30)).reshape(len(h), -1)
    return result[0] if single else result

def delta_step(weight, feature, target, coefficient, energy, epsilon):
    eta = coefficient * energy / (epsilon + jnp.dot(feature, feature))
    return weight + (eta * (target - weight @ feature))[:, None] * feature[None, :]

def delta_block_with_error(weight, features, targets, coefficient, energy, epsilon):
    """Every observation contributes in order; no subsampling or batch-gradient approximation."""
    eta = coefficient * energy / (epsilon + jnp.sum(features * features, axis=1))
    residual = targets - features @ weight.T
    triangular = jnp.eye(len(features), dtype=features.dtype) + jnp.tril(
        (features @ features.T) * eta[None, :], -1)
    error = solve_triangular(triangular, residual, lower=True, unit_diagonal=True)
    return weight + (error * eta[:, None]).T @ features, error

def delta_block(weight, features, targets, coefficient, energy, epsilon):
    return delta_block_with_error(weight, features, targets, coefficient, energy, epsilon)[0]
