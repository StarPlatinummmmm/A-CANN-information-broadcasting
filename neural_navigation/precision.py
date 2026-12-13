"""Float64 path integration with float32 neural and decoder computation."""
import brainpy.math as bm
import jax

def configure_precision():
    """Allow explicit float64 integration; retain single-precision defaults."""
    bm.disable_x64()
    jax.config.update('jax_enable_x64', True)
    jax.config.update('jax_default_matmul_precision', 'highest')
