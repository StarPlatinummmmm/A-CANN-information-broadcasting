import numpy as np
import brainpy.math as bm

def map2pi(a):
    """Maps angles to [-pi, pi]."""
    b = bm.where(a > np.pi, a - 2 * np.pi, a)
    c = bm.where(b < -np.pi, b + 2 * np.pi, b)
    return c
