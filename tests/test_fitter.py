import jax.numpy as jnp

from saltjax import fitter


# tests for the func enable_x64
def test_enable_x64():
    with fitter.enable_x64(True):
        assert jnp.ones(2).dtype == jnp.float64
