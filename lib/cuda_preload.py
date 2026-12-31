"""Sets up the GPU libraries shared by CuPy and JAX: the pip-installed CUDA libraries and the JAX configuration.

load_jax sets float64 and full-precision matmuls, which change the alias-mass loss,
so stages.py fingerprints this module with every FALC (two-harmonic least-squares
period search, Harris et al. 1989) stage.
"""
import ctypes
import glob
import logging
import os
import re
import site
import warnings

_ORDER = ('cuda_runtime', 'nvjitlink', 'cublas', 'cusparse', 'cusolver', 'cufft', 'curand')
_done  = False


def preload():
    """load the pip-installed CUDA libraries RTLD_GLOBAL so CuPy finds them; no-op if absent.

    The jax-cuda12-plugin[with_cuda] install brings the libraries in _ORDER as nvidia-*-cu12
    wheels under site-packages/nvidia/. JAX loads them itself, but CuPy searches
    only the system library path, so a process that reaches cuBLAS before importing
    JAX fails with "libcublas.so.12: cannot open shared object file". Loading them
    RTLD_GLOBAL first lets CuPy's dlopen find them by soname. Runs once per process.
    """
    global _done
    if _done:
        return
    _done = True
    roots = list(site.getsitepackages()) + [site.getusersitepackages()]
    libs  = []
    for sub in _ORDER:
        for r in roots:
            found = sorted(glob.glob(os.path.join(r, 'nvidia', sub, 'lib', 'lib*.so*')))
            if found:
                libs += found
                break
    # two passes: a library whose dependency comes later in the list loads on the second
    for _ in range(2):
        for p in list(libs):
            try:
                ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
                libs.remove(p)
            except OSError:
                pass


# JAX setup

CUDA_MAJOR = '12'                   # the bootstrap installs jax-cuda12-plugin; CuPy uses its wheels
JAX_HELD   = []                     # plugin messages load_jax kept off the console, full text
JAX_ERROR  = None                   # why jax failed to import, or None

_PLUGIN_DIST = re.compile(r'^jax[-_]cuda(\d+)[-_](plugin|pjrt)$', re.I)
_PLUGIN_WARN = re.compile(r'jax_cuda\d+_plugin\b.*(not compatible|incompatible)', re.I | re.S)
_PLUGIN_LOG  = 'Jax plugin configuration error'
_jax         = None
_tried       = False


def cuda_plugins():
    """return {distribution: version} of the installed JAX CUDA plugins."""
    from importlib.metadata import distributions
    out = {}
    for d in distributions():
        name = (d.metadata['Name'] or '').lower().replace('_', '-')
        if _PLUGIN_DIST.match(name):
            out[name] = d.version
    return dict(sorted(out.items()))


def stale_cuda_plugins(major=CUDA_MAJOR):
    """list the installed JAX CUDA plugins of another CUDA major version.

    They register the same "cuda" platform as the plugin in use and break its
    start-up; the bootstrap removes them before JAX loads."""
    return [n for n in cuda_plugins() if _PLUGIN_DIST.match(n).group(1) != str(major)]


class _Hold(logging.Filter):
    def filter(self, rec):
        if rec.getMessage().startswith(_PLUGIN_LOG):
            JAX_HELD.append(logging.Formatter('%(levelname)s %(name)s: %(message)s').format(rec))
            return False
        return True


def load_jax():
    """return the configured jax module, or None if it does not import (JAX_ERROR says why).

    Enables float64 and full-precision matmuls and initialises the backend once.
    If plugins for another CUDA major version are installed, their start-up
    warnings and "Jax plugin configuration error" log records are kept in
    JAX_HELD instead of the console; jax_check prints them only if the backend
    is not the GPU."""
    global _jax, _tried, JAX_ERROR
    if _tried:
        return _jax
    _tried = True
    # CuPy and JAX share the card; JAX's default 75% reservation starves CuPy
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    lg, hold = logging.getLogger('jax._src.xla_bridge'), _Hold()
    lg.addFilter(hold)
    try:
        with warnings.catch_warnings(record=True) as caught:
            try:
                import jax
                jax.config.update('jax_enable_x64', True)
                # A100 runs float32 matmuls as TF32 by default; the posterior
                # exponentiates RSS/T with T = 2 NOISE_SIGMA^2 (mag^2), small enough
                # that this rounding moves the loss
                jax.config.update('jax_default_matmul_precision', 'highest')
                jax.default_backend()            # plugin discovery happens here, once
                _jax = jax
            except Exception as e:
                JAX_ERROR = f'{type(e).__name__}: {e}'
    finally:
        lg.removeFilter(hold)
    for w in caught:
        if issubclass(w.category, RuntimeWarning) and _PLUGIN_WARN.search(str(w.message)):
            JAX_HELD.append(f'{w.category.__name__}: {w.message}')
        else:
            warnings.showwarning(w.message, w.category, w.filename, w.lineno)
    return _jax


def jax_check(expect_gpu):
    """return a one-line JAX status after a small op on its default device.

    Raises when expect_gpu is set and JAX did not get the GPU backend, after
    printing the held plugin messages."""
    jax = load_jax()
    if jax is None:
        if expect_gpu:
            raise RuntimeError(f'jax does not import ({JAX_ERROR}); '
                               "rerun the notebook's setup cell, which installs it")
        return f'not available ({JAX_ERROR})'
    backend = jax.default_backend()
    if expect_gpu and backend != 'gpu':
        print('\n'.join(JAX_HELD) or 'no plugin messages were held')
        raise RuntimeError(f"jax backend is {backend!r} on a GPU runtime (plugins: {cuda_plugins() or 'none'}); "
                           "restart the session, then rerun the notebook's setup cell, which removes "
                           'JAX CUDA plugins of other major versions')
    x = float(jax.numpy.arange(8.0).sum().block_until_ready())
    if x != 28.0:
        raise RuntimeError(f'jax test op returned {x} instead of 28.0 on {backend}; restart the runtime')
    dev  = jax.devices()[0]
    plug = ', '.join(f'{n} {v}' for n, v in cuda_plugins().items()) or 'no CUDA plugin'
    n    = len(JAX_HELD)
    held = f'; {n} plugin message{"s" * (n != 1)} held (cuda_preload.JAX_HELD)' if n else ''
    return f'{jax.__version__} on {backend} ({getattr(dev, "device_kind", dev.platform)}), {plug}, test op ok{held}'
