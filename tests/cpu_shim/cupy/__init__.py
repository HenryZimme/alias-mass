"""NumPy stand-in for CuPy, for running GPU code paths on CPU in the tests.

Put tests/cpu_shim on sys.path ahead of site-packages and the GPU code paths
run unchanged on NumPy. It checks logic and data flow, not device memory or
speed; those need a run on a GPU.
"""
import numpy as _np
from numpy import *  # noqa: F401,F403

asnumpy = _np.asarray
SHIM = True


class _Pool:
    def free_all_blocks(self):
        pass

    def used_bytes(self):
        return 0

    def total_bytes(self):
        return 0


_POOL = _Pool()


def get_default_memory_pool():
    return _POOL


def get_default_pinned_memory_pool():
    return _POOL


class _Runtime:
    @staticmethod
    def getDeviceProperties(_i):
        return {"name": b"cpu-shim", "totalGlobalMem": 8 << 30}


class _Device:
    def __init__(self, _i=0):
        self.mem_info = (8 << 30, 8 << 30)


class cuda:  # noqa: N801
    runtime = _Runtime
    Device = _Device


def __getattr__(name):
    return getattr(_np, name)


# CUDA C compiled for the CPU: the device qualifiers become plain C++, the rounding
# intrinsics plain operators (-ffp-contract=off keeps them unfused), and a generated
# launcher runs the kernel once per (block, thread) of the grid, in order.
_HOST_PRELUDE = r"""
#include <math.h>
#define __device__
#define __global__
#define __forceinline__ inline
#define __dadd_rn(a, b) ((a) + (b))
#define __dsub_rn(a, b) ((a) - (b))
#define __dmul_rn(a, b) ((a) * (b))
#define __ddiv_rn(a, b) ((a) / (b))
#define __ldg(p) (*(p))
struct float4 { float x, y, z, w; };
struct host_dim3 { unsigned x, y, z; };
static host_dim3 blockDim, blockIdx, threadIdx;
static inline int atomicAdd(int* p, int v) { int old = *p; *p += v; return old; }
"""
_HOST_LIBS = {}


class HostRawKernel:
    """cupy.RawKernel stand-in that compiles the CUDA source with g++ and runs it on the CPU.

    Not set as cupy.RawKernel by default, so the GPU code paths stay off unless a
    test or a self-test installs it (cupy.RawKernel = cupy.HostRawKernel)."""

    def __init__(self, code, name):
        import re
        m = re.search(r'extern "C" __global__ void ' + name + r'\((.*?)\)', code, re.S)
        if m is None:
            raise ValueError(f'kernel {name} not found in the source')
        self.code, self.name = code, name
        self.params = [p.strip().replace('*', ' ').split()[-1] for p in m.group(1).split(',')]

    def _lib(self):
        import ctypes, hashlib, os, subprocess, tempfile
        launch = (f'extern "C" void host_launch(unsigned gx, unsigned bx, '
                  f'{self._signature()}) {{\n    blockDim.x = bx;\n'
                  f'    for (unsigned b = 0; b < gx; ++b) for (unsigned t = 0; t < bx; ++t) {{\n'
                  f'        blockIdx.x = b; threadIdx.x = t; {self.name}({", ".join(self.params)});\n    }}\n}}\n')
        src = _HOST_PRELUDE + self.code + launch
        key = hashlib.md5(src.encode()).hexdigest()
        if key not in _HOST_LIBS:
            d  = tempfile.mkdtemp(prefix='host_kernel_')
            cc, so = os.path.join(d, 'k.cpp'), os.path.join(d, 'k.so')
            with open(cc, 'w') as f:
                f.write(src)
            subprocess.run(['g++', '-O2', '-ffp-contract=off', '-Wno-unknown-pragmas', '-shared', '-fPIC',
                            cc, '-o', so], check=True)
            _HOST_LIBS[key] = ctypes.CDLL(so)
        return _HOST_LIBS[key]

    def _signature(self):
        import re
        m = re.search(r'extern "C" __global__ void ' + self.name + r'\((.*?)\)', self.code, re.S)
        return ' '.join(m.group(1).split())

    def __call__(self, grid, block, args):
        import ctypes
        conv = {_np.dtype(_np.int64): ctypes.c_longlong, _np.dtype(_np.int32): ctypes.c_int,
                _np.dtype(_np.float64): ctypes.c_double, _np.dtype(_np.float32): ctypes.c_float}
        cargs = []
        for a in args:
            if isinstance(a, _np.ndarray):
                if not a.flags.c_contiguous:
                    raise ValueError('kernel arguments must be C-contiguous arrays')
                cargs.append(ctypes.c_void_p(a.ctypes.data))
            else:
                cargs.append(conv[_np.asarray(a).dtype](a))
        self._lib().host_launch(ctypes.c_uint(grid[0]), ctypes.c_uint(block[0]), *cargs)
