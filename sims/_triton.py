"""Import opcional de Triton.

Con Triton instalado, `triton` y `tl` son los módulos reales: el código que corre en la GPU no cambia.
Sin Triton (por ejemplo, macOS sin GPU NVIDIA), los módulos de `sims/` se importan igual: `triton.jit` devuelve un
kernel que falla al lanzarse y los atributos de `tl` son marcadores. Así siguen disponibles los parámetros, las
configuraciones, la referencia PyTorch y el análisis en CPU.
"""
try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

    class _Unavailable:
        def __init__(self, name):
            self._name = name

        def __getattr__(self, attr):
            return _Unavailable(f"{self._name}.{attr}")

        def __getitem__(self, grid):
            return self

        def __call__(self, *args, **kwargs):
            raise RuntimeError(f"{self._name}: Triton no está instalado (hace falta una GPU NVIDIA con Linux)")

    class _TritonStub(_Unavailable):
        def jit(self, fn=None, **kwargs):
            if fn is None:
                return lambda f: _Unavailable(f.__name__)
            return _Unavailable(fn.__name__)

    triton = _TritonStub("triton")
    tl = _Unavailable("triton.language")

__all__ = ["triton", "tl", "HAS_TRITON"]
