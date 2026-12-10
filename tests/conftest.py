"""Perfiles de Hypothesis + arranque rapido. Todos los perfiles son deterministas (derandomize)
salvo 'explore', para que el mutation testing no dependa del azar."""
import os
import sys

# Arranque rapido: al importar langchain_core se arrastran 'transformers' y 'torch' (~13 s), que solo se
# usan para contar tokens y no intervienen en la logica del validador. Se bloquean durante las pruebas.
# Si tu langchain_core no tolera su ausencia, el bloqueo se deshace solo y todo sigue funcionando (mas lento).
# Para desactivarlo a mano:  FAST_IMPORTS=0 python -m pytest ...
if os.getenv("FAST_IMPORTS", "1") == "1" and "transformers" not in sys.modules:
    sys.modules["transformers"] = None          # None => "import transformers" lanza ImportError
    try:
        import langchain_core.prompts           # noqa: F401  (comprobacion: debe importar sin transformers)
        import langchain_core.output_parsers    # noqa: F401
    except Exception:
        sys.modules.pop("transformers", None)   # no lo tolera: se restaura el comportamiento normal

from hypothesis import HealthCheck, settings

_common = dict(deadline=None, database=None, suppress_health_check=[HealthCheck.too_slow])
settings.register_profile("det", max_examples=200, derandomize=True, **_common)       # uso normal
settings.register_profile("mutation", max_examples=80, derandomize=True, **_common)   # dentro de Cosmic Ray
settings.register_profile("explore", max_examples=1000, derandomize=False, **_common) # evidencia: muchos casos
settings.load_profile(os.getenv("HYPOTHESIS_PROFILE", "det"))
