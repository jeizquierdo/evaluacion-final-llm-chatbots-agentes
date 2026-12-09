"""Perfiles de Hypothesis. Todos son deterministas (derandomize) salvo 'explore',
para que el mutation testing no dependa del azar."""
import os
from hypothesis import HealthCheck, settings

_common = dict(deadline=None, database=None, suppress_health_check=[HealthCheck.too_slow])
settings.register_profile("det", max_examples=200, derandomize=True, **_common)       # uso normal
settings.register_profile("mutation", max_examples=80, derandomize=True, **_common)   # dentro de Cosmic Ray
settings.register_profile("explore", max_examples=1000, derandomize=False, **_common) # evidencia: muchos casos
settings.load_profile(os.getenv("HYPOTHESIS_PROFILE", "det"))
