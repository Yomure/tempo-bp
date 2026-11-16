"""Research copy of TEMPO-BP with controller ablation switches and amplitude instrumentation.

Mode 0 is arithmetically identical to the production decoder (verified by verify_identity.py).
NOT for performance claims; diagnostics only.
"""
from .decoder import TempoBP, TempoParams
from .dem import DemMatrices, dem_to_matrices
from .ensemble import TempoEnsemble
from .profiles import load_ensemble, load_profile
