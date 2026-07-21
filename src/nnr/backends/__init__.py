"""∃R backends for the take-2 constraint systems (PLAN.md Phase 4).

``base`` defines the backend-neutral interface; ``z3_nlsat`` is the default
complete backend. Alternative adapters (Mathematica ``Reduce``, QEPCAD B,
Renegar) are Phase 6 stretch goals and would live alongside it here.
"""

from nnr.backends.base import (
    Backend,
    BackendUnknownError,
    ModelValue,
    PointGrid,
    Result,
    Verdict,
    Witness,
)
from nnr.backends.z3_nlsat import Z3NlsatBackend

__all__ = [
    "Backend",
    "BackendUnknownError",
    "ModelValue",
    "PointGrid",
    "Result",
    "Verdict",
    "Witness",
    "Z3NlsatBackend",
]
