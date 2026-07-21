"""Shared pytest/hypothesis configuration."""

from hypothesis import settings

# Exact rational arithmetic makes per-example wall-clock time vary a lot
# (Fraction sizes grow with the drawn data); hypothesis's default 200ms
# deadline would be flaky in CI, and shrinking already bounds runaway cases.
settings.register_profile("nnr", deadline=None)
settings.load_profile("nnr")
