"""Alias kept for unpickling: bundles saved before the service was split into packages
store their class as `hungrezy_ml.service.bundle.ModelBundle`. New code imports from
`hungrezy_ml.service.model_registry.bundle`."""

from hungrezy_ml.service.model_registry.bundle import ModelBundle

__all__ = ["ModelBundle"]
