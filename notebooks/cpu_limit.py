"""Compatibility shim: the cap now lives in :mod:`experiments.cpu`."""

from experiments.cpu import MAX_CPUS, pool_size  # noqa: F401
