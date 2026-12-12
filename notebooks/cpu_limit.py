"""CPU cap shared by the notebook helper modules.

Every ``multiprocessing.Pool`` in the notebook helpers is sized through
``pool_size`` so long simulation runs never use more than ``MAX_CPUS`` cores.
"""

MAX_CPUS = 4


def pool_size(ncpus=None) -> int:
    """Worker count: ``ncpus`` if given, otherwise ``MAX_CPUS``; never more
    than ``MAX_CPUS``."""
    return max(1, min(ncpus or MAX_CPUS, MAX_CPUS))
