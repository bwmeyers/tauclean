"""Cap on the number of worker processes used by experiments.

The experiments are CPU-bound and parallel over searches. At most
``MAX_CPUS`` (4) workers are ever used, whatever the machine has, so a long
run leaves the machine usable. Pass a smaller ``ncpus`` to use fewer.
"""

from __future__ import annotations

MAX_CPUS = 4


def pool_size(ncpus: int | None = None) -> int:
    """Number of pool workers to use: ``ncpus`` (default ``MAX_CPUS``), capped."""
    return max(1, min(ncpus or MAX_CPUS, MAX_CPUS))
