"""Component models for iterative profile subtraction."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np


@dataclass
class SubtractedComponent:
    """Record one component subtracted during a CLEAN iteration.

    :param iteration: 1-based iteration number.
    :param peak_index: bin index of the residual maximum that was cleaned.
    :param peak_value: residual value at ``peak_index`` before subtraction.
    :param component_amplitude: amplitude of the CLEAN component
        (``gain`` times ``peak_value``).
    :param alignment_offset: lag (bins) of the response peak after its zero
        lag, i.e. how far the component sits before ``peak_index``.
    :param clean_component: array with the single new CLEAN component.
    :param instrumental_response: instrumental response function used.
    :param kernel_response: propagation (PBF) kernel used.
    :param impulse_response: instrumental response convolved with the
        kernel, normalised to unit sum.
    :param raw_convolved_response: ``impulse_response`` placed at the
        component position, before amplitude scaling.
    :param subtracted_response: the scaled response actually subtracted from
        the residual.
    :param residual_max: maximum of the residual after subtraction.
    :param residual_off_rms: off-pulse rms of the residual after subtraction.
    """

    iteration: int
    peak_index: int
    peak_value: float
    component_amplitude: float
    alignment_offset: int
    clean_component: np.ndarray
    instrumental_response: np.ndarray
    kernel_response: np.ndarray
    impulse_response: np.ndarray
    raw_convolved_response: np.ndarray
    subtracted_response: np.ndarray
    residual_max: float
    residual_off_rms: float


@dataclass
class ComponentHistory:
    """Ordered collection of per-iteration components.

    :param components: the recorded components, in iteration order.
    """

    components: list[SubtractedComponent] = field(default_factory=list)

    def add(self, component: SubtractedComponent) -> None:
        """Append a component to the history.

        :param component: the component to record.
        """
        self.components.append(component)

    def __len__(self) -> int:
        """Return the number of recorded components.

        :return: the number of components.
        """
        return len(self.components)

    def __iter__(self) -> Iterator[SubtractedComponent]:
        """Iterate over the components in iteration order.

        :return: an iterator over the recorded components.
        """
        return iter(self.components)
