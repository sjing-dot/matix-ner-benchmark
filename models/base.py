from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class PreviousValue:
    value: Any
    source: str


@dataclass
class NERInput:
    message: str
    to_extract: list[str]
    input_types: dict[str, str]
    previously_extracted: dict[str, PreviousValue]


NEROutput = dict[str, str | list[str]]


class BaseNERModel(ABC):
    name: str

    @abstractmethod
    def predict(self, inputs: NERInput) -> NEROutput:
        """Extract only information explicitly stated in the current message.

        Use requested slot names as keys and raw text spans as values. Omit
        missing slots. Spans may overlap. Preserve message order in lists,
        which may contain one value or represent a scalar input type.

        Use previous values only as context. Do not return accumulated
        conversation state. Do not resolve or normalise extracted values.

        Return {} when no relevant information is found. Raise an exception
        if inference fails.
        """
