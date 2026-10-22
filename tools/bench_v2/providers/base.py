"""The common provider lifecycle ends with reports from collected result files."""

from abc import ABC, abstractmethod

from ..reports import generate_reports


class Provider(ABC):
    def run(self, prepared):
        try:
            return self.execute(prepared)
        finally:
            generate_reports(prepared.output)

    @abstractmethod
    def execute(self, prepared):
        """Run jobs, stop owned resources, and collect results before returning.

        On failure/cancellation, finish cleanup and collect partial files before
        raising. The common lifecycle then generates reports from available data.
        """
