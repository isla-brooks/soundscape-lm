"""A single detected sound event with onset/offset in seconds."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Event:
    """A labelled time span ``[onset, offset)`` measured in seconds."""

    onset: float
    offset: float
    label: str

    def __post_init__(self) -> None:
        if self.onset < 0:
            raise ValueError("onset must be non-negative")
        if self.offset < self.onset:
            raise ValueError("offset must not precede onset")

    @property
    def duration(self) -> float:
        return self.offset - self.onset

    def overlaps(self, other: Event) -> bool:
        """Whether two events share any time, ignoring their labels."""
        return self.onset < other.offset and other.onset < self.offset

    def as_tuple(self) -> tuple[float, float, str]:
        return (self.onset, self.offset, self.label)


def sort_events(events: list[Event]) -> list[Event]:
    """Return events ordered by onset, then offset, then label."""
    return sorted(events, key=lambda e: (e.onset, e.offset, e.label))
