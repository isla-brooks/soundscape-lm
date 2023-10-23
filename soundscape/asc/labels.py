"""Standard acoustic-scene label sets."""

from __future__ import annotations

# The ten scenes used by the TAU Urban Acoustic Scenes datasets (DCASE Task 1).
TAU_SCENES: tuple[str, ...] = (
    "airport",
    "bus",
    "metro",
    "metro_station",
    "park",
    "public_square",
    "shopping_mall",
    "street_pedestrian",
    "street_traffic",
    "tram",
)


def index_of(scene: str) -> int:
    """Return the canonical index of a TAU scene label."""
    try:
        return TAU_SCENES.index(scene)
    except ValueError as exc:  # pragma: no cover - defensive
        raise KeyError(f"unknown scene label: {scene!r}") from exc
