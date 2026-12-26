"""Smooth paths for the phased state machines: corner rounding, arc-length sampling, speed profile. Needs only torch."""

from __future__ import annotations

import torch

PATH_SAMPLES = 128


def minimum_jerk(tau: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Position and speed (per unit of tau) of the minimum-jerk profile from 0 to 1."""
    tau = tau.clamp(0.0, 1.0)
    return tau**3 * (10.0 - 15.0 * tau + 6.0 * tau**2), 30.0 * tau**2 * (1.0 - tau) ** 2


def round_corners(points: torch.Tensor, radius: float) -> torch.Tensor:
    """Replace every corner of the polyline (K, 3) by a quadratic Bezier arc.

    The arc leaves the path at most ``radius`` before the corner and joins it at most ``radius`` after
    it (less on short segments), so it cuts the corner by at most ``radius / 2``. End points stay.
    """
    keep = [points[0]]
    for point in points[1:]:
        if torch.linalg.norm(point - keep[-1]) > 1e-6:
            keep.append(point)
    if len(keep) < 3 or radius <= 0.0:
        return torch.stack(keep)
    t = torch.linspace(0.0, 1.0, 9, device=points.device, dtype=points.dtype).unsqueeze(1)
    result = [keep[0].unsqueeze(0)]
    for before, corner, after in zip(keep, keep[1:], keep[2:]):
        a, b = before - corner, after - corner
        la, lb = torch.linalg.norm(a), torch.linalg.norm(b)
        r = min(radius, 0.45 * float(la), 0.45 * float(lb))
        start, end = corner + a / la * r, corner + b / lb * r
        result.append((1 - t) ** 2 * start + 2 * t * (1 - t) * corner + t**2 * end)
    result.append(keep[-1].unsqueeze(0))
    return torch.cat(result)


def resample(points: torch.Tensor, samples: int = PATH_SAMPLES) -> tuple[torch.Tensor, float]:
    """``samples`` points at equal arc length along the polyline (K, 3), and its length."""
    lengths = torch.linalg.norm(points[1:] - points[:-1], dim=1)
    total = float(lengths.sum())
    if total < 1e-6:
        return points[-1:].repeat(samples, 1), 0.0
    s = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)])
    q = torch.linspace(0.0, total, samples, device=points.device, dtype=points.dtype)
    k = torch.searchsorted(s, q, right=True).clamp(1, len(points) - 1)
    span = (s[k] - s[k - 1]).clamp_min(1e-9)
    w = ((q - s[k - 1]) / span).clamp(0.0, 1.0).unsqueeze(1)
    return points[k - 1] * (1 - w) + points[k] * w, total
