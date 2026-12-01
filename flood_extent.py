"""Flood-extent mapping from SAR backscatter (e.g. Sentinel-1 VV, or ISRO EOS-04/RISAT products).

Open water is specular, so it appears very dark in SAR. We threshold backscatter (dB) with
Otsu's method, then compare a pre-event and a post-event image: *new* water = flood.
"""

from __future__ import annotations

import numpy as np


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Otsu's automatic threshold over all finite values of an array."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("No finite pixels to threshold.")
    histogram, edges = np.histogram(finite, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2.0
    weight_low = np.cumsum(histogram)
    weight_high = weight_low[-1] - weight_low
    cumulative_mean = np.cumsum(histogram * centres)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_low = cumulative_mean / weight_low
        mean_high = (cumulative_mean[-1] - cumulative_mean) / weight_high
        between_class_variance = weight_low * weight_high * (mean_low - mean_high) ** 2
    return float(centres[np.nanargmax(between_class_variance)])


def water_mask(backscatter_db: np.ndarray) -> np.ndarray:
    """Boolean mask of open water (dark pixels) in a backscatter image given in dB."""
    return backscatter_db < otsu_threshold(backscatter_db)


def flood_mask(pre_event_db: np.ndarray, post_event_db: np.ndarray) -> np.ndarray:
    """Pixels that are water after the event but were NOT permanent water before it."""
    if pre_event_db.shape != post_event_db.shape:
        raise ValueError("Pre- and post-event rasters must be co-registered (same shape).")
    return water_mask(post_event_db) & ~water_mask(pre_event_db)
