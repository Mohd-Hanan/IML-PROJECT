"""Portable JSON parameters and nearest-centroid customer assignment."""

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, FiniteFloat, model_validator


class ModelBundle(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    features: list[str]
    categories: dict[str, list[str]]
    scaler: Literal["standard", "robust"]
    center: list[FiniteFloat]
    scale: list[FiniteFloat]
    centroids: list[list[FiniteFloat]]
    personas: list[str]
    feature_ranges: dict[str, list[FiniteFloat]]

    @model_validator(mode="after")
    def consistent_dimensions(self):
        names = set(self.features)
        width = len(self.features)
        if width < 2 or len(names) != width or set(self.feature_ranges) != names:
            raise ValueError("Bundle features and ranges must match.")
        if not self.categories.keys() <= names or any(
            not 1 <= len(labels) <= 2 or len(labels) != len(set(labels))
            for labels in self.categories.values()
        ):
            raise ValueError("Invalid category lists.")
        if len(self.center) != width or len(self.scale) != width or min(self.scale) <= 0:
            raise ValueError("Each feature needs a center and a positive scale.")
        if len(self.centroids) < 2 or len(self.personas) != len(self.centroids):
            raise ValueError("Provide a persona for each of at least two centroids.")
        if any(len(row) != width for row in self.centroids):
            raise ValueError("Centroid dimensions must match the features.")
        if any(len(r) != 2 or r[0] > r[1] for r in self.feature_ranges.values()):
            raise ValueError("Each feature range needs an ordered minimum and maximum.")
        return self


def build_bundle(cleaned, categories, scaler, transform, model, personas) -> ModelBundle:
    center = transform.mean_ if scaler == "standard" else transform.center_
    return ModelBundle(features=list(cleaned.columns), categories=categories, scaler=scaler,
                       center=center.tolist(), scale=transform.scale_.tolist(),
                       centroids=model.cluster_centers_.tolist(), personas=personas,
                       feature_ranges={f: [float(cleaned[f].min()), float(cleaned[f].max())] for f in cleaned})


def apply_bundle(bundle: ModelBundle | dict, customer: dict) -> dict:
    """Return Euclidean distances in training coordinates and nearest-center separation."""
    if isinstance(bundle, dict):
        bundle = ModelBundle.model_validate(bundle)
    if set(customer) != set(bundle.features):
        raise ValueError("Customer must contain exactly these features: " + ", ".join(bundle.features))
    scaled, warnings = [], []
    for i, f in enumerate(bundle.features):
        value = customer[f]
        if f in bundle.categories:
            labels = bundle.categories[f]
            if not isinstance(value, str) or value.strip().casefold() not in labels:
                raise ValueError(f"Unknown category for {f}. Choose from " + ", ".join(labels))
            value = labels.index(value.strip().casefold())
        elif type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"Provide a finite number for {f}.")
        low, high = bundle.feature_ranges[f]
        margin = 0.10 * (high - low)
        if value < low - margin or value > high + margin:
            warnings.append(f"{f} is far outside its training range [{low:g}, {high:g}].")
        scaled.append((value - bundle.center[i]) / bundle.scale[i])
    distances = [math.dist(scaled, center) for center in bundle.centroids]
    if not all(map(math.isfinite, distances)):
        raise ValueError("Customer values exceed the supported numeric range.")
    nearest, second = sorted(range(len(distances)), key=distances.__getitem__)[:2]
    separation = 1 - distances[nearest] / distances[second] if distances[second] else 0.0
    return dict(cluster=nearest, persona=bundle.personas[nearest], distances=distances,
                separation=separation, warnings=warnings)
