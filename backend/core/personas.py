"""Describe cluster centers relative to the population used to fit them."""

from collections import defaultdict

import numpy as np

from backend.core.schema import suggest_mapping


FRIENDLY = {("High", "High"): "Premium", ("High", "Low"): "Careful high earners",
                    ("Low", "High"): "Enthusiastic spenders", ("Low", "Low"): "Budget-conscious",
                    ("Average", "High"): "Active spenders", ("Average", "Low"): "Careful spenders"}


def describe_centers(features: list[str], raw: np.ndarray, z: np.ndarray,
                     categories: dict[str, list[str]], mapping: dict | None = None) -> list[tuple[str, str]]:
    """Return names and descriptions in center order, resolving ties by centroid values."""
    roles = suggest_mapping([f for f in features if f not in categories])
    if mapping:
        roles.update({role: f if f in features and f not in categories else None for role, f in mapping.items()})
    labels = {f: role for role, f in roles.items() if f is not None}
    groups = defaultdict(list)
    names, descriptions = [], []
    for i, center in enumerate(z):
        levels = {f: ("High" if v >= 0.35 else "Low" if v <= -0.35 else "Average")
                  for f, v in zip(features, center)}
        extremes = sorted(features, key=lambda f: (-abs(center[features.index(f)]), f))[:2]
        income, spending, age = (roles[r] for r in ("income", "spending", "age"))
        pair = (levels.get(income), levels.get(spending))
        name = FRIENDLY.get(pair)
        if age and levels.get(spending) == "High" and levels[age] == "Low":
            if center[features.index(age)] == z[:, features.index(age)].min():
                name = "Young trendsetters"
        if all(level == "Average" for level in levels.values()):
            name = "Mainstream"
        if name is None:
            parts = []
            for f in extremes:
                if f in categories:
                    code = min(len(categories[f]) - 1, int(raw[i, features.index(f)] >= 0.5))
                    parts.append(f"{f} predominantly {categories[f][code]}")
                else:
                    parts.append(f"{levels[f]} {labels.get(f, f)}")
            name = " · ".join(parts)
        groups[name].append(i)
        names.append(name)
        facts = []
        for f, value in zip(features, raw[i]):
            if f in categories:
                last = len(categories[f]) - 1
                fraction = value if last else 1
                facts.append(f"{fraction:.1%} {f}={categories[f][last]}")
            elif f == "Annual Income (k$)":
                facts.append(f"average annual income of ${value:.1f}k")
            elif f == "Spending Score (1-100)":
                facts.append(f"average spending score of {value:.1f}/100")
            else:
                facts.append(f"average {f} of {value:.1f}")
        description = ", ".join(facts)
        descriptions.append(description[:1].upper() + description[1:] + ".")
    for base, indices in groups.items():
        if len(indices) == 1:
            continue
        # Start with the feature that separates these centers most in standard deviations.
        order = sorted(range(len(features)), key=lambda j: (-np.ptp(z[indices, j]), features[j]))
        for precision in (3, 6, 17):
            suffixes = [""] * len(indices)
            for j in order:
                for n, i in enumerate(indices):
                    suffixes[n] += f" · {labels.get(features[j], features[j])} {raw[i, j]:.{precision}g}"
                if len(set(suffixes)) == len(indices):
                    break
            if len(set(suffixes)) == len(indices):
                break
        for i, suffix in zip(indices, suffixes):
            names[i] = base + suffix
    return list(zip(names, descriptions))
