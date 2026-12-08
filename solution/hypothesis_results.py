"""Три проверки гипотез на уровне отдельных ДТП."""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind


def _bootstrap_difference(
    group_a: np.ndarray, group_b: np.ndarray,
    *, repeats: int = 10_000, seed: int = 42,
) -> tuple[float, float]:
    """Percentile-интервал разности долей при раздельной пересэмплировке ДТП."""
    rng = np.random.default_rng(seed)
    differences = np.empty(repeats)
    for index in range(repeats):
        differences[index] = 100 * (
            rng.choice(group_a, size=len(group_a), replace=True).mean()
            - rng.choice(group_b, size=len(group_b), replace=True).mean()
        )
    return tuple(np.percentile(differences, [2.5, 97.5]))


def _binary_comparison(group_a: np.ndarray, group_b: np.ndarray) -> dict:
    if not len(group_a) or not len(group_b):
        return {"available": False}
    observed = np.array([
        [int(group_a.sum()), int(len(group_a) - group_a.sum())],
        [int(group_b.sum()), int(len(group_b) - group_b.sum())],
    ])
    if observed.sum(axis=0).min() == 0:
        return {"available": False}
    chi2, p_value, dof, expected = chi2_contingency(
        observed, correction=False
    )
    ci_low, ci_high = _bootstrap_difference(group_a, group_b)
    return {
        "available": True,
        "n_a": len(group_a), "n_b": len(group_b),
        "positive_a": int(group_a.sum()),
        "positive_b": int(group_b.sum()),
        "rate_a": 100 * group_a.mean(),
        "rate_b": 100 * group_b.mean(),
        "effect": 100 * (group_a.mean() - group_b.mean()),
        "ci_low": ci_low, "ci_high": ci_high,
        "chi2": float(chi2), "dof": int(dof),
        "p_value": float(p_value),
        "min_expected": float(expected.min()),
        "observed": observed,
    }


def calculate_hypotheses(frame: pd.DataFrame) -> dict:
    """Использовать фиксированные периоды, независимо от фильтров дашборда."""
    full = frame.loc[frame["year"].between(2015, 2025)]
    light_a = full.loc[
        full["light"].eq("В темное время суток, освещение отсутствует"),
        "dead_count",
    ].gt(0).to_numpy(dtype=int)
    light_b = full.loc[
        full["light"].eq("В темное время суток, освещение включено"),
        "dead_count",
    ].gt(0).to_numpy(dtype=int)
    lighting = _binary_comparison(light_a, light_b)

    children = full.loc[full["year"].between(2020, 2024)]
    children_a = children.loc[
        children["has_children_tag"], "severity"
    ].eq("Тяжёлый").to_numpy(dtype=int)
    children_b = children.loc[
        ~children["has_children_tag"], "severity"
    ].eq("Тяжёлый").to_numpy(dtype=int)
    children_result = _binary_comparison(children_a, children_b)

    road = pd.to_numeric(full.loc[
        full["category"].eq("Съезд с дороги"), "injured_count"
    ], errors="coerce").dropna().to_numpy(dtype=float)
    collision = pd.to_numeric(full.loc[
        full["category"].eq("Столкновение"), "injured_count"
    ], errors="coerce").dropna().to_numpy(dtype=float)
    if len(road) >= 2 and len(collision) >= 2:
        welch = ttest_ind(road, collision, equal_var=False)
        interval = welch.confidence_interval(confidence_level=0.95)
        injured = {
            "available": True,
            "n_a": len(road), "n_b": len(collision),
            "mean_a": float(road.mean()),
            "mean_b": float(collision.mean()),
            "effect": float(road.mean() - collision.mean()),
            "ci_low": float(interval.low),
            "ci_high": float(interval.high),
            "t": float(welch.statistic),
            "dof": float(welch.df),
            "p_value": float(welch.pvalue),
        }
    else:
        injured = {"available": False}
    return {
        "lighting": lighting,
        "children": children_result,
        "injured": injured,
        "full_n": len(full),
        "children_period_n": len(children),
    }
