"""Воспроизводимые PCA и два запуска t-SNE для одних и тех же ДТП."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


SEED = 42
SAMPLE_SIZE = 2000
PERPLEXITIES = (30, 50)
SEVERITY_ORDER = ["Легкий", "Тяжёлый", "С погибшими"]
LIGHT_GROUPS = {
    "Светлое время суток": "День",
    "Сумерки": "Сумерки",
    "В темное время суток, освещение включено": "Ночь: свет включён",
    "В темное время суток, освещение отсутствует": "Ночь: нет освещения",
    "В темное время суток, освещение не включено": "Ночь: нет освещения",
}


def _neighbor_summary(
    coordinates: np.ndarray, sample: pd.DataFrame, *, neighbors: int = 10,
) -> dict[str, float]:
    """Доли совпадений исходных категорий среди ближайших точек проекции."""
    nearest = NearestNeighbors(n_neighbors=neighbors)
    nearest.fit(coordinates)
    positions = nearest.kneighbors(return_distance=False)
    summary = {}
    for column in ("category_group", "light_group", "severity"):
        values = sample[column].to_numpy()
        summary[column] = float(np.mean(values[:, None] == values[positions]))
        counts = sample[column].value_counts().to_numpy()
        total = len(sample)
        summary[f"{column}_baseline"] = float(
            np.sum(counts * (counts - 1)) / (total * (total - 1))
        )
    return summary


def calculate_projections(frame: pd.DataFrame) -> dict:
    """Строка — ДТП; тяжесть используется для окраски, а не для подгонки."""
    complete = frame.loc[
        frame["year"].between(2015, 2025)
        & frame["severity"].isin(SEVERITY_ORDER)
    ].copy()
    feature_columns = [
        "category", "light", "hour", "participants_count"
    ]
    missing_counts = complete[feature_columns].isna().sum().to_dict()
    usable = complete.dropna(subset=feature_columns)
    if len(usable) < 100:
        return {
            "available": False,
            "known_severity_n": len(complete),
            "excluded_missing": len(complete) - len(usable),
            "missing_counts": missing_counts,
        }

    sample = usable.sample(
        n=min(SAMPLE_SIZE, len(usable)), random_state=SEED
    ).copy()
    main_types = usable["category"].value_counts().head(6).index
    sample["category_group"] = sample["category"].where(
        sample["category"].isin(main_types), "Прочие типы"
    )
    sample["light_group"] = sample["light"].map(LIGHT_GROUPS).fillna(
        "Прочие условия"
    )
    sample["hour_sin"] = np.sin(2 * np.pi * sample["hour"] / 24)
    sample["hour_cos"] = np.cos(2 * np.pi * sample["hour"] / 24)
    sample["log_participants"] = np.log1p(sample["participants_count"])
    encoded = pd.get_dummies(
        sample[[
            "hour_sin", "hour_cos", "log_participants",
            "category_group", "light_group",
        ]],
        columns=["category_group", "light_group"],
        dtype=float,
    )
    if encoded.isna().any().any():
        raise ValueError("После кодирования остались пропуски.")
    scaled = StandardScaler().fit_transform(encoded)

    pca = PCA(n_components=2, svd_solver="full")
    pca_coordinates = pca.fit_transform(scaled)
    sample["PC1"] = pca_coordinates[:, 0]
    sample["PC2"] = pca_coordinates[:, 1]
    loadings = pd.DataFrame(
        pca.components_.T, index=encoded.columns, columns=["PC1", "PC2"]
    )

    neighbor_summaries = {}
    for perplexity in PERPLEXITIES:
        if perplexity >= len(sample):
            raise ValueError("Perplexity должна быть меньше числа ДТП.")
        embedding = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
            max_iter=1000,
            random_state=SEED,
        ).fit_transform(scaled)
        sample[f"TSNE_{perplexity}_1"] = embedding[:, 0]
        sample[f"TSNE_{perplexity}_2"] = embedding[:, 1]
        neighbor_summaries[perplexity] = _neighbor_summary(
            embedding, sample
        )

    first = NearestNeighbors(n_neighbors=10).fit(
        sample[["TSNE_30_1", "TSNE_30_2"]]
    ).kneighbors(return_distance=False)
    second = NearestNeighbors(n_neighbors=10).fit(
        sample[["TSNE_50_1", "TSNE_50_2"]]
    ).kneighbors(return_distance=False)
    neighbor_overlap = float(np.mean([
        len(set(first[index]) & set(second[index])) / 10
        for index in range(len(sample))
    ]))

    return {
        "available": True,
        "sample": sample,
        "known_severity_n": len(complete),
        "excluded_missing": len(complete) - len(usable),
        "missing_counts": missing_counts,
        "feature_count": encoded.shape[1],
        "feature_names": list(encoded.columns),
        "scaled_means": scaled.mean(axis=0),
        "scaled_stds": scaled.std(axis=0),
        "variance": pca.explained_variance_ratio_,
        "loadings": loadings,
        "neighbors": neighbor_summaries,
        "neighbor_overlap": neighbor_overlap,
    }
