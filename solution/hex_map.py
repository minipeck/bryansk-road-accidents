"""Агрегация ДТП в гексагоны со стороной 3 км для карты."""

import json

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Polygon


HEX_SIDE_METERS = 3000
HEX_BANDS = ["1", "2–4", "5–14", "15–49", "50–199", "200+"]
HEX_COLORS = [
    "#e8eff5", "#cbdce8", "#9ebfd2",
    "#6596b6", "#346a91", "#153d66",
]


def aggregate_hexagons(points: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Вернуть занятые ячейки и GeoJSON в WGS84; одна строка входа — одно ДТП."""
    converter = Transformer.from_crs(
        "EPSG:4326", "EPSG:32636", always_xy=True
    )
    east, north = converter.transform(
        points["longitude"].to_numpy(),
        points["latitude"].to_numpy(),
    )
    side = HEX_SIDE_METERS
    q_float = (np.sqrt(3) * east / 3 - north / 3) / side
    r_float = (2 * north / 3) / side
    s_float = -q_float - r_float

    q = np.rint(q_float).astype(int)
    r = np.rint(r_float).astype(int)
    s = np.rint(s_float).astype(int)
    q_diff = np.abs(q - q_float)
    r_diff = np.abs(r - r_float)
    s_diff = np.abs(s - s_float)
    fix_q = (q_diff > r_diff) & (q_diff > s_diff)
    fix_r = (~fix_q) & (r_diff > s_diff)
    q = np.where(fix_q, -r - s, q)
    r = np.where(fix_r, -q - s, r)

    counts = (
        pd.DataFrame({"q": q, "r": r})
        .value_counts()
        .rename("accidents")
        .reset_index()
    )
    counts["cell_id"] = (
        counts["q"].astype(str) + "_" + counts["r"].astype(str)
    )
    angles = np.deg2rad(np.arange(6) * 60 - 30)
    counts["geometry"] = [
        Polygon([
            (
                side * np.sqrt(3) * (row.q + row.r / 2) + side * np.cos(angle),
                side * 1.5 * row.r + side * np.sin(angle),
            )
            for angle in angles
        ])
        for row in counts.itertuples()
    ]
    geodata = gpd.GeoDataFrame(
        counts, geometry="geometry", crs="EPSG:32636"
    ).to_crs("EPSG:4326")
    assert int(geodata["accidents"].sum()) == len(points)

    geodata["band"] = pd.cut(
        geodata["accidents"],
        bins=[0, 1, 4, 14, 49, 199, np.inf],
        labels=HEX_BANDS,
    )
    geojson = json.loads(geodata[["cell_id", "geometry"]].to_json())
    return geodata.drop(columns="geometry"), geojson
