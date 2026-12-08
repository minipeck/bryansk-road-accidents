from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from statsmodels.stats.proportion import proportion_confint


from data_loading import load_records, records_to_frame, properties
from data_preparation import prepare_accidents
from hex_map import HEX_BANDS, HEX_COLORS, aggregate_hexagons
from hypothesis_results import calculate_hypotheses
from projections import (
    PERPLEXITIES, SEED, calculate_projections,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
FILTER_PREFIX = "filter_"
LABELS = {"region": "Территория", "category": "Тип ДТП", "severity": "Последствия"}

st.set_page_config(page_title="Атлас аварийности", page_icon="🗺️", layout="wide")


@st.cache_data(show_spinner="Читаем выгрузку…")
def read_data(path: str, modified_ns: int, size: int):
    records = load_records(Path(path))
    frame = records_to_frame(records)

    if frame.empty:
        return records, frame

    for column in [
        "weather", "road_conditions", "nearby",
        "participant_categories", "tags", "address",
    ]:
        frame[column] = [
            properties(record).get(column)
            for record in records
        ]

    frame = prepare_accidents(frame)

    one_driver_experience = []
    for record in records:
        drivers = [
            participant
            for vehicle in (properties(record).get("vehicles") or [])
            for participant in (vehicle.get("participants") or [])
            if participant.get("role") == "Водитель"
        ]
        experience = (
            pd.to_numeric(
                drivers[0].get("years_of_driving_experience"),
                errors="coerce",
            )
            if len(drivers) == 1
            else float("nan")
        )
        if (
            pd.notna(experience)
            and experience >= 0
            and experience not in (95, 96, 99)
        ):
            one_driver_experience.append(float(experience))
        else:
            one_driver_experience.append(float("nan"))
    frame["one_driver_experience"] = one_driver_experience

    frame["has_children_tag"] = frame["participant_categories"].apply(
        lambda values: isinstance(values, list) and "Дети" in values
    )

    lat = frame["latitude"]
    lon = frame["longitude"]

    inside_box = lat.between(51.5, 54.5) & lon.between(31.0, 36.0)
    missing = lat.isna() | lon.isna() | (lat.eq(0) & lon.eq(0))
    possible_swap = (
        ~inside_box
        & lon.between(51.5, 54.5)
        & lat.between(31.0, 36.0)
    )

    frame["coord_status"] = "valid"
    frame.loc[~inside_box, "coord_status"] = "suspicious"
    frame.loc[possible_swap, "coord_status"] = "possible_swap"
    frame.loc[missing, "coord_status"] = "missing"
    frame["map_valid"] = frame["coord_status"].eq("valid")

    return records, frame


@st.cache_data(show_spinner="Рассчитываем проверки гипотез…")
def fixed_hypothesis_results(frame: pd.DataFrame) -> dict:
    return calculate_hypotheses(frame)


@st.cache_data(show_spinner="Строим PCA и два варианта t-SNE…")
def fixed_projection_results(frame: pd.DataFrame) -> dict:
    return calculate_projections(frame)


def hypothesis_decision(p_value: float) -> str:
    return (
        "При α=0,05 H₀ отвергается."
        if p_value < 0.05
        else "При α=0,05 оснований отвергнуть H₀ нет."
    )

def reset_filters() -> None:
    for key in list(st.session_state):
        if str(key).startswith(FILTER_PREFIX):
            del st.session_state[key]


def main() -> None:
    st.title("ДТП в Брянской области")
    st.caption("Исследование зарегистрированных происшествий · 2015–2025")

    st.markdown(
        "Как менялось количество ДТП, при каких обстоятельствах "
        "последствия были тяжелее и где сосредоточены происшествия. "
        "Выберите период, территорию и тип ДТП в боковой панели."
    )
    files = sorted(DATA_DIR.glob("*.geojson")) + sorted(DATA_DIR.glob("*.json"))
    files = [p for p in files if not p.name.endswith(".source.json")]
    if not files:
        st.warning("В data/raw пока нет выгрузки. Скачайте файл своего региона.")
        st.code(
            "python data/assign_region.py YOUR_GITHUB_USERNAME\n"
            "python data/import_data.py /path/to/region.geojson.zip",
            language="bash",
        )
        st.link_button("Открыть данные «Карты ДТП»", "https://dtp-stat.ru/opendata/")
        st.markdown("Инструкция находится в `data/README.md` репозитория.")
        return

    selected_path = st.sidebar.selectbox(
        "Выгрузка", files, format_func=lambda p: p.name,
        key="source_file", on_change=reset_filters,
    )
    try:
        stat = selected_path.stat()
        records, frame = read_data(str(selected_path), stat.st_mtime_ns, stat.st_size)
    except (ValueError, OSError, TypeError) as error:
        st.error(f"Не удалось прочитать выгрузку: {error}")
        return
    if frame.empty:
        st.warning("Файл содержит пустой список записей.")
        return

    invalid_dates = int(frame["datetime"].isna().sum())
    duplicate_ids = int(frame.loc[frame["id"].notna(), "id"].duplicated().sum())
    st.sidebar.caption(f"Исходных записей: {len(frame):,}")
    st.sidebar.caption(
        f"Без распознанной даты: {invalid_dates:,}. "
        f"Повторных непустых ID: {duplicate_ids:,}. Дубликаты не удалены."
    )
    dated = frame.loc[
        frame["year"].between(2015, 2025)
    ].copy()

    if dated.empty:
        st.warning("В выгрузке нет ДТП за 2015–2025 годы.")
        return

    first = pd.Timestamp("2015-01-01").date()
    last = pd.Timestamp("2025-12-31").date()
    st.sidebar.button("Сбросить фильтры", on_click=reset_filters)
    period = st.sidebar.date_input(
        "Период", value=(first, last), min_value=first, max_value=last,
            key="filter_period_2015_2025",
    )
    if len(period) != 2:
        st.info("Выберите начало и конец периода.")
        return
    start, end = period
    current = dated[
        (dated["datetime"] >= pd.Timestamp(start))
        & (dated["datetime"] < pd.Timestamp(end) + pd.Timedelta(days=1))
    ].copy()
    for column, title in list(LABELS.items())[:2]:
        include_all = st.sidebar.checkbox(
            "Все территории" if column == "region" else "Все типы ДТП",
            value=True, key=f"filter_all_{column}",
        )
        if include_all:
            continue
        values = frame[column]
        options = sorted(values.dropna().astype(str).unique().tolist())
        if values.isna().any():
            options.append(None)
        selected = st.sidebar.multiselect(
            title, options, default=[],
            format_func=lambda value: "〈значение отсутствует〉" if value is None else value,
            key=f"filter_{column}",
        )
        mask = current[column].astype("string").isin([v for v in selected if v is not None])
        if None in selected:
            mask |= current[column].isna()
        current = current[mask].copy()

    st.caption(
        f"Период: {start:%d.%m.%Y} - {end:%d.%m.%Y}. "
        "Ниже показаны данные с учётом фильтров. Исходные записи посчитаны "
        "без автоматической очистки."
    )
    if invalid_dates:
        st.warning(f"Из фильтра по времени исключено записей без даты: {invalid_dates:,}.")
    if current.empty:
        st.warning("В выбранном срезе нет записей. Измените или сбросьте фильтры.")
        return
    a, b, c = st.columns(3)
    a.metric("ДТП", f"{len(current):,}".replace(",", " "))
    b.metric(
        "Раненых",
        f"{int(current['injured_count'].sum()):,}".replace(",", " "),
    )
    c.metric(
        "Погибших",
        f"{int(current['dead_count'].sum()):,}".replace(",", " "),
    )
    if len(current) < 30:
        st.warning(
            "В выборке меньше 30 записей. Посмотрите, как отдельные ДТП влияют на результат. "
            "Число 30 здесь выбрано для напоминания, а не как критерий надёжности."
        )

    overview, types, conditions, geography, hypotheses, projections = st.tabs(
        [
            "Динамика",
            "Последствия",
            "Условия и участники",
            "География",
            "Гипотезы",
            "Проекции",
        ]
    )
    with overview:
        st.subheader("Как менялось количество ДТП")

        selected_years = list(range(start.year, end.year + 1))

        annual_counts = (
            current.groupby("year")
            .size()
            .reindex(selected_years, fill_value=0)
            .rename_axis("year")
            .reset_index(name="accidents")
        )

        fig_annual = px.line(
            annual_counts,
            x="year",
            y="accidents",
            markers=True,
            labels={
                "year": "Год",
                "accidents": "Количество ДТП",
            },
            template="plotly_white",
        )
        fig_annual.update_traces(
            line_color="#3579B8",
            line_width=3,
            marker_size=8,
            hovertemplate=(
                "Год: %{x}<br>ДТП: %{y}<extra></extra>"
            ),
        )
        fig_annual.update_xaxes(dtick=1)
        fig_annual.update_yaxes(rangemode="tozero")
        fig_annual.update_layout(height=400)

        st.plotly_chart(fig_annual, width="stretch")

        st.caption(
            "Количество ДТП в выбранном срезе. Если период начинается "
            "или заканчивается внутри года, крайние годы представлены "
            "частично. Ноль означает отсутствие записей в срезе."
        )

        st.divider()
        st.subheader("Повторяется ли сезонный профиль")

        st.markdown(
            "Для каждого месяца сравниваем число ДТП в день "
            "со среднесуточным количеством за тот же год. "
            "**1 — средний уровень года, 1,2 — на 20% выше, "
            "0,8 — на 20% ниже.**"
        )

        # Для сравнения сезонности берём только календарные годы,
        # полностью попавшие в выбранный пользователем период.
        full_years = [
            year for year in selected_years
            if (
                pd.Timestamp(start) <= pd.Timestamp(year, 1, 1)
                and pd.Timestamp(end) >= pd.Timestamp(year, 12, 31)
            )
        ]

        if not full_years:
            st.info(
                "Для сезонной карты выберите период, включающий "
                "хотя бы один полный календарный год."
            )
        else:
            season_data = current.loc[
                current["year"].isin(full_years)
            ]

            month_counts = (
                season_data.groupby(["year", "month"])
                .size()
                .unstack(fill_value=0)
                .reindex(
                    index=full_years,
                    columns=range(1, 13),
                    fill_value=0,
                )
            )

            month_days = pd.DataFrame(
                [
                    [
                        pd.Timestamp(year, month, 1).days_in_month
                        for month in range(1, 13)
                    ]
                    for year in full_years
                ],
                index=full_years,
                columns=range(1, 13),
            )

            daily_rate = month_counts / month_days
            annual_daily_rate = (
                month_counts.sum(axis=1)
                / month_days.sum(axis=1)
            )

            # Для года без ДТП отношение к годовому среднему
            # не определено: такой год не окрашиваем.
            nonzero_years = annual_daily_rate.gt(0)

            season_index = daily_rate.loc[nonzero_years].div(
                annual_daily_rate.loc[nonzero_years],
                axis=0,
            )

            if season_index.empty:
                st.info(
                    "В полных календарных годах выбранного среза "
                    "нет ДТП для расчёта сезонного профиля."
                )
            else:
                month_labels = [
                    "Янв", "Фев", "Мар", "Апр", "Май", "Июн",
                    "Июл", "Авг", "Сен", "Окт", "Ноя", "Дек",
                ]

                fig_season = px.imshow(
                    season_index.to_numpy(),
                    x=month_labels,
                    y=season_index.index.astype(str),
                    text_auto=".2f",
                    aspect="auto",
                    color_continuous_scale=[
                        [0, "#c7dff0"],
                        [0.5, "#f7f7f5"],
                        [1, "#e6ae73"],
                    ],
                    color_continuous_midpoint=1,
                    labels={
                        "x": "Месяц",
                        "y": "Год",
                        "color": "К среднему за год",
                    },
                    title="Число ДТП в день относительно среднего за свой год",
                )

                fig_season.update_layout(
                    template="plotly_white",
                    height=max(350, 38 * len(season_index) + 160),
                )

                st.plotly_chart(fig_season, width="stretch")

                st.caption(
                    "Учтено число календарных дней, включая високосные "
                    "годы. Карта описывает количество зарегистрированных "
                    "ДТП, а не риск поездки или тяжесть последствий. "
                    "Цветовая шкала пересчитывается для выбранного среза."
                )

                excluded_empty = int((~nonzero_years).sum())
                if excluded_empty:
                    st.caption(
                        f"Не показано лет без ДТП в срезе: {excluded_empty}. "
                        "Их среднесуточное количество равно нулю."
                    )

            if len(full_years) < len(selected_years):
                st.caption(
                    "Годы, включённые в выбранный период частично, "
                    "не использованы в сезонной карте."
                )
    with types:
        st.subheader("Какие типы ДТП встречаются чаще")

        category_counts = (
            current["category"]
            .fillna("Тип не указан")
            .value_counts()
        )

        shown_counts = category_counts.head(8).copy()
        if len(category_counts) > 8:
            shown_counts.loc["Остальные типы"] = (
                category_counts.iloc[8:].sum()
            )

        category_plot = (
            shown_counts
            .rename_axis("category")
            .reset_index(name="accidents")
            .sort_values("accidents")
        )

        fig_categories = px.bar(
            category_plot,
            x="accidents",
            y="category",
            orientation="h",
            text="accidents",
            labels={
                "accidents": "Количество ДТП",
                "category": "",
            },
            template="plotly_white",
        )
        fig_categories.update_traces(
            marker_color="#3579B8",
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>ДТП: %{x}<extra></extra>",
        )
        fig_categories.update_xaxes(rangemode="tozero")
        fig_categories.update_layout(
            height=max(430, 48 * len(category_plot) + 100),
            margin=dict(l=20, r=60, t=30, b=40),
        )

        st.plotly_chart(fig_categories, width="stretch")

        leading_type = category_counts.index[0]
        leading_count = int(category_counts.iloc[0])
        st.caption(
            f"В выбранном срезе чаще всего встречается тип "
            f"«{leading_type}»: {leading_count} из {len(current)} ДТП "
            f"({leading_count / len(current):.1%}). "
            "Остальные редкие типы объединены только на графике."
        )
        st.divider()
        st.subheader("Сколько людей пострадало в одном ДТП")
        st.caption(
            "Пострадавшие = раненые + погибшие. "
            "Вертикальная ось логарифмическая: каждая следующая отметка "
            "означает увеличение числа ДТП в 10 раз."
        )

        casualties = (
            pd.to_numeric(current["injured_count"], errors="coerce")
            + pd.to_numeric(current["dead_count"], errors="coerce")
        ).dropna()

        if casualties.empty:
            st.info("В выбранном срезе нет данных о последствиях ДТП.")
        else:
            casualty_counts = (
                casualties.astype(int)
                .value_counts()
                .sort_index()
                .rename_axis("casualties")
                .reset_index(name="accidents")
            )

            maximum = int(casualty_counts["casualties"].max())

            fig_casualties = px.bar(
                casualty_counts,
                x="casualties",
                y="accidents",
                text="accidents",
                labels={
                    "casualties": "Пострадавших в одном ДТП",
                    "accidents": "Количество ДТП",
                },
                template="plotly_white",
            )
            fig_casualties.update_traces(
                marker_color=[
                    "#B33440" if value == maximum else "#547DA4"
                    for value in casualty_counts["casualties"]
                ],
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "Пострадавших: %{x}<br>"
                    "ДТП: %{y}<extra></extra>"
                ),
            )
            fig_casualties.update_xaxes(
                dtick=1,
                range=[0, maximum + 1],
            )
            fig_casualties.update_yaxes(
                type="log",
                tickvals=[1, 10, 100, 1000, 10000],
                ticktext=["1", "10", "100", "1 000", "10 000"],
                title="Количество ДТП — логарифмическая шкала",
                range=[-0.2, 4.2],
            )

            extreme = current.loc[casualties.idxmax()]
            fig_casualties.add_annotation(
                x=maximum,
                y=1,
                text=(
                    f"{maximum} пострадавших:<br>"
                    f"{int(extreme['dead_count'])} погибших, "
                    f"{int(extreme['injured_count'])} раненых"
                ),
                showarrow=True,
                ax=-135,
                ay=-85,
            )
            fig_casualties.update_layout(height=480)

            st.plotly_chart(fig_casualties, width="stretch")

            st.caption(
                f"Самое массовое ДТП в выбранном срезе: "
                f"{int(extreme['participants_count'])} участников, "
                f"{int(extreme['injured_count'])} раненых и "
                f"{int(extreme['dead_count'])} погибших. "
                "Большая высота столбца означает больше ДТП "
                "с данным числом пострадавших."
            )
        st.divider()
        st.subheader("Как различается тяжесть последствий по типам ДТП")

        severity_order = ["Легкий", "Тяжёлый", "С погибшими"]
        severity_data = current.loc[
            current["severity"].isin(severity_order)
            & current["category"].notna()
        ]
        top_types = severity_data["category"].value_counts().head(8)
        if top_types.empty:
            st.info("В срезе нет ДТП с известным типом и тяжестью.")
        else:
            severity_counts = pd.crosstab(
                severity_data["category"], severity_data["severity"]
            ).reindex(index=top_types.index, columns=severity_order, fill_value=0)
            severity_percent = severity_counts.div(
                severity_counts.sum(axis=1), axis=0
            ).mul(100)
            row_labels = [
                f"{category} (n={int(severity_counts.loc[category].sum())})"
                for category in severity_counts.index
            ]
            fig_severity = px.imshow(
                severity_percent.to_numpy(),
                x=severity_order,
                y=row_labels,
                text_auto=".1f",
                aspect="auto",
                color_continuous_scale="Blues",
                zmin=0,
                zmax=100,
                labels={
                    "x": "Последствия",
                    "y": "Тип ДТП",
                    "color": "Доля внутри типа, %",
                },
            )
            fig_severity.update_layout(
                template="plotly_white",
                height=max(430, 68 * len(row_labels) + 120),
                margin=dict(l=20, r=20, t=30, b=30),
            )
            st.plotly_chart(fig_severity, width="stretch")
            st.caption(
                f"Показаны {len(top_types)} наиболее частых типов: "
                f"{int(severity_counts.to_numpy().sum())} ДТП с известными "
                "типом и тяжестью. В каждой строке проценты рассчитаны "
                "внутри типа ДТП; n указано рядом с названием. "
                "При малом n доли меняются от отдельных происшествий."
            )
    with geography:
        map_points = current[current["map_valid"]].copy()
        st.caption(
            f"Пригодны для карты {len(map_points)} из {len(current)} ДТП; "
            f"не отображаются из-за координат {len(current) - len(map_points)}. "
            "Координаты остальных записей сохранены для других расчётов."
        )
        if map_points.empty:
            st.info("В срезе нет пригодных для карты координат.")
        else:
            map_view = st.radio(
                "Представление", ["Точки", "Гексагоны"],
                horizontal=True, key="map_view",
            )
            backdrop = st.checkbox("Показывать подложку карты", value=True)
            center = {
                "lat": float(map_points["latitude"].median()),
                "lon": float(map_points["longitude"].median()),
            }
            if map_view == "Точки":
                points = map_points
                if len(points) > 5000:
                    points = points.sample(5000, random_state=42)
                    st.caption(
                        f"Показана случайная подвыборка {len(points)} из "
                        f"{len(map_points)} точек (seed=42)."
                    )
                points = points.copy()
                points["severity_display"] = points["severity"].fillna(
                    "〈значение отсутствует〉"
                )
                fig_map = px.scatter_map(
                    points, lat="latitude", lon="longitude",
                    color="severity_display",
                    color_discrete_map={
                        "Легкий": "#3579B8", "Тяжёлый": "#C18A16",
                        "С погибшими": "#B33440",
                        "〈значение отсутствует〉": "#8D939C",
                    },
                    category_orders={
                        "severity_display": [
                            "Легкий", "Тяжёлый", "С погибшими"
                        ]
                    },
                    hover_data=[
                        "source_row", "id", "datetime", "category", "region"
                    ],
                    labels={"severity_display": "Последствия", **LABELS},
                    opacity=0.6, zoom=7, center=center,
                    map_style="open-street-map" if backdrop else "white-bg",
                    height=620,
                )
            else:
                hex_data, hex_geojson = aggregate_hexagons(map_points)
                fig_map = px.choropleth_map(
                    hex_data,
                    geojson=hex_geojson,
                    locations="cell_id",
                    featureidkey="properties.cell_id",
                    color="band",
                    category_orders={"band": HEX_BANDS},
                    color_discrete_map=dict(zip(HEX_BANDS, HEX_COLORS)),
                    hover_data={
                        "accidents": True, "cell_id": False, "band": False
                    },
                    labels={
                        "band": "ДТП в гексагоне",
                        "accidents": "Число ДТП",
                    },
                    center=center, zoom=7,
                    map_style="open-street-map" if backdrop else "white-bg",
                    opacity=0.75, height=620,
                )
                fig_map.update_traces(
                    marker_line_width=0.25,
                    marker_line_color="rgba(40, 60, 80, 0.35)",
                )
                st.caption(
                    f"{len(hex_data)} занятых гексагонов со стороной 3 км "
                    "(площадь около 23,4 км²). Цвет — число ДТП; "
                    f"в сумме показаны все {int(hex_data['accidents'].sum())} "
                    "ДТП с пригодными координатами. Сетка построена "
                    "в EPSG:32636, затем переведена в EPSG:4326."
                )
            st.plotly_chart(fig_map, width="stretch")
            st.caption(
                "Подложка: © OpenStreetMap contributors, https://www.openstreetmap.org/copyright. "
                "Координаты взяты из выгрузки; принадлежность региону здесь не проверена."
            )
    with conditions:
        st.subheader("Связан ли стаж водителя с последствиями ДТП?")

        experience_data = current.loc[
            current["one_driver_experience"].notna()
        ].copy()
        experience_data["fatal"] = experience_data["dead_count"].gt(0)

        if experience_data.empty:
            st.info("В срезе нет ДТП с одним водителем и известным стажем.")
        else:
            by_experience = experience_data.groupby(
                "one_driver_experience"
            ).agg(
                accidents=("fatal", "size"),
                fatal_accidents=("fatal", "sum"),
            )
            points = by_experience.loc[
                by_experience["accidents"] >= 20
            ]

            if points.empty:
                st.info(
                    "В выбранном срезе нет значения стажа "
                    "хотя бы с 20 ДТП для сравнения."
                )
            else:
                point_rate = (
                    points["fatal_accidents"] / points["accidents"]
                )
                ci_low, ci_high = proportion_confint(
                    count=points["fatal_accidents"].to_numpy(),
                    nobs=points["accidents"].to_numpy(),
                    alpha=0.05,
                    method="wilson",
                )
                all_years = by_experience.reindex(
                    range(int(by_experience.index.max()) + 1),
                    fill_value=0,
                )
                window_n = all_years["accidents"].rolling(
                    5, center=True, min_periods=3
                ).sum()
                window_fatal = all_years["fatal_accidents"].rolling(
                    5, center=True, min_periods=3
                ).sum()
                trend = (
                    100 * window_fatal / window_n
                ).where(window_n >= 100)

                fig_experience = go.Figure()
                fig_experience.add_trace(
                    go.Scatter(
                        x=points.index,
                        y=100 * point_rate,
                        mode="markers",
                        name="Отдельный год стажа",
                        marker=dict(
                            size=(
                                8 + 14 * points["accidents"]
                                / points["accidents"].max()
                            ),
                            color="#3579B8",
                            opacity=0.8,
                        ),
                        error_y=dict(
                            type="data",
                            symmetric=False,
                            array=100 * (ci_high - point_rate.to_numpy()),
                            arrayminus=100 * (point_rate.to_numpy() - ci_low),
                            color="rgba(53, 121, 184, 0.38)",
                            thickness=1,
                            width=0,
                        ),
                        customdata=points[
                            ["fatal_accidents", "accidents"]
                        ].to_numpy(),
                        hovertemplate=(
                            "Стаж: %{x} лет<br>"
                            "ДТП с погибшими: %{customdata[0]} "
                            "из %{customdata[1]}<br>"
                            "Доля: %{y:.1f}%<extra></extra>"
                        ),
                    )
                )
                fig_experience.add_trace(
                    go.Scatter(
                        x=trend.index,
                        y=trend,
                        mode="lines",
                        name="Соседние пять лет стажа",
                        line=dict(color="#B33440", width=3),
                        hovertemplate=(
                            "Стаж около %{x} лет<br>"
                            "Доля в пятилетнем окне: "
                            "%{y:.1f}%<extra></extra>"
                        ),
                    )
                )
                fig_experience.update_layout(
                    template="plotly_white",
                    height=480,
                    xaxis_title="Водительский стаж, лет",
                    yaxis_title="ДТП с погибшими, %",
                    legend_title_text="",
                )
                fig_experience.update_yaxes(rangemode="tozero")
                st.plotly_chart(fig_experience, width="stretch")

                st.caption(
                    f"В срезе {len(experience_data)} ДТП с ровно одним "
                    "водителем и известным стажем. Каждая точка — доля "
                    "для конкретного числа лет стажа; размер точки "
                    "показывает число ДТП, отрезок — 95%-й интервал "
                    "Уилсона для доли. Показаны точки минимум с 20 ДТП "
                    f"({int(points['accidents'].sum())} ДТП). "
                    "Линия рассчитана по всем ДТП в срезе, объединяет "
                    "соседние пять значений стажа и "
                    "показывается при суммарном числе не менее 100 ДТП. "
                    "Это описательная связь, а не оценка влияния опыта "
                    "водителя на исход ДТП."
                )

        st.divider()
        st.subheader("Когда происходят ДТП и какова доля случаев с погибшими")
        hourly = current.assign(
            fatal=current["dead_count"].gt(0)
        ).groupby("hour").agg(
            accidents=("fatal", "size"),
            fatal_accidents=("fatal", "sum"),
        ).reindex(range(24), fill_value=0)
        occupied_hours = hourly["accidents"].gt(0)
        hour_rate = (
            100 * hourly.loc[occupied_hours, "fatal_accidents"]
            / hourly.loc[occupied_hours, "accidents"]
        )
        hour_low, hour_high = proportion_confint(
            hourly.loc[occupied_hours, "fatal_accidents"].to_numpy(),
            hourly.loc[occupied_hours, "accidents"].to_numpy(),
            alpha=0.05,
            method="wilson",
        )
        fig_hour = make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            row_heights=[0.42, 0.58], vertical_spacing=0.09,
        )
        fig_hour.add_trace(
            go.Bar(
                x=hourly.index, y=hourly["accidents"],
                name="Количество ДТП", marker_color="#547DA4",
                hovertemplate="Час: %{x}:00<br>ДТП: %{y}<extra></extra>",
            ), row=1, col=1,
        )
        fig_hour.add_trace(
            go.Scatter(
                x=hour_rate.index, y=hour_rate,
                mode="markers+lines",
                name="Доля ДТП с погибшими",
                line=dict(color="#B33440", width=2),
                marker=dict(size=8),
                error_y=dict(
                    type="data", symmetric=False,
                    array=100 * hour_high - hour_rate.to_numpy(),
                    arrayminus=hour_rate.to_numpy() - 100 * hour_low,
                    thickness=1, width=2,
                ),
                customdata=hourly.loc[occupied_hours, [
                    "fatal_accidents", "accidents"
                ]].to_numpy(),
                hovertemplate=(
                    "Час: %{x}:00<br>С погибшими: "
                    "%{customdata[0]} из %{customdata[1]} ДТП<br>"
                    "Доля: %{y:.1f}%<extra></extra>"
                ),
            ), row=2, col=1,
        )
        fig_hour.update_xaxes(
            title_text="Час начала ДТП", dtick=1, row=2, col=1
        )
        fig_hour.update_yaxes(title_text="ДТП", rangemode="tozero", row=1)
        fig_hour.update_yaxes(
            title_text="С погибшими, %", rangemode="tozero", row=2
        )
        fig_hour.update_layout(
            template="plotly_white", height=600, showlegend=False,
            margin=dict(l=30, r=20, t=30, b=45),
        )
        st.plotly_chart(fig_hour, width="stretch")
        st.caption(
            "Верхняя панель — число ДТП по часу начала, нижняя — доля ДТП "
            "с погибшими внутри каждого часа. Отрезки показывают "
            "95%-е интервалы Уилсона. При малом числе ДТП оценки доли "
            "менее точны; график не показывает риск одной поездки."
        )

        st.divider()
        st.subheader("Как различается доля ДТП с погибшими при разном освещении")
        light_labels = {
            "Светлое время суток": "День",
            "Сумерки": "Сумерки",
            "В темное время суток, освещение включено": "Ночь: свет включён",
            "В темное время суток, освещение отсутствует": "Ночь: освещения нет",
            "В темное время суток, освещение не включено": "Ночь: свет не включён",
        }
        light_data = current.loc[current["light"].notna()].copy()
        light_data["fatal"] = light_data["dead_count"].gt(0)
        light_groups = light_data.groupby("light").agg(
            accidents=("fatal", "size"),
            fatal_accidents=("fatal", "sum"),
        )
        if light_groups.empty:
            st.info("В срезе нет ДТП с известными условиями освещения.")
        else:
            light_groups["rate"] = (
                100 * light_groups["fatal_accidents"]
                / light_groups["accidents"]
            )
            light_groups = light_groups.sort_values("rate")
            light_low, light_high = proportion_confint(
                light_groups["fatal_accidents"].to_numpy(),
                light_groups["accidents"].to_numpy(),
                alpha=0.05, method="wilson",
            )
            light_names = [
                f"{light_labels.get(name, name)} (n={int(row.accidents)})"
                for name, row in light_groups.iterrows()
            ]
            light_rate = light_groups["rate"].to_numpy()
            fig_light = go.Figure(go.Scatter(
                x=light_rate, y=light_names,
                mode="markers", marker=dict(size=12, color="#3579B8"),
                error_x=dict(
                    type="data", symmetric=False,
                    array=100 * light_high - light_rate,
                    arrayminus=light_rate - 100 * light_low,
                    thickness=2, width=5,
                ),
                customdata=light_groups[[
                    "fatal_accidents", "accidents"
                ]].to_numpy(),
                hovertemplate=(
                    "%{y}<br>С погибшими: %{customdata[0]} "
                    "из %{customdata[1]} ДТП<br>"
                    "Доля: %{x:.1f}%<extra></extra>"
                ),
            ))
            fig_light.update_layout(
                template="plotly_white",
                height=max(400, 58 * len(light_groups) + 140),
                xaxis_title="ДТП с погибшими внутри группы, %",
                yaxis_title="",
                margin=dict(l=20, r=30, t=30, b=50),
            )
            fig_light.update_xaxes(rangemode="tozero")
            st.plotly_chart(fig_light, width="stretch")
            st.caption(
                f"Показаны {len(light_data)} ДТП с известным освещением "
                "в выбранном срезе. Точки — доли внутри каждой группы, "
                "отрезки — отдельные 95%-е интервалы Уилсона. "
                "Различия не доказывают влияния освещения: группы "
                "могут отличаться по месту, часу и типу дороги."
            )

    with hypotheses:
        st.subheader("Проверка трёх гипотез")
        st.info(
            "Результаты рассчитаны по исходной выгрузке за фиксированные "
            "периоды и **не меняются от фильтров в боковой панели**. "
            "Это позволяет сравнивать те же группы, что и в отчёте."
        )
        hypothesis_frame = dated[[
            "year", "light", "dead_count", "has_children_tag",
            "severity", "category", "injured_count",
        ]]
        results = fixed_hypothesis_results(hypothesis_frame)

        with st.container(border=True):
            st.markdown("#### 1. Освещение и ДТП с погибшими")
            st.caption(
                f"Фиксированная выборка: 2015–2025 годы, "
                f"{results['full_n']} ДТП в исходной выгрузке. "
                "Сравнение только двух условий тёмного времени суток. "
                "Единица анализа — ДТП."
            )
            lighting = results["lighting"]
            if not lighting["available"]:
                st.info("В выгрузке недостаточно записей для этого сравнения.")
            else:
                st.markdown(
                    "**H₀:** доля ДТП с погибшими одинакова без освещения "
                    "и при включённом освещении. "
                    "**H₁:** доли различаются."
                )
                st.table(pd.DataFrame([
                    {
                        "Группа": "Ночь: освещение отсутствует",
                        "ДТП": lighting["n_a"],
                        "С погибшими": lighting["positive_a"],
                        "Доля": f"{lighting['rate_a']:.2f}%",
                    },
                    {
                        "Группа": "Ночь: освещение включено",
                        "ДТП": lighting["n_b"],
                        "С погибшими": lighting["positive_b"],
                        "Доля": f"{lighting['rate_b']:.2f}%",
                    },
                ]))
                st.metric(
                    "Разность долей: без освещения − с освещением",
                    f"{lighting['effect']:+.2f} п.п.",
                )
                st.markdown(
                    f"**95% ДИ разности:** [{lighting['ci_low']:.2f}; "
                    f"{lighting['ci_high']:.2f}] п.п. · "
                    f"**χ²({lighting['dof']}) = {lighting['chi2']:.3f}; "
                    f"p = {lighting['p_value']:.3g}.**"
                )
                st.caption(
                    "Двусторонний χ²-тест без поправки Йейтса; "
                    f"минимальная ожидаемая частота "
                    f"{lighting['min_expected']:.2f}. "
                    "ДИ — percentile bootstrap разности долей: "
                    "10 000 повторений, seed=42, пересэмплировка ДТП "
                    "отдельно в каждой группе. "
                    f"{hypothesis_decision(lighting['p_value'])} "
                    "Наблюдаемая связь не доказывает причинное влияние "
                    "освещения."
                )

        with st.container(border=True):
            st.markdown("#### 2. Отметка «Дети» и тяжёлая категория ДТП")
            st.caption(
                f"Фиксированная выборка: 2020–2024 годы, "
                f"{results['children_period_n']} ДТП. "
                "Единица анализа — ДТП. «Без отметки» не означает, "
                "что детей не было."
            )
            children_result = results["children"]
            if not children_result["available"]:
                st.info("В выгрузке недостаточно записей для этого сравнения.")
            else:
                st.markdown(
                    "**H₀:** доля ДТП категории «Тяжёлый» одинакова в "
                    "двух группах. **H₁:** доли различаются. "
                    "Остальные категории, включая «С погибшими», входят "
                    "во вторую колонку таблицы 2 × 2."
                )
                st.table(pd.DataFrame([
                    {
                        "Группа": "С отметкой «Дети»",
                        "ДТП": children_result["n_a"],
                        "Тяжёлых": children_result["positive_a"],
                        "Доля": f"{children_result['rate_a']:.2f}%",
                    },
                    {
                        "Группа": "Без отметки «Дети»",
                        "ДТП": children_result["n_b"],
                        "Тяжёлых": children_result["positive_b"],
                        "Доля": f"{children_result['rate_b']:.2f}%",
                    },
                ]))
                st.metric(
                    "Разность долей: с отметкой − без отметки",
                    f"{children_result['effect']:+.2f} п.п.",
                )
                st.markdown(
                    f"**95% ДИ разности:** "
                    f"[{children_result['ci_low']:.2f}; "
                    f"{children_result['ci_high']:.2f}] п.п. · "
                    f"**χ²({children_result['dof']}) = "
                    f"{children_result['chi2']:.3f}; "
                    f"p = {children_result['p_value']:.3g}.**"
                )
                st.caption(
                    "Двусторонний χ²-тест без поправки Йейтса; "
                    f"минимальная ожидаемая частота "
                    f"{children_result['min_expected']:.2f}. "
                    "ДИ — percentile bootstrap разности долей: "
                    "10 000 повторений, seed=42, пересэмплировка ДТП "
                    "отдельно в каждой группе. "
                    f"{hypothesis_decision(children_result['p_value'])} "
                    "Сравнение исследовательское и не доказывает причину."
                )

        with st.container(border=True):
            st.markdown("#### 3. Раненые: съезд с дороги и столкновение")
            st.caption(
                "Фиксированная выборка: 2015–2025 годы. "
                "Единица анализа — ДТП; показатель — число раненых "
                "на одно происшествие."
            )
            injured = results["injured"]
            if not injured["available"]:
                st.info("В выгрузке недостаточно записей для этого сравнения.")
            else:
                st.markdown(
                    "**H₀:** среднее число раненых одинаково при съезде "
                    "с дороги и столкновении. **H₁:** средние различаются."
                )
                st.table(pd.DataFrame([
                    {
                        "Тип ДТП": "Съезд с дороги",
                        "ДТП": injured["n_a"],
                        "Среднее раненых на ДТП": f"{injured['mean_a']:.2f}",
                    },
                    {
                        "Тип ДТП": "Столкновение",
                        "ДТП": injured["n_b"],
                        "Среднее раненых на ДТП": f"{injured['mean_b']:.2f}",
                    },
                ]))
                st.metric(
                    "Разность средних: съезд − столкновение",
                    f"{injured['effect']:+.3f} раненых на ДТП",
                )
                st.markdown(
                    f"**95% ДИ разности:** [{injured['ci_low']:.3f}; "
                    f"{injured['ci_high']:.3f}] раненых на ДТП · "
                    f"**t = {injured['t']:.3f}; "
                    f"df = {injured['dof']:.2f}; "
                    f"p = {injured['p_value']:.3g}.**"
                )
                st.caption(
                    "Двусторонний t-тест Уэлча и его 95%-й интервал "
                    "относятся к одной разности средних. "
                    f"{hypothesis_decision(injured['p_value'])} "
                    "Меньшее среднее число "
                    "раненых не означает, что съезд с дороги безопаснее: "
                    "погибшие учитываются отдельно."
                )

        st.caption(
            "Все три сравнения были выбраны после изучения данных. "
            "p-value не скорректированы за выбор нескольких вопросов; "
            "выводы описывают ассоциации в выгрузке, а не причины."
        )

    with projections:
        st.subheader("Сходство обстоятельств ДТП")
        st.info(
            "Проекции рассчитаны один раз на фиксированной выборке "
            "2015–2025 годов и **не меняются от фильтров в боковой панели**. "
            "Одинаковые ДТП и признаки используются в PCA и обоих запусках t-SNE."
        )
        projection_frame = dated[[
            "year", "source_row", "id", "severity", "category",
            "light", "hour", "participants_count",
        ]]
        projection_result = fixed_projection_results(projection_frame)
        if not projection_result["available"]:
            st.info(
                "Для проекций нужно не менее 100 ДТП с известной тяжестью "
                "и заполненными исходными признаками."
            )
        else:
            projection_sample = projection_result["sample"]
            variance = projection_result["variance"]
            st.markdown(
                f"**Что означает близость точек:** ДТП похожи по типу, "
                f"освещению, часу и числу участников. Взяты "
                f"**{len(projection_sample)} ДТП** из "
                f"{projection_result['known_severity_n']} с известной "
                f"тяжестью (seed={SEED}); из-за пропусков в четырёх "
                f"полях исключено "
                f"{projection_result['excluded_missing']}. "
                f"После кодирования — "
                f"**{projection_result['feature_count']} признаков**. "
                "Тяжесть используется только для цвета и не входит "
                "в расчёт координат."
            )
            with st.expander("Как подготовлены признаки"):
                st.markdown(
                    "Тип ДТП и освещение закодированы отдельными "
                    "индикаторами; редкие типы объединены в «Прочие». "
                    "Час представлен синусом и косинусом, чтобы 23:00 "
                    "было близко к 00:00. К числу участников применён "
                    "log(1 + x). Затем из каждого числового столбца "
                    "вычтено среднее и столбец разделён на его "
                    "стандартное отклонение."
                )
                st.dataframe(pd.DataFrame({
                    "Признак после кодирования": projection_result["feature_names"],
                    "Среднее после": projection_result["scaled_means"],
                    "Ст. отклонение после": projection_result["scaled_stds"],
                }).round(3), hide_index=True, width="stretch")

            projection_colors = {
                "Легкий": "#3579B8",
                "Тяжёлый": "#C18A16",
                "С погибшими": "#B33440",
            }
            hover_fields = {
                "id": True,
                "category_group": True,
                "light_group": True,
                "hour": True,
                "participants_count": True,
            }
            st.divider()
            st.markdown("#### PCA: главные направления различий")
            fig_pca = px.scatter(
                projection_sample, x="PC1", y="PC2", color="severity",
                category_orders={
                    "severity": ["Легкий", "Тяжёлый", "С погибшими"]
                },
                color_discrete_map=projection_colors,
                hover_data=hover_fields,
                opacity=0.52, render_mode="webgl",
                labels={
                    "PC1": f"PC1 — {variance[0]:.1%} дисперсии",
                    "PC2": f"PC2 — {variance[1]:.1%} дисперсии",
                    "severity": "Тяжесть ДТП",
                    "category_group": "Тип ДТП",
                    "light_group": "Освещение",
                    "hour": "Час",
                    "participants_count": "Участников",
                },
            )
            fig_pca.update_traces(marker_size=6)
            fig_pca.update_layout(template="plotly_white", height=600)
            st.plotly_chart(fig_pca, width="stretch")
            st.caption(
                f"PC1 объясняет {variance[0]:.1%}, PC2 — "
                f"{variance[1]:.1%}; вместе — {variance.sum():.1%} "
                "дисперсии подготовленных признаков. "
                "Цвета тяжести смешиваются: двумерная линейная "
                "проекция не даёт чёткого разделения по исходу ДТП."
            )
            with st.expander("На каких признаках основана интерпретация осей PCA"):
                loadings = projection_result["loadings"]
                for component in ("PC1", "PC2"):
                    st.markdown(f"**Крупнейшие коэффициенты {component}**")
                    ordered = loadings.reindex(
                        loadings[component].abs().sort_values(
                            ascending=False
                        ).index
                    ).head(8)
                    st.dataframe(
                        ordered.round(3), width="stretch"
                    )
                st.caption(
                    "PC1 противопоставляет светлое время суток "
                    "ночным условиям и части суточного цикла. "
                    "На PC2 положительно влияют столкновение и число "
                    "участников, отрицательно — съезд с дороги. "
                    "Знак любой компоненты можно обратить без изменения "
                    "смысла проекции."
                )

            st.divider()
            st.markdown("#### t-SNE: соседи при двух значениях perplexity")
            st.caption(
                "В обоих случаях: 2 измерения, init='pca', "
                "learning_rate='auto', max_iter=1000, "
                f"random_state={SEED}; меняется только perplexity. "
                "Оси t-SNE не имеют предметного смысла, а расстояния "
                "между отдельными пятнами нельзя читать как меру различия ДТП."
            )
            columns = st.columns(2)
            for column, perplexity in zip(columns, PERPLEXITIES):
                with column:
                    figure = px.scatter(
                        projection_sample,
                        x=f"TSNE_{perplexity}_1",
                        y=f"TSNE_{perplexity}_2",
                        color="severity",
                        category_orders={
                            "severity": ["Легкий", "Тяжёлый", "С погибшими"]
                        },
                        color_discrete_map=projection_colors,
                        hover_data=hover_fields,
                        opacity=0.55, render_mode="webgl",
                        labels={
                            f"TSNE_{perplexity}_1": "Ось 1",
                            f"TSNE_{perplexity}_2": "Ось 2",
                            "severity": "Тяжесть ДТП",
                            "category_group": "Тип ДТП",
                            "light_group": "Освещение",
                            "hour": "Час",
                            "participants_count": "Участников",
                        },
                        title=f"perplexity = {perplexity}",
                    )
                    figure.update_traces(marker_size=5)
                    figure.update_layout(
                        template="plotly_white", height=520,
                        legend_title_text="Тяжесть ДТП",
                    )
                    st.plotly_chart(figure, width="stretch")

            neighbors_30 = projection_result["neighbors"][30]
            neighbors_50 = projection_result["neighbors"][50]
            st.markdown(
                "**Проверка по исходным данным.** Среди десяти "
                "ближайших соседей точки доля совпадений по типу ДТП "
                f"составляет {neighbors_30['category_group']:.1%} при "
                f"perplexity=30 и {neighbors_50['category_group']:.1%} "
                "при perplexity=50; по освещению — "
                f"{neighbors_30['light_group']:.1%} и "
                f"{neighbors_50['light_group']:.1%}. "
                "Это ожидаемо: оба признака использованы при построении. "
                "По тяжести совпадение составляет "
                f"{neighbors_30['severity']:.1%} и "
                f"{neighbors_50['severity']:.1%} против "
                f"{neighbors_30['severity_baseline']:.1%} для "
                "случайной пары ДТП."
            )
            st.caption(
                f"При смене perplexity сохраняются в среднем "
                f"{projection_result['neighbor_overlap']:.1%} из десяти "
                "ближайших соседей каждой точки. Это описание "
                "устойчивости соседства в двух картинках, не доказательство "
                "существования кластеров и не проверка влияния признаков "
                "на тяжесть последствий."
            )

    st.divider()
    st.subheader("Три главных вывода")
    st.caption(
        "Выводы ниже относятся к полной выборке за 2015–2025 годы "
        "и не пересчитываются при изменении фильтров."
    )
    st.markdown(
        "1. **Число зарегистрированных ДТП сократилось**, с 1392 в 2015 году "
        "до 465 в 2025 году. При этом в большинстве лет февраль и март "
        "были ниже среднесуточного уровня своего года, а август и сентябрь — выше.\n"
        "2. **Ночью без освещения доля ДТП с погибшими выше**, чем при "
        "включённом освещении: 28,62% против 12,11%. Это ассоциация, "
        "а не доказанный эффект освещения.\n"
        "3. **ДТП распределены по территории неравномерно:** 2531 из 9762 "
        "происшествий с пригодными координатами попали в четыре соседних "
        "гексагона у Брянска. Концентрация записей не равна риску поездки."
    )
    st.markdown(
        "**Что проверить дальше:** сохранится ли разница по освещению "
        "при сравнении ДТП того же часа, типа дороги и территории? "
        "К этому вопросу ведут различия в суточных профилях числа ДТП "
        "и доли случаев с погибшими."
    )

    st.divider()

    with st.expander("Данные и методика", expanded=False):
        st.markdown(
            "Источник: [открытые данные «Карты ДТП»]"
            "(https://dtp-stat.ru/opendata/). "
            "Единица основного анализа — одно происшествие."
        )
        st.caption(
            f"В выбранном срезе: {len(current)} ДТП; "
            f"уникальных непустых ID: {current['id'].nunique()}; "
            f"исключено только из карты: "
            f"{int((~current['map_valid']).sum())}."
        )
        columns = ["source_row", "id", "datetime", "region", "category", "severity",
                   "participants_count", "injured_count", "dead_count", "latitude", "longitude"]
        st.dataframe(current[columns].head(500), hide_index=True, width="stretch")
        st.caption("Первые 500 записей текущего среза; CSV содержит весь срез.")
        st.download_button(
            "Скачать текущий срез CSV", current[columns].to_csv(index=False).encode("utf-8-sig"),
            file_name="selected_records.csv", mime="text/csv",
        )
        lookup = current.set_index("source_row")
        chosen = st.selectbox(
            "Открыть исходную запись", current["source_row"].tolist(),
            format_func=lambda index: f"Строка {index} · ID {lookup.at[index, 'id']}",
        )
        st.json(records[int(chosen)], expanded=False)


if __name__ == "__main__":
    main()
