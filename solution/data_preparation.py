import pandas as pd


VALID_SEVERITY = [
    "Легкий",
    "Тяжёлый",
    "С погибшими",
]


def prepare_accidents(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    result["datetime"] = pd.to_datetime(
        result["datetime"],
        errors="coerce",
    )

    result["year"] = result["datetime"].dt.year
    result["month"] = result["datetime"].dt.month
    result["hour"] = result["datetime"].dt.hour
    result["weekday"] = result["datetime"].dt.dayofweek
    result["fatal"] = result["dead_count"] > 0

    return result


def severity_sample(df: pd.DataFrame) -> pd.DataFrame:
    return df[
        df["severity"].isin(VALID_SEVERITY)
    ].copy()


def complete_years_sample(df: pd.DataFrame) -> pd.DataFrame:
    return df[
        df["year"].between(2015, 2025)
    ].copy()


def prepare_vehicles(vehicles_df: pd.DataFrame) -> pd.DataFrame:
    result = vehicles_df.copy()

    result["year_clean"] = result["year"]

    result.loc[
        result["year_clean"] == 1,
        "year_clean"
    ] = pd.NA

    return result


def prepare_drivers(participants_df: pd.DataFrame) -> pd.DataFrame:
    result = participants_df[
        participants_df["role"] == "Водитель"
    ].copy()

    result["experience_clean"] = (
        result["years_of_driving_experience"]
        .replace([95, 96, 99], pd.NA)
    )

    return result