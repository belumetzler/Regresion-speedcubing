from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import PowerTransformer


DEFAULT_SOURCE = Path("datos/WCA_export_results.tsv")
DEFAULT_COMPETITIONS = Path("datos/WCA_export_competitions.tsv")
DEFAULT_MASTER = Path("datos/dataset_master.csv")
DEFAULT_TRANSFORMERS = Path("datos/transformers.pkl")


def build_processed_dataset(source_path=DEFAULT_SOURCE, competitions_path=DEFAULT_COMPETITIONS):
    results = pd.read_csv(source_path, sep="\t", low_memory=False)
    competitions = pd.read_csv(competitions_path, sep="\t", low_memory=False)

    results = results[
        (results["event_id"] == "333")
        & (results["round_type_id"] == "1")
        & (results["format_id"] == "a")
        & (results["average"] != -1)
    ].copy().rename(columns={"id": "result_id"})
    competitions = competitions.rename(columns={"id": "competition_id"})

    results = results.merge(
        competitions[["competition_id", "year", "month", "day"]],
        how="inner",
        on="competition_id",
    )
    counts = results.groupby("person_id")["competition_id"].nunique()
    eligible_people = counts[counts >= 7].index
    results = results[results["person_id"].isin(eligible_people)]

    data = results[
        ["person_id", "competition_id", "result_id", "day", "month", "year", "average"]
    ].drop_duplicates()
    data = data.sort_values(["person_id", "year", "month", "day"]).copy()
    data["t"] = data.groupby("person_id").cumcount() + 1
    data = data.drop(columns=["day", "month", "year"])

    levels = pd.qcut(
        data.groupby("person_id").size(),
        q=[0, 0.25, 0.75, 1.0],
        labels=["principiante", "intermedio", "avanzado"],
    ).rename("nivel")
    data = data.merge(levels.reset_index(), on="person_id")
    data["diff"] = data.groupby("person_id")["average"].diff()
    data = data.dropna(subset=["diff"]).copy()
    data["es_target"] = data.groupby("person_id").cumcount().eq(
        data.groupby("person_id")["person_id"].transform("size") - 1
    )
    return data


def load_experiment_data(
    lists,
    master_path=DEFAULT_MASTER,
    source_path=DEFAULT_SOURCE,
    competitions_path=DEFAULT_COMPETITIONS,
    transformers_path=DEFAULT_TRANSFORMERS,
    transform=True,
):
    master = pd.read_csv(master_path, usecols=[
        "person_id", "competition_id", "result_id", "ruta_fuente", "lista"
    ])
    selected = master[master["lista"].isin(list(lists))].copy()
    if selected.empty:
        raise ValueError(f"No hay filas para las listas solicitadas: {list(lists)}")

    data = build_processed_dataset(source_path, competitions_path)
    key_columns = ["person_id", "competition_id", "result_id"]
    selected_keys = selected[key_columns].drop_duplicates()
    data = data.merge(selected_keys, how="inner", on=key_columns)
    data["lista"] = data[key_columns].merge(
        selected[[*key_columns, "lista"]], how="left", on=key_columns
    )["lista"].to_numpy()

    if transform:
        transformers = joblib.load(transformers_path)
        for level, group in data.groupby("nivel",observed=False):
            data.loc[group.index, "diff_transformado"] = (
                transformers[level].transform(group[["diff"]]).ravel()
            )
    return data.sort_values(["person_id", "t"]).reset_index(drop=True)


def fit_transformers_on_train(data):
    transformers = {}
    history = data[~data["es_target"]]
    for level in history["nivel"].dropna().unique():
        transformer = PowerTransformer(method="yeo-johnson")
        transformer.fit(history.loc[history["nivel"] == level, ["diff"]])
        transformers[level] = transformer
    return transformers
