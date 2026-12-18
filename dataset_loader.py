from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import PowerTransformer


DEFAULT_SOURCE = Path("datos/WCA_export_results.tsv")
DEFAULT_COMPETITIONS = Path("datos/WCA_export_competitions.tsv")
DEFAULT_MASTER = Path("datos/dataset_master.csv")
DEFAULT_TRANSFORMERS = Path("datos/transformers.pkl")


def build_processed_dataset(
    source_path=DEFAULT_SOURCE,
    competitions_path=DEFAULT_COMPETITIONS,
    include_first_competition=False,
    person_ids=None,
    level_by_person=None,
):
    result_columns = [
        "id", "person_id", "competition_id", "event_id", "round_type_id",
        "format_id", "average",
    ]
    if person_ids is None:
        results = pd.read_csv(
            source_path,
            sep="\t",
            low_memory=False,
            usecols=result_columns,
        )
    else:
        person_ids = {str(person_id) for person_id in person_ids}
        if not person_ids:
            raise ValueError("person_ids no puede estar vacio.")
        matching_chunks = []
        for chunk in pd.read_csv(
            source_path,
            sep="\t",
            low_memory=False,
            usecols=result_columns,
            chunksize=250_000,
        ):
            matching = chunk[chunk["person_id"].astype(str).isin(person_ids)]
            if not matching.empty:
                matching_chunks.append(matching)
        results = (
            pd.concat(matching_chunks, ignore_index=True)
            if matching_chunks
            else pd.DataFrame(columns=result_columns)
        )
    competitions = pd.read_csv(
        competitions_path,
        sep="\t",
        low_memory=False,
        usecols=["id", "year", "month", "day"],
    )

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

    if level_by_person is None:
        levels = pd.qcut(
            data.groupby("person_id").size(),
            q=[0, 0.25, 0.75, 1.0],
            labels=["principiante", "intermedio", "avanzado"],
        ).rename("nivel")
        data = data.merge(levels.reset_index(), on="person_id")
    else:
        level_by_person = {
            str(person_id): level
            for person_id, level in level_by_person.items()
        }
        data["nivel"] = pd.Categorical(
            data["person_id"].astype(str).map(level_by_person),
            categories=["principiante", "intermedio", "avanzado"],
            ordered=True,
        )
        if data["nivel"].isna().any():
            raise ValueError("Falta el nivel de algun cubero seleccionado.")
    data["diff"] = data.groupby("person_id")["average"].diff()
    if not include_first_competition:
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
    include_first_competition=False,
    person_ids=None,
):
    master = pd.read_csv(master_path, usecols=[
        "person_id", "competition_id", "result_id", "ruta_fuente", "lista"
    ])
    selected = master[master["lista"].isin(list(lists))].copy()
    level_by_person = None
    if person_ids is not None:
        requested_people = {str(person_id) for person_id in person_ids}
        selected = selected[
            selected["person_id"].astype(str).isin(requested_people)
        ].copy()
        person_lists = selected[["person_id", "lista"]].drop_duplicates()
        if person_lists["person_id"].duplicated().any():
            raise ValueError("Cada cubero debe pertenecer a una unica lista.")
        level_by_person = {}
        for person_id, lista in person_lists.itertuples(index=False, name=None):
            level = str(lista).rsplit("_", 1)[-1]
            if level not in {"principiante", "intermedio", "avanzado"}:
                raise ValueError(f"No se pudo determinar el nivel de {person_id}.")
            level_by_person[str(person_id)] = level
    if selected.empty:
        raise ValueError(f"No hay filas para las listas solicitadas: {list(lists)}")

    data = build_processed_dataset(
        source_path,
        competitions_path,
        include_first_competition=include_first_competition,
        person_ids=level_by_person.keys() if level_by_person is not None else None,
        level_by_person=level_by_person,
    )
    if include_first_competition:
        person_lists = selected[["person_id", "lista"]].drop_duplicates()
        if person_lists["person_id"].duplicated().any():
            raise ValueError("Cada cubero debe pertenecer a una única lista.")
        data = data.merge(person_lists, how="inner", on="person_id")
    else:
        key_columns = ["person_id", "competition_id", "result_id"]
        selected_keys = selected[key_columns].drop_duplicates()
        data = data.merge(selected_keys, how="inner", on=key_columns)
        data["lista"] = data[key_columns].merge(
            selected[[*key_columns, "lista"]], how="left", on=key_columns
        )["lista"].to_numpy()

    if transform:
        transformers = joblib.load(transformers_path)
        for level, group in data.groupby("nivel",observed=False):
            group_to_transform = (
                group.dropna(subset=["diff"])
                if include_first_competition
                else group
            )
            if not group_to_transform.empty:
                data.loc[group_to_transform.index, "diff_transformado"] = (
                    transformers[level]
                    .transform(group_to_transform[["diff"]])
                    .ravel()
                )
    return data.sort_values(["person_id", "t"]).reset_index(drop=True)


def fit_transformers_on_development(data):
    transformers = {}
    history = data[~data["es_target"]]
    for level in history["nivel"].dropna().unique():
        transformer = PowerTransformer(method="yeo-johnson")
        transformer.fit(history.loc[history["nivel"] == level, ["diff"]])
        transformers[level] = transformer
    return transformers
