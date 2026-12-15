import hashlib
import json
import os
import shutil
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import pandas as pd


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_path(path, start):
    return os.path.relpath(path, start).replace("\\", "/")


def _archive_file(source, archive_dir, run_dir):
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(source)

    digest = sha256_file(source)
    archive_dir.mkdir(parents=True, exist_ok=True)
    destination = archive_dir / f"{source.stem}_{digest}{source.suffix}"
    if destination.exists():
        if sha256_file(destination) != digest:
            raise ValueError(f"Hash mismatch for archived artifact: {destination}")
    else:
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{source.stem}_",
            suffix=source.suffix,
            dir=archive_dir,
        )
        os.close(file_descriptor)
        temporary_path = Path(temporary_name)
        try:
            shutil.copyfile(source, temporary_path)
            if sha256_file(temporary_path) != digest:
                raise ValueError(f"Hash mismatch while archiving: {source}")
            os.replace(temporary_path, destination)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    return {
        "path": _relative_path(destination, run_dir),
        "sha256": digest,
        "size_bytes": destination.stat().st_size,
    }


def _dataframe_bundle_id(dataframes):
    digest = hashlib.sha256()
    for name, dataframe in sorted(dataframes.items()):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(f"Expected a DataFrame for {name!r}")

        schema = {
            "name": name,
            "columns": list(dataframe.columns),
            "dtypes": [str(dtype) for dtype in dataframe.dtypes],
            "shape": dataframe.shape,
            "index_type": type(dataframe.index).__name__,
            "index_dtype": str(getattr(dataframe.index, "dtype", "")),
            "index_names": list(dataframe.index.names),
            "categorical_columns": {
                column: {
                    "categories": dataframe[column].cat.categories.tolist(),
                    "ordered": dataframe[column].cat.ordered,
                }
                for column in dataframe.select_dtypes(include="category").columns
            },
        }
        digest.update(json.dumps(schema, sort_keys=True, default=str).encode("utf-8"))
        row_hashes = pd.util.hash_pandas_object(
            dataframe,
            index=True,
            categorize=True,
        )
        digest.update(row_hashes.to_numpy(dtype="uint64").tobytes())
    return digest.hexdigest()


def _archive_dataframes(dataframes, archive_dir, run_dir):
    dataset_id = _dataframe_bundle_id(dataframes)
    archive_dir.mkdir(parents=True, exist_ok=True)
    destination = archive_dir / f"model_data_{dataset_id}.joblib"

    if destination.exists():
        archived_dataframes = joblib.load(destination)
        if _dataframe_bundle_id(archived_dataframes) != dataset_id:
            raise ValueError(f"Hash mismatch for archived dataset: {destination}")
    else:
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=".model_data_",
            suffix=".joblib",
            dir=archive_dir,
        )
        os.close(file_descriptor)
        temporary_path = Path(temporary_name)
        try:
            joblib.dump(dataframes, temporary_path, compress=3)
            os.replace(temporary_path, destination)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    return dataset_id, {
        "path": _relative_path(destination, run_dir),
        "sha256": sha256_file(destination),
        "size_bytes": destination.stat().st_size,
        "format": "joblib",
        "compression": "zlib-3",
        "datasets": {
            name: {
                "rows": len(dataframe),
                "columns": list(dataframe.columns),
            }
            for name, dataframe in dataframes.items()
        },
    }


def _package_version(distribution):
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def _write_manifest(run_dir, manifest):
    manifest_path = Path(run_dir) / "dataset_manifest.json"
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=".dataset_manifest_",
        suffix=".json",
        dir=run_dir,
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    try:
        temporary_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(temporary_path, manifest_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return manifest_path


def create_run_manifest(
    run_dir,
    run_id,
    dataframes,
    dataset_master_path,
    transformers_path,
    model_config,
    split_config,
):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    results_root = run_dir.parent
    artifact_dir = results_root / "artifacts"
    dataset_dir = results_root / "datasets"

    dataset_id, dataset_snapshot = _archive_dataframes(
        dataframes,
        dataset_dir,
        run_dir,
    )
    files = {
        "dataset_master": _archive_file(
            dataset_master_path,
            artifact_dir,
            run_dir,
        ),
        "transformers": _archive_file(
            transformers_path,
            artifact_dir,
            run_dir,
        ),
    }

    transformers = joblib.load(transformers_path)
    lambda_by_level = {
        level: float(transformer.lambdas_[0])
        for level, transformer in transformers.items()
    }
    manifest = {
        "schema_version": 2,
        "run_id": run_id,
        "dataset_id": dataset_id,
        "data_snapshot": dataset_snapshot,
        "files": files,
        "transformation": {
            "method": "yeo-johnson",
            "fit_split": "desarrollo",
            "exclude_es_target": True,
            "lambda_by_level": lambda_by_level,
        },
        "model": model_config,
        "split": split_config,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": _package_version("numpy"),
            "pandas": _package_version("pandas"),
            "scikit-learn": _package_version("scikit-learn"),
            "torch": _package_version("torch"),
            "joblib": _package_version("joblib"),
        },
    }
    _write_manifest(run_dir, manifest)
    return manifest


def update_run_manifest(run_dir, section, values):
    manifest_path = Path(run_dir) / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    section_data = manifest.setdefault(section, {})
    for key, value in values.items():
        if isinstance(value, dict) and isinstance(section_data.get(key), dict):
            section_data[key].update(value)
        else:
            section_data[key] = value
    _write_manifest(run_dir, manifest)
    return manifest
