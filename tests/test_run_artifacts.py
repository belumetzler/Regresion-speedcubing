import json
import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import PowerTransformer

from run_artifacts import create_run_manifest, update_run_manifest


class RunArtifactsTests(unittest.TestCase):
    def test_manifest_versions_files_and_reuses_identical_data_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dataset_master = root / "dataset_master.csv"
            dataset_master.write_text("person_id,lista\na,train\n", encoding="utf-8")
            transformers_path = root / "transformers.pkl"

            transformers = {}
            for level in ("principiante", "intermedio", "avanzado"):
                transformer = PowerTransformer(method="yeo-johnson")
                transformer.fit(pd.DataFrame({"diff": [-3.0, -1.0, 0.0, 2.0, 5.0]}))
                transformers[level] = transformer
            joblib.dump(transformers, transformers_path)

            dataframes = {
                "train": pd.DataFrame(
                    {
                        "person_id": ["a", "b"],
                        "nivel": pd.Categorical(["principiante", "avanzado"]),
                        "diff_transformado": [0.1, -0.2],
                    }
                ),
                "desarrollo": pd.DataFrame(
                    {
                        "person_id": ["c"],
                        "nivel": pd.Categorical(["intermedio"]),
                        "diff_transformado": [0.3],
                    }
                ),
            }
            model_config = {"algorithm": "ARMA", "max_order": 20}
            split_config = {"split_random_state": 2026}
            results_root = root / "resultados"

            first_run = results_root / "run_first"
            first_manifest = create_run_manifest(
                first_run,
                "run_first",
                dataframes,
                dataset_master,
                transformers_path,
                model_config,
                split_config,
            )
            update_run_manifest(
                first_run,
                "model",
                {"selected_orders": {"pooled": {"principiante": {"p": 2, "q": 1}}}},
            )

            saved_manifest = json.loads(
                (first_run / "dataset_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                set(saved_manifest["transformation"]["lambda_by_level"]),
                {"principiante", "intermedio", "avanzado"},
            )
            self.assertEqual(
                saved_manifest["model"]["selected_orders"]["pooled"]["principiante"],
                {"p": 2, "q": 1},
            )
            for artifact in saved_manifest["files"].values():
                self.assertTrue((first_run / artifact["path"]).is_file())

            snapshot_path = first_run / saved_manifest["data_snapshot"]["path"]
            restored_dataframes = joblib.load(snapshot_path)
            for name, dataframe in dataframes.items():
                pd.testing.assert_frame_equal(restored_dataframes[name], dataframe)

            second_run = results_root / "run_second"
            second_manifest = create_run_manifest(
                second_run,
                "run_second",
                dataframes,
                dataset_master,
                transformers_path,
                model_config,
                split_config,
            )
            self.assertEqual(first_manifest["dataset_id"], second_manifest["dataset_id"])
            self.assertEqual(
                first_manifest["data_snapshot"]["path"],
                second_manifest["data_snapshot"]["path"],
            )
            self.assertEqual(
                len(list((results_root / "datasets").glob("model_data_*.joblib"))),
                1,
            )
            self.assertEqual(
                len(list((results_root / "artifacts").glob("dataset_master_*.csv"))),
                1,
            )

            dataset_master.write_text(
                "person_id,lista\na,train\nb,desarrollo\n",
                encoding="utf-8",
            )
            third_manifest = create_run_manifest(
                results_root / "run_third",
                "run_third",
                dataframes,
                dataset_master,
                transformers_path,
                model_config,
                split_config,
            )
            self.assertNotEqual(
                first_manifest["files"]["dataset_master"]["path"],
                third_manifest["files"]["dataset_master"]["path"],
            )
            self.assertEqual(
                len(list((results_root / "artifacts").glob("dataset_master_*.csv"))),
                2,
            )


if __name__ == "__main__":
    unittest.main()
