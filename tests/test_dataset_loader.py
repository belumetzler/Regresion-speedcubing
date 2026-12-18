import tempfile
import unittest
from pathlib import Path

import pandas as pd

from dataset_loader import build_processed_dataset, load_experiment_data


class DatasetLoaderTests(unittest.TestCase):
    def test_can_include_first_competition_without_changing_default_loading(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            results_path = root / "results.tsv"
            competitions_path = root / "competitions.tsv"
            master_path = root / "dataset_master.csv"

            results = []
            competitions = []
            for competition_number in range(10):
                competitions.append(
                    {
                        "id": f"competition-{competition_number}",
                        "year": 2020,
                        "month": 1,
                        "day": competition_number + 1,
                    }
                )
            for person_number, competition_count in enumerate(range(7, 11)):
                person_id = f"person-{person_number}"
                for competition_number in range(competition_count):
                    results.append(
                        {
                            "id": f"result-{person_number}-{competition_number}",
                            "person_id": person_id,
                            "competition_id": f"competition-{competition_number}",
                            "event_id": "333",
                            "round_type_id": "1",
                            "format_id": "a",
                            "average": 1000 + person_number * 100 + competition_number,
                        }
                    )
            results.append(
                {
                    "id": "ignored-result",
                    "person_id": "ignored-person",
                    "competition_id": "competition-0",
                    "event_id": "333bf",
                    "round_type_id": "final",
                    "format_id": "b",
                    "average": 1000,
                }
            )

            pd.DataFrame(results).to_csv(results_path, sep="\t", index=False)
            pd.DataFrame(competitions).to_csv(competitions_path, sep="\t", index=False)

            default_data = build_processed_dataset(results_path, competitions_path)
            complete_data = build_processed_dataset(
                results_path,
                competitions_path,
                include_first_competition=True,
            )

            default_counts = default_data.groupby("person_id").size()
            complete_counts = complete_data.groupby("person_id").size()
            for person_number, competition_count in enumerate(range(7, 11)):
                person_id = f"person-{person_number}"
                self.assertEqual(default_counts[person_id], competition_count - 1)
                self.assertEqual(complete_counts[person_id], competition_count)

            first_rows = complete_data[complete_data["t"] == 1]
            self.assertEqual(len(first_rows), 4)
            self.assertTrue(first_rows["diff"].isna().all())
            self.assertFalse(first_rows["es_target"].any())

            person_id = complete_data.loc[
                complete_data["nivel"] == "principiante", "person_id"
            ].iloc[0]
            person_rows = complete_data[complete_data["person_id"] == person_id]
            lista = f"train_{person_rows['nivel'].iloc[0]}"
            master = person_rows.iloc[1:][
                ["person_id", "competition_id", "result_id"]
            ].copy()
            master["ruta_fuente"] = "test"
            master["lista"] = lista
            master.to_csv(master_path, index=False)

            loaded = load_experiment_data(
                [lista],
                master_path=master_path,
                source_path=results_path,
                competitions_path=competitions_path,
                transform=False,
                include_first_competition=True,
                person_ids=[person_id],
            )
            loaded_without_filter = load_experiment_data(
                [lista],
                master_path=master_path,
                source_path=results_path,
                competitions_path=competitions_path,
                transform=False,
                include_first_competition=True,
            )
            self.assertEqual(len(loaded), len(person_rows))
            self.assertEqual(loaded["t"].min(), 1)
            self.assertTrue(loaded["lista"].eq(lista).all())
            pd.testing.assert_frame_equal(
                loaded,
                loaded_without_filter,
                check_dtype=False,
            )
            expected_person_rows = complete_data[
                complete_data["person_id"] == person_id
            ].copy()
            expected_person_rows["lista"] = lista
            expected_person_rows = expected_person_rows[loaded.columns].reset_index(
                drop=True
            )
            pd.testing.assert_frame_equal(
                loaded.reset_index(drop=True),
                expected_person_rows,
                check_dtype=False,
            )


if __name__ == "__main__":
    unittest.main()
