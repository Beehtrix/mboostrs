"""Target-free audit with mboostrs and its onceover data-quality reports."""
from pathlib import Path
import json

import mboostrs as mb
import polars as pl

frame = pl.read_csv("predictors.csv")
result = mb.explore_table(frame, seed=17)
print(json.dumps({
    "dictionary": json.loads(Path("dictionary.json").read_text()),
    "group_codes": result["group_codes"],
    "time_indexes": result["time_indexes"],
    "replicated_pairs": [
        {"columns": row["columns"], "split_correlations": row["split_correlations"],
         "alternative_columns": [item["column"] for item in row["alternative_explanations"]]}
        for row in result["replicated_associations"]
    ],
    "held_out_column_skill": {row["column"]: row["skill"] for row in result["predictability"]},
    "onceover_data_quality_available": result["data_quality"] is not None,
}, indent=2))
