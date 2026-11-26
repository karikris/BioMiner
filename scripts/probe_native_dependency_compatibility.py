"""Compare Pydantic, Parquet, and DuckDB contracts on synthetic fixtures."""

import argparse
import json
from pathlib import Path

import duckdb
import polars as pl
import pyarrow.parquet as pq
from pydantic import AnyUrl, BaseModel, ConfigDict, Field, ValidationError


class InputRecord(BaseModel):
    model_config = ConfigDict(extra="allow")
    note: str | None = Field(default="default", alias="label")
    count: int
    address: AnyUrl = AnyUrl("https://example.com/example")


def validation_snapshot():
    observations = {}
    for label, payload in (
        ("omitted", {"count": 2}),
        ("null", {"count": 2, "label": None}),
        ("alias_and_extra", {"count": 2, "label": "kept", "flag": True}),
        ("invalid_count", {"count": "unparseable"}),
        ("missing_required", {}),
        ("address", {"count": 2, "address": "https://example.com/record?q=1"}),
        ("invalid_address", {"count": 2, "address": "invalid"}),
    ):
        for mode, validate, value in (
            ("python", InputRecord.model_validate, payload),
            ("json", InputRecord.model_validate_json, json.dumps(payload)),
        ):
            try:
                record = validate(value)
            except ValidationError as error:
                result = {"errors": [(item["type"], item["loc"]) for item in error.errors()]}
            else:
                result = {"value": record.model_dump(mode="json"), "provided": sorted(record.model_fields_set)}
            observations[f"{label}:{mode}"] = result
    return observations


DUCKDB_CONFIG = {"autoload_known_extensions": "false", "autoinstall_known_extensions": "false"}


def write_fixture(directory):
    directory.mkdir()
    frame = pl.DataFrame(
        {"ordinal": [2, 1, 3], "label": [None, "a", ""], "value": [2.5, None, -1.0]},
        schema={"ordinal": pl.Int64, "label": pl.String, "value": pl.Float64},
    )
    parquet = directory / "fixture.parquet"
    frame.write_parquet(parquet, row_group_size=1)
    with duckdb.connect(str(directory / "fixture.duckdb"), config=DUCKDB_CONFIG) as db:
        db.execute("CREATE TABLE records AS SELECT * FROM read_parquet(?)", [str(parquet)])


def read_fixture(directory):
    parquet = directory / "fixture.parquet"
    frame = pl.scan_parquet(parquet).collect()
    explicit = pl.scan_parquet(parquet, storage_options=None).collect()
    assert explicit.equals(frame)
    with duckdb.connect(str(directory / "fixture.duckdb"), read_only=True, config=DUCKDB_CONFIG) as db:
        rows = db.execute("SELECT * FROM records ORDER BY ordinal").fetchall()
        columns = db.execute("DESCRIBE records").fetchall()
    with pq.ParquetFile(parquet) as arrow_file:
        batch_rows = [batch.num_rows for batch in arrow_file.iter_batches(batch_size=2)]
        row_groups = [arrow_file.metadata.row_group(i).num_rows for i in range(arrow_file.num_row_groups)]
    return {
        "batch_rows": batch_rows,
        "row_groups": row_groups,
        "schema": [(column, str(dtype)) for column, dtype in frame.schema.items()],
        "parquet_rows": frame.rows(),
        "numeric": frame.select(pl.col("value") + pl.col("ordinal")).rows(),
        "duckdb_rows": rows,
        "duckdb_schema": columns,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.write:
        write_fixture(args.fixture)
    print(json.dumps({
        "validation": validation_snapshot(),
        "storage": read_fixture(args.fixture),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
