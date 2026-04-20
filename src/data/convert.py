"""
Convert Tennessee Eastman .RData files to Parquet.

The raw files contain R data.frames. We convert them to Parquet
(columnar, compressed, fast to load) for training.

Each resulting frame has columns:
    faultNumber   - int, 0 = fault-free, 1..20 = fault type
    simulationRun - int, which simulation run this sample is from
    sample        - int, timestep within the run
    xmeas_1 .. xmeas_41  - measured variables (41)
    xmv_1   .. xmv_11    - manipulated variables (11)
Total: 3 metadata columns + 52 sensor columns.

Usage:
    python -m src.data.convert
    python -m src.data.convert --input-dir data/raw --output-dir data/processed
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import pyreadr
from tqdm import tqdm


FILES = [
    "TEP_FaultFree_Training.RData",
    "TEP_FaultFree_Testing.RData",
    "TEP_Faulty_Training.RData",
    "TEP_Faulty_Testing.RData",
]


def convert_one(rdata_path: Path, out_path: Path) -> int:
    """Convert a single .RData to Parquet. Returns row count."""
    # pyreadr returns an OrderedDict of {name: DataFrame}; TEP files have one frame each
    result = pyreadr.read_r(str(rdata_path))
    if not result:
        raise ValueError(f"No data frames found in {rdata_path}")

    df: pd.DataFrame = next(iter(result.values()))

    # Ensure integer types on metadata columns (R sometimes stores them as floats)
    for col in ("faultNumber", "simulationRun", "sample"):
        if col in df.columns:
            df[col] = df[col].astype("int32")

    # Sensor columns -> float32 to halve memory vs float64
    sensor_cols = [c for c in df.columns if c.startswith(("xmeas_", "xmv_"))]
    for col in sensor_cols:
        df[col] = df[col].astype("float32")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, compression="snappy", index=False)
    return len(df)


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert TEP .RData to Parquet")
    parser.add_argument("--input-dir",  type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Converting .RData -> .parquet\n  src: {args.input_dir}\n  dst: {args.output_dir}\n")

    total_rows = 0
    for fname in tqdm(FILES, desc="Converting", ncols=80):
        rdata = args.input_dir / fname
        parquet = args.output_dir / fname.replace(".RData", ".parquet")

        if not rdata.exists():
            tqdm.write(f"  [skip] {fname} not found in input dir")
            continue
        if parquet.exists() and args.skip_existing:
            tqdm.write(f"  [skip] {parquet.name} already exists")
            continue

        rows = convert_one(rdata, parquet)
        total_rows += rows
        tqdm.write(f"  [ok]   {parquet.name}  ({rows:,} rows)")

    print(f"\nTotal rows converted: {total_rows:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
