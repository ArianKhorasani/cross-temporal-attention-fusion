import argparse
from pathlib import Path
import pandas as pd

def inspect_segments(file_path: Path) -> None:
    df = pd.read_csv(file_path)
    print(f"Loaded {len(df)} windows from {file_path}")
    print(f"Number of participants: {df['participant'].nunique()}")
    print("Participants:", sorted(df['participant'].unique()))
    print("\nNumber of windows per participant:")
    print(df['participant'].value_counts().sort_index())
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nMissing values per column:")
    print(df.isnull().sum())
    print("\nLabel distribution (arousal,valence):")
    print(df[['arousal','valence']].value_counts().sort_index())
    print("\nFirst 5 rows:")
    print(df.head())

def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect K‑EmoCon processed segments")
    parser.add_argument("--segments_csv", type=str, required=True,
                        help="Path to the combined kemocon_segments.csv or a per‑participant segments file")
    args = parser.parse_args()
    inspect_segments(Path(args.segments_csv))

if __name__ == "__main__":
    main()