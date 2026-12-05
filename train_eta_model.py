from __future__ import annotations

import argparse
import json
from pathlib import Path

from eta_model import DEFAULT_DATASET_PATH, DEFAULT_MODEL_PATH, train_eta_model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train an ambulance arrival-time regression model from trip records."
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    metrics = train_eta_model(args.csv, args.model)
    print(json.dumps(metrics, indent=2))
    print("Saved ETA model to {}".format(args.model))


if __name__ == "__main__":
    main()
