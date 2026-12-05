from __future__ import annotations

import argparse
import json
from pathlib import Path

from ambulance_model import DEFAULT_DATASET_DIR, DEFAULT_MODEL_PATH, train_model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train an ambulance-vs-non-ambulance image classifier."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    metrics = train_model(args.dataset, args.model)
    print(json.dumps(metrics, indent=2))
    print("Saved model to {}".format(args.model))


if __name__ == "__main__":
    main()
