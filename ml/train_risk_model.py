import json
import logging

from ml.risk_model import (
    dataset_path_from_environment,
    get_model_bundle,
    model_path_from_environment,
)


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


def main():
    bundle = get_model_bundle()
    metadata = bundle["metadata"]
    print(json.dumps({
        "artifact": str(model_path_from_environment()),
        "dataset": str(dataset_path_from_environment()),
        "training_rows": metadata["training_rows"],
        "holdout_rows": metadata["holdout_rows"],
        "training_window": metadata["training_window"],
        "holdout_window": metadata["holdout_window"],
        "holdout_metrics": metadata["holdout_metrics"],
        "excluded_columns": metadata["excluded_columns"],
    }, indent=2))


if __name__ == "__main__":
    main()
