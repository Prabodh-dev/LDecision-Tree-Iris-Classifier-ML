import os
import argparse
import numpy as np
import joblib


def load_model(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. Train it first using src/train.py."
        )
    payload = joblib.load(model_path)
    return payload["model"], payload["feature_names"], payload["class_names"]


def predict_class(model, class_names, features):
    """
    features: list or array of 4 floats
    """
    X = np.array(features, dtype=float).reshape(1, -1)
    pred_idx = model.predict(X)[0]
    pred_class = class_names[pred_idx]
    return pred_class


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict Iris flower species using a trained Decision Tree model."
    )
    parser.add_argument(
        "--features",
        nargs=4,
        type=float,
        required=True,
        metavar=("SEPAL_LEN", "SEPAL_WIDTH", "PETAL_LEN", "PETAL_WIDTH"),
        help="Four features: sepal_length sepal_width petal_length petal_width",
    )

    args = parser.parse_args()
    features = args.features

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(BASE_DIR, "models", "iris_decision_tree.pkl")

    model, feature_names, class_names = load_model(model_path)
    prediction = predict_class(model, class_names, features)

    print("\nInput features:")
    for name, value in zip(feature_names, features):
        print(f"  {name}: {value}")

    print(f"\nPredicted Iris species: {prediction}")
