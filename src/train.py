import os
import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def load_data():
    """Load the Iris dataset from sklearn."""
    data = load_iris()
    X = data.data
    y = data.target
    feature_names = data.feature_names
    class_names = data.target_names
    return X, y, feature_names, class_names


def train_decision_tree(X, y, max_depth=3, criterion="gini"):
    """Train a Decision Tree classifier with given hyperparameters."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        random_state=42,
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"Decision Tree (criterion={criterion}, max_depth={max_depth})")
    print(f"Accuracy: {acc:.4f}")
    print("\nConfusion Matrix:\n", cm)
    print("\nClassification Report:\n", report)

    return model


def save_model(model, feature_names, class_names, model_path: str):
    """Save the trained model and metadata to disk."""
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    payload = {
        "model": model,
        "feature_names": feature_names,
        "class_names": class_names,
    }
    joblib.dump(payload, model_path)
    print(f"\nModel saved to: {model_path}")


def plot_decision_tree(model, feature_names, class_names):
    """Visualize the trained decision tree."""
    plt.figure(figsize=(14, 8))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
    )
    plt.title("Decision Tree - Iris Classifier")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(BASE_DIR, "models", "iris_decision_tree.pkl")

    X, y, feature_names, class_names = load_data()
    model = train_decision_tree(X, y, max_depth=3, criterion="gini")
    save_model(model, feature_names, class_names, model_path)
    plot_decision_tree(model, feature_names, class_names)
