# Decision Tree Classifier – Iris Dataset 🌳

A simple, clean Machine Learning project that uses a **Decision Tree classifier** to predict Iris flower species based on sepal and petal measurements.

This project is part of my **AI/ML learning-by-doing roadmap** and demonstrates:

- Supervised Learning → Classification
- Decision Trees (gini impurity)
- Train/test split
- Model evaluation (accuracy, confusion matrix, classification report)
- Saving & loading models
- A small CLI prediction tool

---

## 🧠 Problem Statement

Given 4 features of an Iris flower:

- Sepal length
- Sepal width
- Petal length
- Petal width

Predict its species:

- setosa
- versicolor
- virginica

---

## 📂 Project Structure

```text
decision-tree-iris-classifier/
├─ models/
│  └─ iris_decision_tree.pkl      # saved after training
├─ src/
│  ├─ train.py                    # train & evaluate model
│  └─ predict.py                  # CLI prediction script
├─ .gitignore
├─ README.md
└─ requirements.txt
```
