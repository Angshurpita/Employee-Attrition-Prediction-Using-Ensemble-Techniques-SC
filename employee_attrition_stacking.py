"""Employee Attrition Prediction Using Ensemble Techniques and Stacking Classifier."""

import os
import warnings
from typing import Any
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
# pyrefly: ignore[missing-import]
from xgboost import XGBClassifier

sns.set_theme(style="whitegrid", palette="Set2")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_PATH = os.path.join(BASE_DIR, "employee_attrition.csv")
DEFAULT_PLOTS_DIR = os.path.join(BASE_DIR, "plots")


def load_data(path: str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the employee attrition dataset."""
    df = pd.read_csv(path)
    print(f"Dataset shape: {df.shape}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print("\nTarget distribution:")
    print(df["Attrition"].value_counts())
    print("\nTarget proportions:")
    print(df["Attrition"].value_counts(normalize=True).round(4))
    return df


def run_eda(df: pd.DataFrame, output_dir: str = DEFAULT_PLOTS_DIR) -> None:
    """Inspect static identifiers and generate EDA plots."""
    os.makedirs(output_dir, exist_ok=True)
    static_cols = ["EmployeeCount", "EmployeeNumber", "StandardHours", "Over18"]
    print("\nStatic / identifier column unique counts:")
    for col in static_cols:
        print(f"  {col}: {df[col].nunique()} unique value(s)")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    sns.countplot(data=df, x="Attrition", ax=axes[0, 0])
    axes[0, 0].set_title("Attrition Class Distribution")

    sns.countplot(data=df, x="OverTime", hue="Attrition", ax=axes[0, 1])
    axes[0, 1].set_title("Attrition by OverTime")

    sns.boxplot(data=df, x="Attrition", y="MonthlyIncome", ax=axes[1, 0])
    axes[1, 0].set_title("Monthly Income vs Attrition")

    sns.histplot(data=df, x="Age", hue="Attrition", kde=True, bins=20, ax=axes[1, 1])
    axes[1, 1].set_title("Age Distribution by Attrition")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "eda_overview.png"), dpi=150)
    plt.close(fig)


def build_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    """Create a ColumnTransformer for numeric scaling and categorical encoding."""
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = X.select_dtypes(exclude=["object", "category"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore"),
                categorical_cols,
            ),
        ]
    )
    return preprocessor, numeric_cols, categorical_cols


def build_models(
    scale_pos_weight: float = 1.0, random_state: int = 42
) -> dict[str, Any]:
    """Instantiate benchmark ensemble classifiers and the Stacking Classifier."""
    gb = GradientBoostingClassifier(
        n_estimators=150, learning_rate=0.05, max_depth=3, random_state=random_state
    )
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    ada = AdaBoostClassifier(
        n_estimators=150, learning_rate=0.5, random_state=random_state
    )
    xgb = XGBClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )

    stacking = StackingClassifier(
        estimators=[
            ("gb", clone(gb)),
            ("rf", clone(rf)),
            ("ada", clone(ada)),
            ("xgb", clone(xgb)),
        ],
        final_estimator=LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=random_state
        ),
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state),
        stack_method="predict_proba",
        n_jobs=-1,
    )

    return {
        "Gradient Boosting": gb,
        "Random Forest": rf,
        "AdaBoost": ada,
        "XGBoost": xgb,
        "Stacking Classifier": stacking,
    }


def evaluate_models(
    models: dict[str, Any],
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dir: str = DEFAULT_PLOTS_DIR,
) -> pd.DataFrame:
    """Train all models inside a preprocessing pipeline and benchmark on test data."""
    os.makedirs(output_dir, exist_ok=True)
    results = []
    fitted_pipelines = {}
    roc_data = {}

    for name, clf in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        results.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred, zero_division=0),
                "F1-Score": f1_score(y_test, y_pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, y_prob),
            }
        )
        fitted_pipelines[name] = pipe
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, roc_auc_score(y_test, y_prob))

    results_df = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False)
    print("\n=== Model Performance Benchmark (Test Set) ===")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    stack_pipe = fitted_pipelines["Stacking Classifier"]
    stack_pred = stack_pipe.predict(X_test)
    print("\n=== Stacking Classifier Classification Report ===")
    print(classification_report(y_test, stack_pred, target_names=["No (0)", "Yes (1)"]))

    # Plot 1: Benchmark bar chart
    melted = results_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=melted, x="Metric", y="Score", hue="Model", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title("Ensemble & Stacking Classifier Performance Comparison")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "model_comparison.png"), dpi=150)
    plt.close(fig)

    # Plot 2: ROC Curves
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, (fpr, tpr, auc_val) in roc_data.items():
        lw = 2.5 if name == "Stacking Classifier" else 1.5
        ax.plot(fpr, tpr, linewidth=lw, label=f"{name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Employee Attrition Prediction")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "roc_curves.png"), dpi=150)
    plt.close(fig)

    # Plot 3: Stacking Confusion Matrix & Gradient Boosting Feature Importance
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    cm = confusion_matrix(y_test, stack_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred No", "Pred Yes"],
        yticklabels=["Actual No", "Actual Yes"],
        ax=axes[0],
    )
    axes[0].set_title("Stacking Classifier — Confusion Matrix")

    gb_pipe = fitted_pipelines["Gradient Boosting"]
    feature_names = gb_pipe.named_steps["preprocessor"].get_feature_names_out()
    importances = gb_pipe.named_steps["classifier"].feature_importances_
    fi_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(15)
    )
    fi_df["Feature"] = fi_df["Feature"].str.replace("^(num|cat)__", "", regex=True)
    sns.barplot(data=fi_df, x="Importance", y="Feature", ax=axes[1])
    axes[1].set_title("Top 15 Feature Importances (Gradient Boosting)")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "stacking_evaluation.png"), dpi=150)
    plt.close(fig)

    return results_df


def main() -> None:
    df = load_data(DEFAULT_DATA_PATH)
    run_eda(df, output_dir=DEFAULT_PLOTS_DIR)

    drop_cols = ["EmployeeCount", "EmployeeNumber", "StandardHours", "Over18"]
    df_clean = df.drop(columns=drop_cols)

    X = df_clean.drop(columns=["Attrition"])
    y = df_clean["Attrition"].map({"Yes": 1, "No": 0})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")

    preprocessor, num_cols, cat_cols = build_preprocessor(X_train)
    print(f"Numeric features ({len(num_cols)}), Categorical features ({len(cat_cols)})")

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count

    models = build_models(scale_pos_weight=scale_pos_weight, random_state=42)
    evaluate_models(
        models,
        preprocessor,
        X_train,
        X_test,
        y_train,
        y_test,
        output_dir=DEFAULT_PLOTS_DIR,
    )


if __name__ == "__main__":
    main()
