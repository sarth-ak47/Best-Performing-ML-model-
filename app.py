import pathlib
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st
from matplotlib import pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_FILE = "Dehli rain prediction day wise.xls"  # actually a CSV with .xls extension


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    """Load the dataset and do minimal cleaning."""
    df = pd.read_csv(path, encoding="utf-8")

    # Basic type casting
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y", errors="coerce")
    df["Has_rained"] = df["Has_rained"].str.strip().str.upper()
    df["Has_rained_flag"] = (df["Has_rained"] == "YES").astype(int)

    # Ensure numeric columns are numeric
    numeric_cols = ["Rain", "Temp Max", "Temp Min", "Temp_diff", "Month", "Year", "Day", "Week"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna().reset_index(drop=True)
    return df


def get_feature_sets(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Create feature/target for regression and classification."""
    # Common feature set
    feature_cols = ["Temp Max", "Temp Min", "Temp_diff", "Month", "Year", "Day", "Week"]
    X = df[feature_cols]

    # Targets
    y_reg = df["Rain"]
    y_clf = df["Has_rained_flag"]
    return X, y_reg, X, y_clf


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    numeric_transformer = Pipeline(steps=[("scaler", StandardScaler())])
    categorical_transformer = Pipeline(steps=[("encoder", OneHotEncoder(handle_unknown="ignore"))])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    return preprocessor


def regression_models() -> Dict[str, object]:
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, random_state=42, max_depth=None
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=42),
    }


def classification_models() -> Dict[str, object]:
    return {
        "Logistic Regression": LogisticRegression(max_iter=500),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight="balanced"
        ),
        "KNN Classifier": KNeighborsClassifier(n_neighbors=7),
    }


def evaluate_regression(
    name: str,
    model: object,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    preprocessor: ColumnTransformer,
) -> Dict:
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    return {
        "name": name,
        "model": pipe,
        "y_true": y_test,
        "y_pred": preds,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
    }


def evaluate_classification(
    name: str,
    model: object,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    preprocessor: ColumnTransformer,
) -> Dict:
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    # Some models may not have predict_proba; use decision function fallback
    y_proba = None
    if hasattr(pipe, "predict_proba"):
        y_proba = pipe.predict_proba(X_test)[:, 1]
    elif hasattr(pipe, "decision_function"):
        scores = pipe.decision_function(X_test)
        # scale to 0-1
        y_proba = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, zero_division=0)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else np.nan

    return {
        "name": name,
        "model": pipe,
        "y_true": y_test,
        "y_pred": preds,
        "y_proba": y_proba,
        "Accuracy": acc,
        "F1": f1,
        "Precision": prec,
        "Recall": rec,
        "ROC-AUC": auc,
        "ConfusionMatrix": confusion_matrix(y_test, preds),
    }


def plot_regression_results(results: List[Dict]):
    st.subheader("📊 Regression Metrics Comparison")

    metrics_df = pd.DataFrame(
        [
            {
                "Model": r["name"],
                "MSE": r["MSE"],
                "RMSE": r["RMSE"],
                "MAE": r["MAE"],
                "R2": r["R2"],
            }
            for r in results
        ]
    )

    # Colorful bar chart for each metric
    for metric in ["R2", "RMSE", "MAE", "MSE"]:
        fig = px.bar(
            metrics_df,
            x="Model",
            y=metric,
            color="Model",
            text_auto=".3f",
            title=f"{metric} by Model",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("📈 Predicted vs Actual (Best Model by R²)")
    best = max(results, key=lambda r: r["R2"])
    fig_scatter = px.scatter(
        x=best["y_true"],
        y=best["y_pred"],
        labels={"x": "Actual Rain (mm)", "y": "Predicted Rain (mm)"},
        title=f"Predicted vs Actual Rain — {best['name']}",
        color=best["y_true"],
        color_continuous_scale="Blues",
    )
    fig_scatter.add_trace(
        go.Scatter(
            x=best["y_true"],
            y=best["y_true"],
            mode="lines",
            name="Ideal",
            line=dict(color="red", dash="dash"),
        )
    )
    st.plotly_chart(fig_scatter, use_container_width=True)


def plot_classification_results(results: List[Dict]):
    st.subheader("📊 Classification Metrics Comparison")

    metrics_df = pd.DataFrame(
        [
            {
                "Model": r["name"],
                "Accuracy": r["Accuracy"],
                "F1": r["F1"],
                "Precision": r["Precision"],
                "Recall": r["Recall"],
                "ROC-AUC": r["ROC-AUC"],
            }
            for r in results
        ]
    )

    for metric in ["Accuracy", "F1", "Precision", "Recall", "ROC-AUC"]:
        fig = px.bar(
            metrics_df,
            x="Model",
            y=metric,
            color="Model",
            text_auto=".3f",
            title=f"{metric} by Model",
        )
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)

    # Confusion matrices as heatmaps
    st.subheader("🧮 Confusion Matrices")
    cols = st.columns(len(results))
    for col, r in zip(cols, results):
        with col:
            cm = r["ConfusionMatrix"]
            fig, ax = plt.subplots()
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                xticklabels=["No Rain", "Rain"],
                yticklabels=["No Rain", "Rain"],
                ax=ax,
            )
            ax.set_title(r["name"])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            st.pyplot(fig)

    # ROC curves
    st.subheader("📉 ROC Curves")
    roc_fig = go.Figure()
    for r in results:
        if r["y_proba"] is None or np.isnan(r["ROC-AUC"]):
            continue
        fpr, tpr, _ = roc_curve(r["y_true"], r["y_proba"])
        roc_fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{r['name']} (AUC={r['ROC-AUC']:.3f})",
            )
        )
    roc_fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random",
            line=dict(color="black", dash="dash"),
        )
    )
    roc_fig.update_layout(
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        yaxis=dict(scaleanchor=None, scaleratio=1),
    )
    st.plotly_chart(roc_fig, use_container_width=True)


def eda_section(df: pd.DataFrame):
    st.header("1️⃣ Exploratory Data Analysis")

    st.write("Sample of the dataset:")
    st.dataframe(df.head(20))

    st.write("Basic statistics:")
    st.dataframe(df.describe().T)

    # Rain distribution
    fig_rain = px.histogram(
        df,
        x="Rain",
        nbins=50,
        color_discrete_sequence=["#1f77b4"],
        title="Distribution of Daily Rain (mm)",
    )
    st.plotly_chart(fig_rain, use_container_width=True)

    # Has_rained by month
    fig_month = px.histogram(
        df,
        x="month_name",
        color="Has_rained",
        barmode="group",
        title="Rainy vs Non-rainy Days by Month",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    st.plotly_chart(fig_month, use_container_width=True)

    # Correlation heatmap
    st.subheader("Correlation Heatmap (Numeric Features)")
    corr = df[
        ["Rain", "Temp Max", "Temp Min", "Temp_diff", "Month", "Year", "Day", "Week"]
    ].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="YlGnBu", ax=ax)
    st.pyplot(fig)


def modeling_section(df: pd.DataFrame):
    st.header("2️⃣ Model Selection & Training")

    X_reg, y_reg, X_clf, y_clf = get_feature_sets(df)

    test_size = st.sidebar.slider("Test size (for train/test split)", 0.1, 0.4, 0.2, 0.05)
    random_state = st.sidebar.slider("Random state", 1, 100, 42, 1)

    # Regression split
    Xr_train, Xr_test, yr_train, yr_test = train_test_split(
        X_reg, y_reg, test_size=test_size, random_state=random_state
    )
    # Classification split
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        X_clf, y_clf, test_size=test_size, random_state=random_state, stratify=y_clf
    )

    st.subheader("Regression Models (Supervised)")
    st.markdown("- Linear Regression\n- Random Forest Regressor\n- Gradient Boosting Regressor")

    preprocessor_reg = build_preprocessor(X_reg)
    reg_results: List[Dict] = []
    for name, model in regression_models().items():
        with st.spinner(f"Training {name}..."):
            reg_results.append(
                evaluate_regression(
                    name, model, Xr_train, Xr_test, yr_train, yr_test, preprocessor_reg
                )
            )

    plot_regression_results(reg_results)

    st.subheader("Classification Models (Supervised)")
    st.markdown("- Logistic Regression\n- Random Forest Classifier\n- K-Nearest Neighbours Classifier")

    preprocessor_clf = build_preprocessor(X_clf)
    clf_results: List[Dict] = []
    for name, model in classification_models().items():
        with st.spinner(f"Training {name}..."):
            clf_results.append(
                evaluate_classification(
                    name, model, Xc_train, Xc_test, yc_train, yc_test, preprocessor_clf
                )
            )

    plot_classification_results(clf_results)

    return reg_results, clf_results


def conclusion_section(reg_results: List[Dict], clf_results: List[Dict]):
    st.header("3️⃣ Comparison & Conclusion")

    if not reg_results or not clf_results:
        st.info("Train the models in the previous section to see conclusions.")
        return

    best_reg = max(reg_results, key=lambda r: r["R2"])
    best_clf = max(clf_results, key=lambda r: r["F1"])

    st.subheader("Best Performing Models")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"**Best Regression Model (by R²):** `{best_reg['name']}`  \n"
            f"- R²: **{best_reg['R2']:.3f}**  \n"
            f"- RMSE: **{best_reg['RMSE']:.3f}**  \n"
            f"- MAE: **{best_reg['MAE']:.3f}**"
        )
    with c2:
        st.markdown(
            f"**Best Classification Model (by F1-score):** `{best_clf['name']}`  \n"
            f"- Accuracy: **{best_clf['Accuracy']:.3f}**  \n"
            f"- F1-score: **{best_clf['F1']:.3f}**  \n"
            f"- Precision: **{best_clf['Precision']:.3f}**  \n"
            f"- Recall: **{best_clf['Recall']:.3f}**"
        )

    st.subheader("Interpretation")
    st.markdown(
        """
        - **Regression task (predicting amount of rain in mm)**: We compare models using R² (goodness of fit), RMSE, MAE and MSE.  
        - **Classification task (predicting whether it rained or not)**: We compare models using Accuracy, F1, Precision, Recall and ROC‑AUC.  
        - The highlighted models above are those that give the **best overall balance of performance metrics** on the held‑out test set.
        """
    )


def main():
    st.set_page_config(
        page_title="Delhi Daily Rain Prediction — Model Comparison",
        layout="wide",
        page_icon="🌧️",
    )
    st.title("Delhi Rain Prediction — Supervised ML Model Comparison")
    st.markdown(
        """
        This app applies **multiple supervised learning models** on the Delhi day‑wise rain dataset and
        compares them using a rich set of metrics and colourful visualizations.

        **Structure:**
        1. Exploratory Data Analysis  
        2. Model Selection & Training (3 regression + 3 classification models)  
        3. Comparison & Conclusion
        """
    )

    data_path = pathlib.Path(DATA_FILE)
    if not data_path.exists():
        st.error(f"Data file `{DATA_FILE}` not found in the working directory.")
        return

    df = load_data(str(data_path))

    # Sidebar controls
    st.sidebar.title("Controls")
    section = st.sidebar.radio(
        "Go to section:",
        ["1. EDA", "2. Modeling", "3. Conclusion"],
    )

    reg_results: List[Dict] = []
    clf_results: List[Dict] = []

    if section == "1. EDA":
        eda_section(df)
    elif section == "2. Modeling":
        reg_results, clf_results = modeling_section(df)
    elif section == "3. Conclusion":
        st.info(
            "For most accurate conclusions, first run the modeling section so the app can "
            "compute metrics on the latest train/test split."
        )
        # Still run with default split to have something to show
        X_reg, y_reg, X_clf, y_clf = get_feature_sets(df)
        Xr_train, Xr_test, yr_train, yr_test = train_test_split(
            X_reg, y_reg, test_size=0.2, random_state=42
        )
        Xc_train, Xc_test, yc_train, yc_test = train_test_split(
            X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf
        )
        preprocessor_reg = build_preprocessor(X_reg)
        preprocessor_clf = build_preprocessor(X_clf)
        reg_results = [
            evaluate_regression(
                name, model, Xr_train, Xr_test, yr_train, yr_test, preprocessor_reg
            )
            for name, model in regression_models().items()
        ]
        clf_results = [
            evaluate_classification(
                name, model, Xc_train, Xc_test, yc_train, yc_test, preprocessor_clf
            )
            for name, model in classification_models().items()
        ]
        conclusion_section(reg_results, clf_results)

    st.sidebar.markdown("---")
    st.sidebar.markdown("Made with ❤️ for ML course project comparison.")


if __name__ == "__main__":
    main()


