import re
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer


def _clean_feature_name(name: str) -> str:
    name = str(name)
    prefixes = (
        "remainder__",
        "passthrough__",
        "num__",
        "cat__",
        "cat_ohe__",
        "cat_le__",
        "ohe__",
        "le__",
    )
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if name.startswith(prefix):
                name = name[len(prefix):]
                changed = True

    name = name.replace("PaymentMethod_", "Payment: ")
    name = name.replace("InternetService_", "Internet: ")
    name = name.replace("Contract_", "Contract: ")
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    return name.strip()


def _get_transformed_feature_names(preprocessor, input_features, n_features: int):
    try:
        names = preprocessor.get_feature_names_out(input_features)
        return [_clean_feature_name(str(n)) for n in names]
    except Exception:
        pass

    current_features = list(input_features) if input_features is not None else None

    if isinstance(preprocessor, Pipeline):
        for _, step in preprocessor.steps:
            if hasattr(step, "get_feature_names_out"):
                try:
                    current_features = list(step.get_feature_names_out(current_features))
                except Exception:
                    try:
                        current_features = list(step.get_feature_names_out())
                    except Exception:
                        pass
        if current_features and len(current_features) == n_features:
            return [_clean_feature_name(str(n)) for n in current_features]

    if isinstance(preprocessor, ColumnTransformer):
        names = []
        for _, transformer, cols in preprocessor.transformers_:
            if transformer == "drop":
                continue
            col_list = (
                list(cols)
                if isinstance(cols, (list, tuple, pd.Index, np.ndarray))
                else [cols]
            )
            if transformer == "passthrough":
                names.extend(col_list)
            elif hasattr(transformer, "get_feature_names_out"):
                try:
                    out = transformer.get_feature_names_out(col_list)
                    names.extend(out)
                except Exception:
                    names.extend(col_list)
            else:
                names.extend(col_list)
        if len(names) == n_features:
            return [_clean_feature_name(str(n)) for n in names]

    return [f"Feature {i}" for i in range(n_features)]


@st.cache_resource
def get_cached_shap_explainer(_pipeline, bg_df):
    """
    1. Preprocesses the background dataset with the pipeline.
    2. Instantiates and caches the explainer on the final model only.
    """
    feature_cols = [c for c in bg_df.columns if c not in ["customerID", "Churn"]]
    bg_sample = bg_df[feature_cols].sample(min(30, len(bg_df)), random_state=42)

    X_bg_transformed = _pipeline[:-1].transform(bg_sample)
    if hasattr(X_bg_transformed, "toarray"):
        X_bg_transformed = X_bg_transformed.toarray()

    model = _pipeline[-1]

    def predict_proba_transformed(x):
        return model.predict_proba(x)[:, 1]

    return shap.KernelExplainer(predict_proba_transformed, X_bg_transformed)


def plot_local_shap(pipeline, input_data, bg_df):
    """
    Computes and renders the SHAP waterfall plot using SHAP's default light theme.
    """
    explainer = get_cached_shap_explainer(pipeline, bg_df)

    feature_cols = [c for c in input_data.columns if c in bg_df.columns]
    input_df = input_data[feature_cols]

    X_input_transformed = pipeline[:-1].transform(input_df)
    if hasattr(X_input_transformed, "toarray"):
        X_input_transformed = X_input_transformed.toarray()

    raw_shap_vals = explainer.shap_values(X_input_transformed, nsamples=100, l1_reg="auto")

    if isinstance(raw_shap_vals, list):
        shap_arr = np.asarray(raw_shap_vals[1] if len(raw_shap_vals) > 1 else raw_shap_vals[0])
    else:
        shap_arr = np.asarray(raw_shap_vals)

    if shap_arr.ndim == 3:
        shap_vals = shap_arr[0, :, 1] if shap_arr.shape[-1] > 1 else shap_arr[0, :, 0]
    elif shap_arr.ndim == 2:
        shap_vals = shap_arr[0]
    else:
        shap_vals = shap_arr.ravel()

    base_val = explainer.expected_value
    if isinstance(base_val, (list, np.ndarray)):
        base_val = float(np.asarray(base_val).ravel()[-1])
    else:
        base_val = float(base_val)

    feature_names = _get_transformed_feature_names(
        preprocessor=pipeline[:-1],
        input_features=feature_cols,
        n_features=X_input_transformed.shape[1],
    )

    explanation = shap.Explanation(
        values=shap_vals,
        base_values=base_val,
        data=X_input_transformed[0],
        feature_names=feature_names,
    )

    plt.close("all")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    shap.plots.waterfall(explanation, max_display=10, show=False)

    plt.tight_layout()
    return fig
