"""Glimpse — Streamlit dashboard for explainable IEM detection."""
from __future__ import annotations

import json
import sys
from pathlib import Path

# اضافه کردن src به sys.path برای Streamlit Cloud
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
from xgboost import XGBClassifier

from glimpse.db import init_db, log_prediction, get_history

MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
XGB_JSON_PATH = MODELS_DIR / "model.json"
FEATURES_PATH = MODELS_DIR / "features.json"
METRICS_PATH = MODELS_DIR / "metrics.json"

st.set_page_config(page_title="Glimpse", page_icon="🧬", layout="wide")


@st.cache_resource
def load_model():
    """بارگذاری مدل با سازگاری بین نسخه‌های XGBoost."""
    if not MODEL_PATH.exists():
        return None, None

    pipeline = joblib.load(MODEL_PATH)

    if XGB_JSON_PATH.exists():
        clf = XGBClassifier()
        clf.load_model(str(XGB_JSON_PATH))
        pipeline.named_steps["clf"] = clf

    features = json.loads(FEATURES_PATH.read_text()) if FEATURES_PATH.exists() else []
    return pipeline, features


@st.cache_data
def load_metrics():
    if not METRICS_PATH.exists():
        return {}
    return json.loads(METRICS_PATH.read_text())


def build_input_vector(
    user_values: dict[str, float], features: list[str]
) -> tuple[np.ndarray, list[str]]:
    """
    ساخت بردار ورودی از دیکشنری {نام_متابولیت: مقدار}.
    اگر نامی با ویژگی‌های مدل نخواند، آن را نادیده می‌گیرد.
    مقادیر گزارش‌نشده با NaN نگه داشته می‌شوند و در Pipeline آموزش‌دیده impute می‌شوند.
    """
    unknown = [k for k in user_values if k not in features]
    known = [k for k in user_values if k in features]

    if not known:
        raise ValueError(
            "هیچ‌کدام از نام‌های وارد شده با ویژگی‌های مدل مطابقت ندارد. "
            f"مثلاً یکی از این نام‌ها را امتحان کن: {features[:5]}"
        )

    # Unreported measurements remain missing; the fitted pipeline imputes them.
    # A missing assay is not equivalent to a measured zero.
    vec = np.full(len(features), np.nan, dtype=float)
    idx = {name: i for i, name in enumerate(features)}
    for k in known:
        vec[idx[k]] = user_values[k]
    if np.isinf(vec).any():
        raise ValueError("مقادیر بی‌نهایت مجاز نیستند.")
    return vec.reshape(1, -1), unknown


def main():
    init_db()

    st.title("🧬 Glimpse")
    st.caption("Explainable early detection of rare metabolic diseases from LC-HR-MS spectra")

    model, features = load_model()
    metrics = load_metrics()

    st.warning(
        "Glimpse is a research decision-support prototype, not a diagnostic device. "
        "Predictions require review by qualified laboratory and clinical professionals."
    )
    if not metrics.get("patient_level_split", False):
        st.error(
            "اعتبارسنجی مدل ذخیره‌شده هنوز patient-level نیست. "
            "عدد AUC فعلی صرفاً نتیجه تاریخی تقسیم نمونه‌ای است و برای ادعای عملکرد بالینی معتبر نیست."
        )

    if model is None or not features:
        st.error("مدل یافت نشد. ابتدا `python -m glimpse.cli train` را اجرا کنید.")
        st.stop()

    # کارت‌های بالای صفحه
    col1, col2, col3 = st.columns(3)
    col1.metric(
        "Patient-grouped AUC" if metrics.get("patient_level_split", False) else "Legacy AUC (unvalidated)",
        f"{metrics.get('auc_mean', 0):.3f}",
    )
    col2.metric(
        "Fold AUC range" if metrics.get("auc_fold_range") else "Legacy range (not CI)",
        f"[{metrics.get('auc_fold_range', metrics.get('auc_ci95', [0, 0]))[0]:.3f}, "
        f"{metrics.get('auc_fold_range', metrics.get('auc_ci95', [0, 0]))[1]:.3f}]",
    )
    col3.metric("Features", metrics.get("n_features", len(features)))

    st.divider()

    tab1, tab2 = st.tabs(["🔬 Predict Sample", "📜 Prediction History"])

    with tab1:
        st.subheader("ورود داده نمونه")
        st.caption(
            "می‌توانی نام متابولیت و مقدار آن را وارد کنی. "
            "مثلاً: `leucine=3.5, isoleucine=2.1`"
        )

        text = st.text_area(
            "مقادیر به شکل name=value (با کاما جدا شوند):",
            height=120,
            placeholder="leucine=3.5, isoleucine=2.1, valine=1.8",
        )

        st.caption(
            "برای ورود عملی، یک فایل CSV تک‌ردیفی با نام ستون‌های منطبق بر ویژگی‌های مدل بارگذاری کنید. "
            "شناسه مستقیم بیمار یا اطلاعات هویتی را در فایل قرار ندهید."
        )
        uploaded_csv = st.file_uploader("بارگذاری CSV یک نمونه", type=["csv"])
        user_values = {}
        if uploaded_csv is not None:
            try:
                uploaded_frame = pd.read_csv(uploaded_csv)
                if len(uploaded_frame) != 1:
                    raise ValueError("فایل باید دقیقاً یک ردیف نمونه داشته باشد.")
                row = uploaded_frame.iloc[0]
                user_values = {
                    str(column): float(value)
                    for column, value in row.items()
                    if pd.notna(value) and str(column) not in {"sample_id", "patient_id", "filename", "label"}
                }
                if not user_values:
                    raise ValueError("هیچ ستون قابل تطبیقی با فهرست ویژگی‌های مدل پیدا نشد.")
            except (ValueError, TypeError) as e:
                st.error(f"خطا در فایل CSV: {e}")
                user_values = {}
        elif text.strip():
            try:
                for pair in text.replace("\n", ",").split(","):
                    pair = pair.strip()
                    if not pair:
                        continue
                    if "=" not in pair:
                        raise ValueError(f"جفت نامعتبر: '{pair}'. باید name=value باشد.")
                    name, val = pair.split("=", 1)
                    user_values[name.strip()] = float(val.strip())
            except ValueError as e:
                st.error(str(e))
                user_values = {}

        if user_values:
            try:
                input_vector, unknown = build_input_vector(user_values, features)
                if unknown:
                    st.warning(
                        f"این نام‌ها با مدل مطابقت نداشتند و نادیده گرفته شدند: {unknown[:5]}"
                    )

                coverage = float(np.isfinite(input_vector).mean())
                st.success(
                    f"مقادیر شناخته‌شده: {len(user_values) - len(unknown)} از {len(features)} "
                    f"ویژگی مدل | پوشش: {coverage:.1%}"
                )
                if coverage < 0.80:
                    st.warning(
                        "پوشش داده کمتر از ۸۰٪ است؛ برای جلوگیری از برآورد ناپایدار، "
                        "پیش‌بینی انجام نمی‌شود. فایل کامل‌تر خروجی آزمایشگاه را وارد کنید."
                    )

                if st.button("پیش‌بینی", type="primary", disabled=coverage < 0.80):
                    proba = model.predict_proba(input_vector)[:, 1][0]
                    st.metric("امتیاز ریسک پژوهشی (نه احتمال تشخیص)", f"{proba:.3f}")
                    log_prediction(risk_score=float(proba))

                    # SHAP برای توضیح
                    st.subheader("🔍 چرا مدل این‌طور تصمیم گرفت؟")
                    with st.spinner("محاسبه SHAP..."):
                        # XGBoost داخل Pipeline آموزش دیده، ولی SHAP را روی
                        # imputer+scaler+clf می‌زنیم تا مقادیر نهایی را ببینیم.
                        X_scaled = model[:-1].transform(input_vector)
                        explainer = shap.TreeExplainer(model.named_steps["clf"])
                        shap_vals = explainer.shap_values(X_scaled)[0]

                    # مهم‌ترین ویژگی‌ها بر اساس |SHAP|
                    order = np.argsort(np.abs(shap_vals))[::-1][:10]
                    rows = []
                    for i in order:
                        rows.append(
                            {
                                "متابولیت": features[i],
                                "مقدار ورودی": float(input_vector[0, i]),
                                "SHAP (تأثیر)": float(shap_vals[i]),
                            }
                        )
                    st.dataframe(pd.DataFrame(rows), use_container_width=True)

            except ValueError as e:
                st.error(str(e))

    with tab2:
        st.subheader("تاریخچه پیش‌بینی‌ها")
        history = get_history()
        if history:
            st.dataframe(pd.DataFrame(history))
        else:
            st.info("هنوز پیش‌بینی‌ای ثبت نشده است.")


if __name__ == "__main__":
    main()