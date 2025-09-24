# [START OF YOUR ORIGINAL FILE — unchanged]
"""
Streamlit UI for Fraud AI Copilot (Local RAG Demo)
Tabs:
- Fraud Transaction Prediction
- Fraud Knowledge Copilot (RAG)
- Fraud Monitoring Dashboard
Optimized: caching for heavy work, SHAP on-demand, downsampling for charts.
"""
import sys
import os
from pathlib import Path
import json
import re
import math
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import altair as alt
import streamlit as st

# Ensure project root is importable (so `import src.*` works)
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

# Try to import project modules but fail gracefully with helpful messages
try:
    from src.config import PROCESSED_DIR, MODELS_DIR, VDB_DIR
except Exception:
    PROCESSED_DIR = Path(ROOT_DIR) / "data" / "processed"
    MODELS_DIR = Path(ROOT_DIR) / "models"
    VDB_DIR = Path(ROOT_DIR) / "vectors"

# ✅ UPDATED BLOCK (ONNX first, fallback to sklearn)
try:
    from src.models.onnx_predict import predict_single as onnx_predict
    predict_fn = onnx_predict
except Exception:
    try:
        from src.models.save_load import predict_single as sk_predict
        predict_fn = sk_predict
    except Exception:
        predict_fn = None

try:
    from src.genai.rag_query import synthesize_local
except Exception:
    synthesize_local = None

# SHAP explainer build function (project) - may be heavy
try:
    from src.models.explain import build_shap_explainer
except Exception:
    build_shap_explainer = None

# -------------------------
# Utility helpers + caching
# -------------------------
st.set_page_config(page_title="Fraud AI Copilot", page_icon="💳", layout="wide")
st.title("💳 Fraud AI Copilot — Local RAG Demo")
st.write("Predict transactions, ask the RAG knowledge base, and monitor dataset/model signals.")

# Cache processed dataframe (fast reload between reruns)
@st.cache_data(ttl=600)
def load_processed_df_cached():
    csv = Path(PROCESSED_DIR) / "processed_creditcard.csv"
    if csv.exists():
        return pd.read_csv(csv)
    return None

# Cache feature names
@st.cache_data(ttl=600)
def load_feature_names_cached():
    fn = Path(MODELS_DIR) / "feature_names.json"
    if fn.exists():
        try:
            return json.loads(fn.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None

# Cache the SHAP explainer and any precomputed file so we only build it once per server run
@st.cache_resource
def get_explainer_and_artifacts(background_sample: int = 200):
    if build_shap_explainer is None:
        return None, None, None, [], None
    return build_shap_explainer(background_sample=background_sample, use_precomputed=True)

explainer, expl_model, expl_preprocessor, feature_names_global, precomputed_shap = get_explainer_and_artifacts()

def parse_vector_text(s: str):
    toks = re.split(r"[\s,;]+", s.strip())
    toks = [t for t in toks if t != ""]
    try:
        return [float(t) for t in toks]
    except Exception:
        return None

def extract_prob_scalar(pred):
    """Safely extract a single probability scalar from predict_single output (handles dict/list/np/float)."""
    if pred is None:
        return None
    # dict with common keys
    if isinstance(pred, dict):
        for k in ("prob", "probability", "score", "fraud_prob", "p"):
            if k in pred:
                try:
                    return float(pred[k])
                except Exception:
                    pass
        # maybe class probabilities e.g. {0:0.1, 1:0.9}
        for k in (1, "1", 0, "0"):
            if k in pred:
                try:
                    return float(pred[k])
                except Exception:
                    pass
        # fallback: cannot parse
        return None
    # list/tuple/ndarray
    if isinstance(pred, (list, tuple, np.ndarray)):
        try:
            arr = np.asarray(pred).ravel()
            return float(arr[0])
        except Exception:
            return None
    # float/int
    if isinstance(pred, (float, int)):
        return float(pred)
    # try to coerce
    try:
        return float(pred)
    except Exception:
        return None

# -------------------------
# Tabs
# -------------------------
tab1, tab2, tab3 = st.tabs(
    ["🔮 Fraud Prediction", "🧭 Fraud Knowledge Copilot (RAG)", "📊 Monitoring Dashboard"]
)

# ----------------------------
# Tab 1 - Fraud Prediction
# ----------------------------
with tab1:
    st.header("Fraud Transaction Prediction")
    st.markdown("Paste a feature vector (CSV-style) or pick a processed sample to predict. Use the 'Explain' button to compute SHAP on demand.")

    feature_names = load_feature_names_cached() or feature_names_global
    default_n = 30
    if feature_names and isinstance(feature_names, (list, tuple)):
        n_features = len(feature_names)
    else:
        n_features = default_n
        if not feature_names:
            st.info(f"No `feature_names.json` found in `{MODELS_DIR}` — assuming {default_n} features.")

    # Expander with feature order
    if feature_names:
        with st.expander("Feature order (required)"):
            st.write(feature_names)

        # Template CSV download
        template_df = pd.DataFrame([[""] * len(feature_names)], columns=feature_names)
        st.download_button(
            "📥 Download Template CSV",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="fraud_template.csv",
            mime="text/csv"
        )

    col_left, col_right = st.columns(2)

    # Left: manual vector input
    with col_left:
        st.subheader("Manual input")
        placeholder = ", ".join(["0.0"] * min(n_features, 50))
        vec_text = st.text_area("Paste feature vector (comma or space separated):", value=placeholder, height=160)

        if st.button("Predict (manual vector)"):
            parsed = parse_vector_text(vec_text)
            if parsed is None:
                st.warning("Could not parse input. Please provide numeric values separated by commas or spaces.")
            elif len(parsed) != n_features:
                st.warning(f"Vector length mismatch: got {len(parsed)} values but expected {n_features}.")
            elif predict_fn is None:
                st.error("No prediction function available (ONNX/Sklearn missing).")
            else:
                try:
                    pred_raw = predict_fn(parsed)
                    prob = extract_prob_scalar(pred_raw)
                    if prob is not None:
                        st.success(f"✅ Fraud probability: **{prob:.3f}**")

                        # ✅ NEW ALERT LOGGING + COUNTERFACTUALS
                        THRESH = 0.8
                        if prob is not None and prob >= THRESH:
                            import csv
                            alert_file = Path(ROOT_DIR) / "logs" / "alerts.csv"
                            alert_file.parent.mkdir(parents=True, exist_ok=True)
                            with open(alert_file, "a", newline="", encoding="utf-8") as fh:
                                writer = csv.writer(fh)
                                writer.writerow([parsed, prob])

                        try:
                            from src.utils.counterfactual import counterfactual_amount
                            feat_names = load_feature_names_cached() or feature_names_global
                            if feat_names and "Amount" in feat_names:
                                cf = counterfactual_amount(feat_names, parsed)
                                st.subheader("Counterfactual Example (What-if Amount change)")
                                st.table(cf)
                        except Exception:
                            pass

                    else:
                        st.write("Prediction output (raw):")
                        st.write(pred_raw)
                except Exception as e:
                    st.exception(f"Prediction failed: {e}")

        # Explain button (SHAP) — explicitly requested by user
        if st.button("Explain last manual vector (SHAP)"):
            parsed = parse_vector_text(vec_text)
            if parsed is None or len(parsed) != n_features:
                st.warning("Please provide a valid vector first (same length as feature order).")
            else:
                if precomputed_shap is not None:
                    st.info("Using precomputed SHAP demo values.")
                    try:
                        sv = precomputed_shap["shap_values"]
                        xr = precomputed_shap["X_raw"]
                        # pick the first precomputed demo
                        sample_shap = np.array(sv).ravel()[:n_features]
                        sample_raw = np.array(xr).ravel()[:n_features]
                    except Exception as e:
                        st.error(f"Failed to read precomputed shap: {e}")
                        sample_shap = None
                        sample_raw = None
                elif explainer is None:
                    st.warning("No SHAP explainer available. Build explainer or provide a precomputed shap file.")
                    sample_shap = None
                    sample_raw = None
                else:
                    with st.spinner("Computing SHAP (this can take a few seconds)..."):
                        try:
                            arr = np.array(parsed).reshape(1, -1)
                            sh = explainer(arr)
                            sample_shap = np.array(sh.values).ravel()[:n_features]
                            sample_raw = arr.ravel()[:n_features]
                        except Exception as e:
                            st.error(f"SHAP computation failed: {e}")
                            sample_shap = None
                            sample_raw = None

                if sample_shap is not None:
                    # show top contributors
                    feat = feature_names or [f"f{i}" for i in range(len(sample_shap))]
                    s = pd.Series(data=sample_shap, index=feat)
                    s_top = s.abs().sort_values(ascending=False).head(15)
                    s_top_vals = s.loc[s_top.index].sort_values()
                    fig, ax = plt.subplots(figsize=(8, 5))
                    s_top_vals.plot.barh(ax=ax)
                    ax.set_title("Top SHAP contributions (impact on fraud probability)")
                    ax.set_xlabel("SHAP value")
                    st.pyplot(fig)

                    # table of contributions
                    df_explain = pd.DataFrame({
                        "feature": s_top_vals.index,
                        "shap": s_top_vals.values,
                        "raw_value": [float(sample_raw[feat.index(f)]) for f in s_top_vals.index] if sample_raw is not None else [None]*len(s_top_vals)
                    }).reset_index(drop=True)
                    st.table(df_explain)
                else:
                    st.info("No SHAP values available for this input.")

    # Right: pick from processed dataset
    with col_right:
        st.subheader("Predict using a sample from processed dataset")
        df = load_processed_df_cached()
        if df is None:
            st.info(f"No processed dataset found at `{Path(PROCESSED_DIR)/'processed_creditcard.csv'}`.")
        else:
            st.write(f"Processed rows: {len(df):,}")
            max_idx = max(0, len(df)-1)
            idx = st.number_input("Row index", min_value=0, max_value=max_idx, value=0, step=1)
            row = df.iloc[int(idx)]
            st.code(row.to_string())

            if st.button("Predict this sample"):
                try:
                    feat_df = row.drop(labels=["Class"], errors="ignore")
                    feature_vals = [float(x) for x in feat_df.values]

                    if predict_fn is None:
                        st.error("No prediction function available (ONNX/Sklearn missing).")
                    else:
                        pred_raw = predict_fn(feature_vals)
                        prob = extract_prob_scalar(pred_raw)
                        if prob is not None:
                            st.success(f"✅ Fraud probability: **{prob:.3f}**")

                            # ✅ NEW ALERT LOGGING + COUNTERFACTUALS
                            THRESH = 0.8
                            if prob is not None and prob >= THRESH:
                                import csv
                                alert_file = Path(ROOT_DIR) / "logs" / "alerts.csv"
                                alert_file.parent.mkdir(parents=True, exist_ok=True)
                                with open(alert_file, "a", newline="", encoding="utf-8") as fh:
                                    writer = csv.writer(fh)
                                    writer.writerow([feature_vals, prob])

                            try:
                                from src.utils.counterfactual import counterfactual_amount
                                feat_names = load_feature_names_cached() or feature_names_global
                                if feat_names and "Amount" in feat_names:
                                    cf = counterfactual_amount(feat_names, feature_vals)
                                    st.subheader("Counterfactual Example (What-if Amount change)")
                                    st.table(cf)
                            except Exception:
                                pass

                        else:
                            st.write("Raw prediction output:")
                            st.write(pred_raw)
                except Exception as e:
                    st.exception(f"Prediction failed: {e}")

# ----------------------------
# Tab 2 - RAG Copilot
# ----------------------------
import pandas as pd
import matplotlib.pyplot as plt
from io import StringIO

with tab2:
    st.header("Fraud Knowledge Copilot (Local RAG)")
    st.markdown(
        "Ask the local Chroma vectorstore about fraud patterns. "
        "Build with `python -m src.genai.vectorstore_builder`."
    )

    q = st.text_input("Ask a question (natural language):", value="")
    k = st.slider("Top-k chunks", min_value=1, max_value=8, value=4)

    fraud_only = st.checkbox("🔎 Search only fraudulent transactions (Class=1)", value=False)

    if synthesize_local is None:
        st.error("RAG not available. Ensure src/genai/rag_query.py is importable and vectorstore exists.")
    else:
        if st.button("Search RAG"):
            if not q.strip():
                st.warning("Please enter a question.")
            else:
                with st.spinner("Querying vectorstore..."):
                    try:
                        result = synthesize_local(q, k=k)

                        if isinstance(result, dict):
                            hits = result.get("hits", [])
                            if fraud_only:
                                hits = [h for h in hits if "Class" in h.get("document", "") and ",1" in h["document"]]

                            # ----------------- Summary -----------------
                            st.subheader("📌 Summary")
                            st.write(result.get("summary", "No summary available."))

                            # ----------------- Evidence -----------------
                            st.subheader("📊 Retrieved Chunks & Analysis")
                            for i, hit in enumerate(hits, start=1):
                                meta = hit.get("metadata", {})
                                st.markdown(
                                    f"**Chunk {i}** — id: `{meta.get('chunk_id','?')}` "
                                    f"| rows: {meta.get('start_idx','?')}-{meta.get('end_idx','?')}"
                                )

                                doc_preview = hit.get("document", "")[:1000]
                                st.code(doc_preview)

                                # Try parsing into DataFrame safely
                                try:
                                    df_chunk = pd.read_csv(StringIO(hit.get("document", "")))
                                    if not df_chunk.empty and {"Class", "Amount"}.issubset(df_chunk.columns):
                                        fig, ax = plt.subplots(1, 2, figsize=(10, 4))

                                        # Fraud ratio pie
                                        fraud_counts = df_chunk["Class"].value_counts()
                                        ax[0].pie(
                                            fraud_counts,
                                            labels=[f"Class {c}" for c in fraud_counts.index],
                                            autopct="%1.1f%%",
                                        )
                                        ax[0].set_title("Fraud vs Non-Fraud")

                                        # Amount distribution
                                        ax[1].hist(df_chunk["Amount"], bins=20, edgecolor="black")
                                        ax[1].set_title("Transaction Amounts")
                                        ax[1].set_xlabel("Amount")
                                        ax[1].set_ylabel("Frequency")

                                        st.pyplot(fig)

                                        if "example" in q.lower():
                                            st.markdown("**Sample Fraudulent Transactions:**")
                                            st.dataframe(df_chunk[df_chunk["Class"] == 1].head(5))
                                    else:
                                        st.info("This chunk does not contain both Amount and Class columns.")
                                except Exception as e:
                                    st.warning(f"Could not parse chunk: {e}")

                        else:
                            st.write(result)

                    except Exception as e:
                        st.exception(f"RAG query failed: {e}")

# ----------------------------
# Tab 3 - Monitoring Dashboard
# ----------------------------
with tab3:
    st.header("Monitoring Dashboard")
    st.markdown("Quick dataset & model monitoring (downsampled for speed).")

    df = load_processed_df_cached()
    if df is None:
        st.info("No processed dataset found.")
    else:
        total = len(df)
        fraud_count = int(df["Class"].sum()) if "Class" in df.columns else 0
        fraud_pct = (fraud_count / total * 100) if total else 0.0

        c1, c2, c3 = st.columns(3)
        c1.metric("Total transactions", f"{total:,}")
        c2.metric("Fraudulent transactions", f"{fraud_count:,}")
        c3.metric("Fraud %", f"{fraud_pct:.3f}%")

        # Trend: fraud % by hour (downsample if necessary)
        if "Time" in df.columns and "Class" in df.columns:
            st.subheader("Fraud rate by hour of day")
            df_time = df.copy()
            # create hour from Time column (creditcard dataset uses seconds)
            try:
                df_time["hour"] = (df_time["Time"] // 3600).astype(int) % 24
                trend = df_time.groupby("hour")["Class"].mean().reset_index().rename(columns={"Class": "fraud_rate"})
                chart = alt.Chart(trend).mark_line(point=True).encode(
                    x=alt.X("hour:Q", title="Hour of day"),
                    y=alt.Y("fraud_rate:Q", title="Fraud rate")
                ).properties(width=700, height=280)
                st.altair_chart(chart, use_container_width=True)
            except Exception:
                st.info("Could not compute fraud by hour.")

        # Fraud % by amount bins (convert bins to strings to avoid Altair interval objects)
        if "Amount" in df.columns and "Class" in df.columns:
            st.subheader("Fraud % by Amount bin")
            try:
                df_bins = df.copy()
                df_bins["AmountBin"] = pd.qcut(df_bins["Amount"], q=5, duplicates="drop")
                fraud_by_bin = df_bins.groupby("AmountBin")["Class"].mean().mul(100).reset_index()
                fraud_by_bin["AmountBinStr"] = fraud_by_bin["AmountBin"].astype(str)
                chart = alt.Chart(fraud_by_bin).mark_bar().encode(
                    x=alt.X("AmountBinStr:N", sort=None, title="Amount bin"),
                    y=alt.Y("Class:Q", title="Fraud %", aggregate=None),
                ).transform_calculate(Class="datum['Class']")
                # because we used mean*100 earlier, rename column
                fraud_by_bin = fraud_by_bin.rename(columns={"Class": "fraud_pct"})
                chart = alt.Chart(fraud_by_bin).mark_bar().encode(
                    x=alt.X("AmountBinStr:N", title="Amount bin"),
                    y=alt.Y("fraud_pct:Q", title="Fraud %")
                ).properties(width=700, height=320)
                st.altair_chart(chart, use_container_width=True)
            except Exception as e:
                # fallback: show simple table
                st.warning("Could not render Amount bin chart; showing table instead.")
                st.table(fraud_by_bin[["AmountBinStr", "fraud_pct"]].rename(columns={"AmountBinStr":"Amount bin", "fraud_pct":"Fraud %"}))

        # Histogram of amounts (log scale)
        if "Amount" in df.columns:
            st.subheader("Transaction amount distribution (log scale)")
            try:
                # downsample for speed
                sample_n = min(10000, len(df))
                sample = df["Amount"].sample(n=sample_n, random_state=42)
                # log1p for skew
                sample_log = np.log1p(sample)
                fig, ax = plt.subplots(figsize=(8, 3))
                ax.hist(sample_log, bins=40)
                ax.set_xlabel("log(1 + Amount)")
                ax.set_ylabel("Count")
                st.pyplot(fig)
            except Exception:
                st.info("Could not draw amount histogram.")

        # Drift check (simple mean drift vs baseline)
        st.subheader("Simple drift checks")
        baseline_file = Path(MODELS_DIR) / "baseline_stats.json"
        if baseline_file.exists():
            baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
            drift_msgs = []
            # check a handful of numeric columns only to avoid noise
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            for col in numeric_cols:
                if col in ("Class", "Time"):
                    continue
                cur_mean = df[col].mean()
                base_mean = baseline.get(col, {}).get("mean", cur_mean)
                # small relative threshold
                if base_mean != 0:
                    rel = abs(cur_mean - base_mean) / (abs(base_mean) + 1e-9)
                else:
                    rel = abs(cur_mean)
                if rel > 0.1:
                    drift_msgs.append(f"⚠️ {col} mean drift >10% (baseline={base_mean:.3f}, current={cur_mean:.3f})")
            if drift_msgs:
                st.warning("\n".join(drift_msgs))
            else:
                st.success("No major mean drift detected vs baseline.")
        else:
            st.info("No baseline_stats.json found in models/. Save baseline stats after training if you want drift checks.")

        # Recent logs / alerts
        st.subheader("Recent alerts (logs/app.log)")
        log_path = Path(ROOT_DIR) / "logs" / "app.log"
        if log_path.exists():
            try:
                lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                st.code("\n".join(lines[-200:]))
            except Exception as e:
                st.info(f"Could not read logs: {e}")
        else:
# [END OF YOUR ORIGINAL FILE — unchanged]

            if os.path.exists("logs/app.log"):
               st.success("✅ Logs are being written to logs/app.log")
            else:
               st.info("No app.log found. Configure logging to logs/app.log to show alerts here.")


# === ADDITIONAL TABS & VISUALS — appended below (does not alter any above code) ===

# Create extra tabs (will appear after original three)
extra_tab_1, extra_tab_2, extra_tab_3 = st.tabs(["🧪 ML & DL Models", "🔬 Advanced EDA", "🧩 GenAI Examples"])

# ---------- Extra Tab: ML & DL Models ----------
with extra_tab_1:
    st.header("🧪 ML & DL Models (artifacts & quick evaluation)")
    st.markdown("This tab will show saved model artifacts (sklearn/keras/onnx) and quick evaluation metrics. It prefers precomputed metrics if present.")

    # show available model files
    model_files = list(Path(MODELS_DIR).glob("*"))
    st.subheader("Model files in models/")
    if model_files:
        file_list = [str(p.relative_to(Path.cwd())) for p in model_files]
        st.write(file_list)
    else:
        st.info("No files found in models/")

    # Try to show metrics.json if present
    metrics_file = Path(MODELS_DIR) / "metrics.json"
    if metrics_file.exists():
        try:
            metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
            st.subheader("Precomputed metrics (models/metrics.json)")
            st.json(metrics)
        except Exception as e:
            st.warning(f"Failed to read metrics.json: {e}")
    else:
        st.info("No models/metrics.json found. A metrics.json helps present final evaluation cleanly.")

    # Try to show sklearn model details
    st.subheader("Sklearn model (if available):")
    try:
        import joblib, inspect
        skl_path = Path(MODELS_DIR) / "best_ml_model.pkl"
        pipeline_path = Path(MODELS_DIR) / "full_pipeline.pkl"
        if pipeline_path.exists():
            obj = joblib.load(pipeline_path)
            st.write("Loaded full_pipeline.pkl — pipeline steps:")
            try:
                st.write([type(s).__name__ for s in obj.steps])
            except Exception:
                st.write(str(obj))
        elif skl_path.exists():
            obj = joblib.load(skl_path)
            st.write("best_ml_model.pkl loaded:")
            try:
                st.write(type(obj).__name__)
                # show parameters
                st.write({k: v for k, v in (obj.get_params().items() if hasattr(obj, "get_params") else [])})
            except Exception:
                st.write("Model loaded, but could not show params")
        else:
            st.info("No sklearn model pickle found (models/best_ml_model.pkl or models/full_pipeline.pkl).")
    except Exception as e:
        st.warning(f"Could not inspect sklearn model: {e}")

    # Keras model summary if exists (ann_best.h5 or model.h5)
    st.subheader("Keras model summary (if exists)")
    try:
        from tensorflow import keras
        keras_path = None
        for cand in ["ann_best.h5", "model.h5", "best_model.h5"]:
            p = Path(MODELS_DIR) / cand
            if p.exists():
                keras_path = p
                break
        if keras_path:
            st.write(f"Found Keras file: {keras_path.name}")
            try:
                model_keras = keras.models.load_model(str(keras_path))
                # print summary to a string
                buf = []
                model_keras.summary(print_fn=lambda x: buf.append(x))
                st.text("\n".join(buf))
            except Exception as e:
                st.warning(f"Could not load Keras model: {e}")
        else:
            st.info("No Keras model file found in models/")
    except Exception:
        st.info("TensorFlow/Keras not available in this environment or model file missing.")

    # Quick evaluation if processed data & predict_fn available
    st.subheader("Quick sample evaluation (downsample) — uses predict_fn")
    df = load_processed_df_cached()
    if df is None:
        st.info("No processed dataset found; cannot evaluate.")
    elif predict_fn is None:
        st.info("No prediction function found (onnx_predict or save_load.predict_single).")
    else:
        try:
            # downsample for speed
            n_eval = st.slider("Evaluation sample size (downsample)", min_value=200, max_value=5000, value=1000, step=200, key="eval_size")
            sample = df.sample(n=min(n_eval, len(df)), random_state=42).reset_index(drop=True)
            if "Class" not in sample.columns:
                st.info("No Class column present for evaluation.")
            else:
                X = sample.drop(columns=["Class"]).values
                y = sample["Class"].values
                # try batch predict
                try:
                    preds_raw = predict_fn(X)
                    preds = None
                    if isinstance(preds_raw, (np.ndarray, list)):
                        preds = np.asarray(preds_raw).ravel()
                    else:
                        # fallback to elementwise
                        preds = np.array([extract_prob_scalar(predict_fn(row.tolist())) for row in X])
                except Exception:
                    preds = np.array([extract_prob_scalar(predict_fn(row.tolist())) for row in X])

                preds = np.nan_to_num(preds, nan=0.0)
                # compute simple metrics
                from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, confusion_matrix, roc_curve

                try:
                    auc = roc_auc_score(y, preds)
                except Exception:
                    auc = float("nan")
                y_pred_label = (preds >= 0.5).astype(int)
                acc = accuracy_score(y, y_pred_label)
                prec = precision_score(y, y_pred_label, zero_division=0)
                rec = recall_score(y, y_pred_label, zero_division=0)
                st.metric("AUC (sample)", f"{auc:.3f}" if not math.isnan(auc) else "N/A")
                st.metric("Accuracy", f"{acc:.3f}")
                st.metric("Precision", f"{prec:.3f}")
                st.metric("Recall", f"{rec:.3f}")

                # confusion matrix plot
                try:
                    cm = confusion_matrix(y, y_pred_label)
                    fig, ax = plt.subplots()
                    im = ax.imshow(cm, cmap="Blues")
                    for i in range(cm.shape[0]):
                        for j in range(cm.shape[1]):
                            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
                    ax.set_xlabel("Pred")
                    ax.set_ylabel("True")
                    ax.set_title("Confusion matrix")
                    st.pyplot(fig)
                except Exception as e:
                    st.warning(f"Could not plot confusion matrix: {e}")

                # ROC curve
                try:
                    fpr, tpr, _ = roc_curve(y, preds)
                    fig, ax = plt.subplots()
                    ax.plot(fpr, tpr, label=f"AUC={auc:.3f}")
                    ax.plot([0, 1], [0, 1], "--", color="gray")
                    ax.set_xlabel("FPR")
                    ax.set_ylabel("TPR")
                    ax.set_title("ROC curve")
                    ax.legend()
                    st.pyplot(fig)
                except Exception as e:
                    st.warning(f"Could not plot ROC: {e}")
        except Exception as e:
            st.warning(f"Quick eval failed: {e}")

    # Global SHAP importance (from precomputed_shap if available)
    st.subheader("Global SHAP feature importance (precomputed)")
    try:
        if precomputed_shap is not None and "shap_values" in precomputed_shap:
            sv = np.array(precomputed_shap["shap_values"])
            xr = np.array(precomputed_shap["X_raw"])
            # average absolute
            mean_abs = np.mean(np.abs(sv), axis=0)
            feat = load_feature_names_cached() or feature_names_global or [f"f{i}" for i in range(len(mean_abs))]
            s = pd.Series(mean_abs, index=feat).sort_values(ascending=False).head(30)
            fig, ax = plt.subplots(figsize=(8, 6))
            s.plot.barh(ax=ax)
            ax.set_title("Top SHAP features (mean |SHAP|)")
            st.pyplot(fig)
        else:
            st.info("No precomputed_shap available (precomputed_shap returned by build_shap_explainer).")
    except Exception as e:
        st.warning(f"Could not show global SHAP: {e}")

# ---------- Extra Tab: Advanced EDA ----------
with extra_tab_2:
    st.header("🔬 Advanced EDA (PCA, Amount vs Class, small visualizations)")
    df = load_processed_df_cached()
    if df is None:
        st.info("No processed dataset found.")
    else:
        # downsample
        sample_n = min(5000, len(df))
        sample = df.sample(sample_n, random_state=42).reset_index(drop=True)

        # PCA 2D on numeric features (avoid Time, Class)
        st.subheader("PCA 2D scatter (numeric features)")
        try:
            from sklearn.decomposition import PCA
            numeric = sample.select_dtypes(include=[np.number]).drop(columns=["Time","Class"], errors="ignore")
            numeric = numeric.fillna(0)
            pca = PCA(n_components=2, random_state=42)
            coords = pca.fit_transform(numeric.values)
            df_pca = pd.DataFrame({"pc1": coords[:, 0], "pc2": coords[:, 1], "Class": sample.get("Class", 0)})
            chart = alt.Chart(df_pca.sample(2000, random_state=42) if len(df_pca) > 2000 else df_pca).mark_circle(size=30).encode(
                x="pc1", y="pc2", color=alt.Color("Class:N", legend=alt.Legend(title="Class"))
            ).properties(width=700, height=400)
            st.altair_chart(chart, use_container_width=True)
            st.write("Explained variance ratio:", pca.explained_variance_ratio_.tolist()[:2])
        except Exception as e:
            st.warning(f"PCA failed: {e}")

        # Amount vs Class distribution
        st.subheader("Amount distribution by Class (violin-ish via box+strip)")
        try:
            if "Amount" in sample.columns and "Class" in sample.columns:
                grouped = sample[["Amount", "Class"]]
                # log1p for visualization
                grouped["log_amount"] = np.log1p(grouped["Amount"].clip(lower=0))
                fig, ax = plt.subplots(figsize=(8, 4))
                # boxplot per class
                grouped.boxplot(column="log_amount", by="Class", ax=ax)
                ax.set_title("log(1+Amount) by Class")
                ax.set_ylabel("log(1 + Amount)")
                st.pyplot(fig)
            else:
                st.info("Amount or Class column missing.")
        except Exception as e:
            st.warning(f"Could not draw amount vs class: {e}")

        # Pair small scatter of Amount vs top features if available
        st.subheader("Amount vs top features (if feature_names exist)")
        try:
            feat_names = load_feature_names_cached() or feature_names_global
            if feat_names:
                top_candidates = [c for c in feat_names if c != "Amount"][:3]
                cols = st.multiselect("Pick features to scatter vs Amount", top_candidates, default=top_candidates[:2])
                for f in cols:
                    if f in sample.columns and "Amount" in sample.columns:
                        fig, ax = plt.subplots(figsize=(6, 3))
                        ax.scatter(sample[f], sample["Amount"], alpha=0.3, s=6)
                        ax.set_xlabel(f)
                        ax.set_ylabel("Amount")
                        st.pyplot(fig)
            else:
                st.info("No feature names available to pick top features.")
        except Exception as e:
            st.warning(f"Could not create scatter plots: {e}")

# ---------- Extra Tab: GenAI Examples ----------
with extra_tab_3:
    st.header("🧩 GenAI Examples & Pre-canned RAG Queries")
    st.markdown("If local RAG is available you can run sample prompts quickly. This block also includes some example queries and shows how results might look.")

    if synthesize_local is None:
        st.info("RAG not available locally. To enable RAG, ensure `src.genai.rag_query.py` is importable and the Chroma vectorstore exists.")
    else:
        st.subheader("Example queries")
        sample_queries = [
            "What transaction amounts are most associated with fraud?",
            "Which features strongly indicate fraud?",
            "Give examples of fraudulent transactions",
            "What time-of-day sees most fraud?"
        ]
        q = st.selectbox("Pick an example query", [""] + sample_queries)
        user_q = st.text_input("Or enter a custom query:", value=q or "")
        top_k = st.slider("Top-k chunks to retrieve", 1, 8, 4)
        only_fraud = st.checkbox("Filter: only chunks containing Class=1 examples", value=False)

        if st.button("Run RAG example"):
            if not user_q.strip():
                st.warning("Enter a query or pick an example.")
            else:
                with st.spinner("Querying local vectorstore..."):
                    try:
                        res = synthesize_local(user_q, k=top_k)
                        if isinstance(res, dict):
                            st.subheader("Summary")
                            st.write(res.get("summary", "No summary"))
                            hits = res.get("hits", [])
                            if only_fraud:
                                hits = [h for h in hits if "Class" in h.get("document","") and ",1" in h["document"]]
                            st.subheader("Top hits (preview + charts if parseable)")
                            for i, h in enumerate(hits, start=1):
                                meta = h.get("metadata", {})
                                st.markdown(f"**Hit {i}** — id `{meta.get('chunk_id','?')}` rows {meta.get('start_idx','?')}-{meta.get('end_idx','?')}")
                                preview = h.get("document","")[:1000]
                                st.code(preview)
                                # try parse csv chunk
                                try:
                                    df_chunk = pd.read_csv(StringIO(h.get("document","")))
                                    if not df_chunk.empty and {"Amount","Class"}.issubset(df_chunk.columns):
                                        fig, ax = plt.subplots(1,2,figsize=(8,3))
                                        df_chunk["Class"].value_counts().plot.pie(ax=ax[0], autopct="%1.1f%%")
                                        ax[0].set_title("Fraud vs Non-Fraud")
                                        ax[1].hist(df_chunk["Amount"].dropna(), bins=20)
                                        ax[1].set_title("Amount")
                                        st.pyplot(fig)
                                except Exception:
                                    pass
                        else:
                            st.write(res)
                    except Exception as e:
                        st.exception(f"RAG error: {e}")

st.markdown("---")
st.caption("Extra tabs appended: ML/DL models, Advanced EDA and GenAI examples. These are best-effort visualizations using artifacts in `models/` and `data/processed` if present.")
