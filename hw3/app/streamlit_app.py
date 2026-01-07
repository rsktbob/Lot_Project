"""
Streamlit 互動式視覺化應用程式
用於展示垃圾郵件分類模型的性能分析和即時推論
"""
import os
import sys
import json
import time
from collections import Counter
from typing import List, Tuple
from pathlib import Path

# 添加專案根目錄到 Python 路徑（必須在導入 src 之前）
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    PrecisionRecallDisplay,
    precision_score,
    recall_score,
    f1_score,
)

# 匯入共用模組
from src.utils.text_processing import normalize_text, infer_cols, label_to_int

# 設定頁面配置
st.set_page_config(
    page_title="Spam Classification System",
    layout="wide",
    initial_sidebar_state="expanded"
)


def ts() -> str:
    """產生時間戳記"""
    return time.strftime("%Y%m%d-%H%M%S")


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    """載入 CSV 檔案（使用快取）"""
    return pd.read_csv(path, header=None)


@st.cache_data(show_spinner=False)
def list_datasets() -> List[str]:
    """掃描並列出可用的資料集"""
    paths: List[str] = []
    for root in ("datasets", os.path.join("datasets", "processed")):
        if os.path.isdir(root):
            for name in os.listdir(root):
                p = os.path.join(root, name)
                if name.lower().endswith(".csv") and os.path.isfile(p):
                    paths.append(p)
    return sorted(paths)


@st.cache_resource(show_spinner=False)
def load_artifacts(models_dir: str):
    """
    載入模型檔案（使用快取）
    
    Returns:
        (vectorizer, classifier, pos_label, neg_label)
    """
    vec_path = os.path.join(models_dir, "spam_tfidf_vectorizer.joblib")
    model_path = os.path.join(models_dir, "spam_logreg_model.joblib")
    meta_path = os.path.join(models_dir, "spam_label_mapping.json")
    
    # 載入向量化器和模型
    vec = joblib.load(vec_path)
    clf = joblib.load(model_path)
    
    # 預設標籤
    pos, neg = "spam", "ham"
    
    # 載入標籤映射（如存在）
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
                pos = meta.get("positive", pos)
                neg = meta.get("negative", neg)
        except Exception:
            pass
    
    return vec, clf, pos, neg


def token_topn(series: pd.Series, topn: int) -> List[Tuple[str, int]]:
    """計算頂部 N 個詞彙及其頻率"""
    counter: Counter = Counter()
    for s in series.astype(str):
        # 簡單的分詞（按空白分割）
        counter.update(s.split())
    return counter.most_common(topn)


def main():
    """主函數"""
    # 自訂 CSS 樣式
    st.markdown("""
    <style>
    .section-header {
        font-size: 3rem;
        font-weight: 600;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
        padding-left: 0.5rem;
        border-left: 4px solid #3498db;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    </style>
    """, unsafe_allow_html=True)

    # 側邊欄：資料和模型設定
    with st.sidebar:
        st.markdown("### System Settings")
        st.markdown("---")
        
        # Dataset selection
        datasets = list_datasets()
        default_index = 0
        if "datasets/processed/sms_spam_clean.csv" in datasets:
            default_index = datasets.index("datasets/processed/sms_spam_clean.csv")
        elif "datasets/sms_spam_no_header.csv" in datasets:
            default_index = datasets.index("datasets/sms_spam_no_header.csv")
        
        st.markdown("**Dataset Selection**")
        ds_path = st.selectbox("Select Dataset File", datasets, index=default_index, label_visibility="collapsed")
        df = load_csv(ds_path)
        
        # Set column names if no header
        if df.columns[0] == 0:
            df.columns = ['col_0', 'col_1']
        
        # Infer and select columns
        label_col, text_col = infer_cols(df)
        st.markdown("**Column Settings**")
        label_col = st.selectbox(
            "Label Column",
            options=list(df.columns),
            index=list(df.columns).index(label_col),
            label_visibility="collapsed"
        )
        text_col = st.selectbox(
            "Text Column",
            options=list(df.columns),
            index=list(df.columns).index(text_col),
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        st.markdown("**Model Parameters**")
        models_dir = st.text_input("Models Directory", value="models")
        test_size = st.slider("Test Set Ratio", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
        seed = st.number_input("Random Seed", min_value=0, value=42, step=1)
        threshold = st.slider(
            "Classification Threshold", 
            min_value=0.1, max_value=0.9, value=0.5, step=0.01, 
            help="Adjust this to change the strictness for spam classification"
        )

    # Dataset overview
    st.markdown('<div class="section-header">Dataset Overview</div>', unsafe_allow_html=True)

    # Statistics cards
    total_count = len(df)
    counts = df[label_col].value_counts().sort_index()

    metric_cols = st.columns(len(counts) + 1)
    with metric_cols[0]:
        st.metric("Total Samples", f"{total_count:,}")

    colors = ["#e74c3c", "#2ecc71", "#3498db", "#f39c12"]
    for idx, (label, count) in enumerate(counts.items(), 1):
        with metric_cols[idx]:
            percentage = (count / total_count) * 100
            st.metric(
                f"{label.upper()}", 
                f"{count:,}", 
                delta=f"{percentage:.1f}%"
            )

    st.markdown("<br>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("Class Distribution")
        chart_data = pd.DataFrame({
            'Class': counts.index,
            'Count': counts.values
        })
        st.bar_chart(chart_data.set_index('Class'), height=300)

    with c2:
        st.markdown("Text Normalization Stats")
        sample = df[text_col].astype(str)
        repl = {
            "URL": sample.str.count(r"<URL>").sum(),
            "Email": sample.str.count(r"<EMAIL>").sum(),
            "Phone": sample.str.count(r"<PHONE>").sum(),
            "Number": sample.str.count(r"<NUM>").sum(),
        }
        repl_df = pd.DataFrame.from_dict(repl, orient="index", columns=["Count"])
        st.dataframe(repl_df, use_container_width=True)

    # Top tokens analysis
    st.markdown('<div class="section-header">Top Tokens Analysis</div>', unsafe_allow_html=True)

    col_slider, col_empty = st.columns([3, 7])
    with col_slider:
        topn = st.slider("Show Top N Tokens", min_value=10, max_value=40, value=20, step=5)

    col_a, col_b = st.columns(2)

    plot_colors = {"ham": "#2ecc71", "spam": "#e74c3c"}
    for idx, (label, col) in enumerate([(counts.index[0], col_a), (counts.index[-1], col_b)]):
        with col:
            color = plot_colors.get(label.lower(), "#3498db")
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, {color}15 0%, {color}05 100%); 
                        padding: 1rem; border-radius: 10px; border-left: 4px solid {color};">
                <h4 style="color: {color}; margin: 0;">{label.upper()} Class</h4>
            </div>
            """, unsafe_allow_html=True)
            top = token_topn(df.loc[df[label_col] == label, text_col], topn)
            if top:
                toks, freqs = zip(*top)
                fig, ax = plt.subplots(figsize=(7, 5))
                colors_list = plt.cm.Set3(np.linspace(0, 1, len(toks)))
                sns.barplot(x=list(freqs), y=list(toks), ax=ax, palette=colors_list)
                ax.set_xlabel("Frequency", fontsize=11)
                ax.set_ylabel("Token", fontsize=11)
                ax.set_title(f"Top Tokens in {label.upper()} Class", fontsize=13, fontweight='bold')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
            else:
                st.info("No tokens found.")

    # Model performance
    st.markdown('<div class="section-header">Model Performance</div>', unsafe_allow_html=True)

    # 檢查模型檔案是否存在
    vec_path = os.path.join(models_dir, "spam_tfidf_vectorizer.joblib")
    model_path = os.path.join(models_dir, "spam_logreg_model.joblib")
    
    if os.path.exists(vec_path) and os.path.exists(model_path):
        # Load model
        vec, clf, pos_label, neg_label = load_artifacts(models_dir)
        
        # Prepare data
        X = df[text_col].astype(str).fillna("")
        X_normalized = X.apply(normalize_text)
        y = label_to_int(df[label_col], pos_label=pos_label)
        
        # Split data
        Xtr, Xte, ytr, yte = train_test_split(
            X_normalized, y, test_size=test_size, random_state=seed, stratify=y
        )
        
        # Vectorize and predict
        Xte_vec = vec.transform(Xte)
        proba = clf.predict_proba(Xte_vec)[:, 1]
        pred = (proba >= threshold).astype(int)
        
        # Confusion matrix
        yte_array = np.array(yte) if not isinstance(yte, np.ndarray) else yte
        pred_array = np.array(pred) if not isinstance(pred, np.ndarray) else pred
        cm = confusion_matrix(yte_array, pred_array, labels=[0, 1])
        
        if cm.shape != (2, 2):
            cm_full = np.zeros((2, 2), dtype=int)
            for true_label in [0, 1]:
                for pred_label in [0, 1]:
                    mask = (yte_array == true_label) & (pred_array == pred_label)
                    cm_full[true_label, pred_label] = np.sum(mask)
            cm = cm_full
        
        cm_df = pd.DataFrame(
            cm,
            index=["Actual: Ham", "Actual: Spam"],
            columns=["Predicted: Ham", "Predicted: Spam"]
        )
        
        # Performance metrics
        tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
        accuracy = (tn + tp) / (tn + fp + fn + tp) if (tn + fp + fn + tp) > 0 else 0
        precision_val = precision_score(yte_array, pred_array, zero_division=0)
        recall_val = recall_score(yte_array, pred_array, zero_division=0)
        f1_val = f1_score(yte_array, pred_array, zero_division=0)
        
        st.markdown("**Confusion Matrix**")
        with st.container():
            st.dataframe(
                cm_df.style.background_gradient(cmap='Blues', axis=None),
                use_container_width=True
            )
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Performance Metrics**")
        perf_cols = st.columns(4)
        metrics_data = [
            ("Accuracy", accuracy, "#3498db"),
            ("Precision", precision_val, "#2ecc71"),
            ("Recall", recall_val, "#e74c3c"),
            ("F1 Score", f1_val, "#f39c12")
        ]
        for col, (name, value, color) in zip(perf_cols, metrics_data):
            with col:
                st.markdown(f"""
                <div style="text-align: center; padding: 1rem; 
                        background: {color}15; border-radius: 8px; border: 2px solid {color}30;">
                    <div style="font-size: 0.9rem; color: #7f8c8d; margin-bottom: 0.5rem;">{name}</div>
                    <div style="font-size: 1.8rem; font-weight: bold; color: {color};">
                        {value:.3f}
                    </div>
                </div>
                """, unsafe_allow_html=True)
        
        # ROC and Precision-Recall curves
        fpr, tpr, _ = roc_curve(yte, proba)
        roc_auc = auc(fpr, tpr)
        prec, rec, _ = precision_recall_curve(yte, proba)
        
        pr_fig, pr_ax = plt.subplots(1, 2, figsize=(12, 5))
        
        pr_ax[0].plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}', linewidth=2.5, color='#3498db')
        pr_ax[0].plot([0, 1], [0, 1], linestyle="--", color="#95a5a6", linewidth=1.5, label='Random Classifier')
        pr_ax[0].fill_between(fpr, tpr, alpha=0.3, color='#3498db')
        pr_ax[0].set_title("ROC Curve", fontsize=14, fontweight='bold')
        pr_ax[0].set_xlabel("False Positive Rate", fontsize=11)
        pr_ax[0].set_ylabel("True Positive Rate", fontsize=11)
        pr_ax[0].legend(fontsize=10)
        pr_ax[0].grid(True, alpha=0.3)
        
        pr_ax[1].plot(rec, prec, linewidth=2.5, color='#e74c3c')
        pr_ax[1].fill_between(rec, prec, alpha=0.3, color='#e74c3c')
        pr_ax[1].set_title("Precision-Recall Curve", fontsize=14, fontweight='bold')
        pr_ax[1].set_xlabel("Recall", fontsize=11)
        pr_ax[1].set_ylabel("Precision", fontsize=11)
        pr_ax[1].grid(True, alpha=0.3)
        
        st.pyplot(pr_fig)
        plt.close()
        
        # Threshold sensitivity
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Threshold Sensitivity Analysis**")
        with st.expander("Click to expand and view metrics at different thresholds", expanded=False):
            ths = np.round(np.linspace(0.3, 0.8, 11), 3)
            rows = []
            for t in ths:
                p = (proba >= t).astype(int)
                rows.append({
                    "Threshold": t,
                    "Precision": float(precision_score(yte, p, zero_division=0)),
                    "Recall": float(recall_score(yte, p, zero_division=0)),
                    "F1 Score": float(f1_score(yte, p, zero_division=0)),
                })
            thresh_df = pd.DataFrame(rows)
            st.dataframe(
                thresh_df.style.background_gradient(cmap='YlOrRd', subset=['Precision', 'Recall', 'F1 Score']),
                use_container_width=True
            )
        
        # Message classification tool tabs
        st.markdown('<div class="section-header">Message Classification Tool</div>', unsafe_allow_html=True)
        tab1, tab2 = st.tabs(["Single Prediction", "Batch Prediction"])
        
        with tab1:
            st.markdown("**Enter the message to classify:**")
            ex_spam = "Free entry in 2 a wkly comp to win cash now! Call +44 906-170-1461 to claim prize"
            ex_ham = "Ok, I'll see you at 7 pm for dinner. Thanks!"
            
            col_btn1, col_btn2, col_empty = st.columns([2, 2, 6])
            with col_btn1:
                if st.button("Spam Example", use_container_width=True):
                    st.session_state["input_text"] = ex_spam
            with col_btn2:
                if st.button("Ham Example", use_container_width=True):
                    st.session_state["input_text"] = ex_ham
            
            if "input_text" not in st.session_state:
                st.session_state["input_text"] = ""
            user_text = st.text_area("Enter message here", key="input_text", height=150,
                                    placeholder="Type your email or message...")
            
            if st.button("Classify", use_container_width=True, type="primary"):
                if user_text.strip():
                    cleaned = normalize_text(user_text)
                    with st.expander("View normalized text", expanded=False):
                        st.code(cleaned)
                    
                    X_single = vec.transform([cleaned])
                    prob = float(clf.predict_proba(X_single)[:, 1][0])
                    pred_label = pos_label if prob >= threshold else neg_label
                    
                    result_color = "#e74c3c" if pred_label == pos_label else "#2ecc71"
                    st.markdown(f"""
                    <div style="background: {result_color}15; padding: 1.5rem; border-radius: 10px; 
                            border-left: 5px solid {result_color}; margin: 1rem 0;">
                        <h3 style="color: {result_color}; margin: 0;">
                            Prediction: <strong>{pred_label.upper()}</strong>
                        </h3>
                        <p style="color: #7f8c8d; margin: 0.5rem 0 0 0;">
                            Spam Probability: <strong>{prob:.4f}</strong> | Threshold: {threshold:.2f}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    fig_g, ax_g = plt.subplots(figsize=(8, 1))
                    bar_color = "#e74c3c" if pred_label == pos_label else "#2ecc71"
                    ax_g.barh([0], [prob], color=bar_color, height=0.6, alpha=0.8)
                    ax_g.axvline(threshold, color="#34495e", linestyle="--", linewidth=2, label=f'Threshold ({threshold:.2f})')
                    ax_g.set_xlim(0, 1)
                    ax_g.set_yticks([])
                    ax_g.set_xlabel("Spam Probability", fontsize=11, fontweight='bold')
                    ax_g.text(min(prob + 0.02, 0.98), 0, f"{prob:.2f}", va="center", fontsize=12, fontweight='bold', color=bar_color)
                    ax_g.legend(loc='upper right')
                    ax_g.grid(True, alpha=0.3, axis='x')
                    plt.tight_layout()
                    st.pyplot(fig_g)
                    plt.close()
                else:
                    st.info("Please enter a non-empty message.")
        
        with tab2:
            st.markdown("Upload CSV for batch prediction")
            st.info("Ensure the CSV contains at least one text column")
            
            uploaded_file = st.file_uploader(
                "Select CSV file",
                type=['csv'],
                help="CSV should contain at least one text column"
            )
            
            if uploaded_file is not None:
                try:
                    batch_df = pd.read_csv(uploaded_file)
                    
                    st.markdown("File Preview")
                    st.dataframe(batch_df.head(), use_container_width=True)
                    
                    batch_text_cols = [col for col in batch_df.columns if batch_df[col].dtype == 'object']
                    if batch_text_cols:
                        st.markdown("Select Text Column")
                        batch_text_col = st.selectbox(
                            "Column containing messages",
                            options=batch_df.columns,
                            index=batch_df.columns.get_loc(batch_text_cols[0]) if batch_text_cols else 0,
                            key="batch_text_col",
                            label_visibility="collapsed"
                        )
                        
                        if st.button("Start Batch Prediction", use_container_width=True, type="primary"):
                            with st.spinner("Processing messages..."):
                                messages = batch_df[batch_text_col].astype(str).fillna("")
                                normalized_messages = messages.apply(normalize_text)
                                
                                X_batch = vec.transform(normalized_messages)
                                proba_batch = clf.predict_proba(X_batch)[:, 1]
                                pred_batch = (proba_batch >= threshold).astype(int)
                                pred_labels_batch = [pos_label if p == 1 else neg_label for p in pred_batch]
                                
                                results_df = batch_df.copy()
                                results_df['predicted_label'] = pred_labels_batch
                                results_df['spam_probability'] = proba_batch
                                results_df['normalized_text'] = normalized_messages
                                
                                st.success(f"Successfully classified {len(results_df)} messages!")
                                
                                st.markdown("Classification Statistics")
                                col1, col2, col3, col4 = st.columns(4)
                                with col1:
                                    st.metric("Total", len(results_df))
                                with col2:
                                    spam_count = sum(1 for p in pred_labels_batch if p == pos_label)
                                    st.metric(pos_label.upper(), spam_count, delta=f"{(spam_count/len(results_df)*100):.1f}%")
                                with col3:
                                    ham_count = len(results_df) - spam_count
                                    st.metric(neg_label.upper(), ham_count, delta=f"{(ham_count/len(results_df)*100):.1f}%")
                                with col4:
                                    st.metric("Completion Rate", "100%", delta="Done")
                                
                                st.markdown("<br>", unsafe_allow_html=True)
                                st.markdown("Prediction Results")
                                display_cols = [batch_text_col, 'predicted_label', 'spam_probability']
                                results_display = results_df[display_cols].copy()
                                results_display.columns = ['Original Message', 'Predicted Label', 'Spam Probability']
                                st.dataframe(
                                    results_display.style.background_gradient(cmap='RdYlGn_r', subset=['Spam Probability'], vmin=0, vmax=1),
                                    use_container_width=True
                                )
                                
                                st.markdown("Prediction Distribution")
                                pred_counts = pd.Series(pred_labels_batch).value_counts().sort_index()
                                chart_df = pd.DataFrame({'Class': pred_counts.index, 'Count': pred_counts.values})
                                st.bar_chart(chart_df.set_index('Class'), height=300)
                                
                                csv = results_df.to_csv(index=False).encode('utf-8')
                                st.download_button(
                                    label="Download CSV",
                                    data=csv,
                                    file_name=f"spam_classification_results_{ts()}.csv",
                                    mime="text/csv",
                                    use_container_width=True
                                )
                    else:
                        st.warning("Please select a text column to classify.")
                except Exception as e:
                    st.error(f"Error processing file: {str(e)}")
                    st.info("Ensure the CSV format is correct and contains text data.")
    else:
        st.warning("Model files not found")
        st.info("Run `python train_model.py` to train the model. Model files should be in 'models/' directory.")


if __name__ == "__main__":
    main()


