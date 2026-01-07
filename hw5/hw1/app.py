import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

st.set_page_config(page_title="AI vs Human Detector", layout="centered")

# -------------------------------
# 1. 載入 Transformer 模型
# -------------------------------
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained("roberta-large-openai-detector")
    model = AutoModelForSequenceClassification.from_pretrained("roberta-large-openai-detector")
    return tokenizer, model

tokenizer, model = load_model()

# -------------------------------
# 2. AI 機率預測函式
# -------------------------------
def predict_ai(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1)
    return float(probs[0][1])  # AI 機率

# -------------------------------
# 3. 額外統計特徵
# -------------------------------
def extract_stats(text):
    words = text.split()
    sentences = re.split(r'[.!?？。！？]', text)
    num_words = len(words)
    num_sentences = max(len(sentences), 1)
    avg_sentence_len = num_words / num_sentences
    punctuation_ratio = len(re.findall(r'[.,!?，。！？]', text)) / max(len(text), 1)
    return num_words, num_sentences, avg_sentence_len, punctuation_ratio

# -------------------------------
# 4. Streamlit UI
# -------------------------------
st.title("🧠 AI / Human 文章偵測器 (含可視化)")

user_text = st.text_area(
    "請輸入要分析的文章：",
    height=250,
    placeholder="請貼上任意文章段落..."
)

if st.button("分析文本"):
    if len(user_text.strip()) == 0:
        st.warning("請先輸入文本。")
        st.stop()

    # 預測 AI 機率
    prob_ai = predict_ai(user_text)
    prob_human = 1 - prob_ai

    # 顯示結果
    st.subheader("🔍 判斷結果")
    st.metric("AI 生成可能性", f"{prob_ai * 100:.1f}%")
    st.metric("Human 撰寫可能性", f"{prob_human * 100:.1f}%")

    # 額外統計
    st.subheader("📊 文本統計資訊")
    num_words, num_sentences, avg_sentence_len, punctuation_ratio = extract_stats(user_text)
    st.write(f"字數：{num_words}")
    st.write(f"句子數：{num_sentences}")
    st.write(f"平均句長：{avg_sentence_len:.2f}")
    st.write(f"標點比例：{punctuation_ratio:.2f}")

    # -------------------------------
    # 5. 可視化
    # -------------------------------
    st.subheader("📈 可視化統計")

    # AI / Human 比例圓餅圖
    fig1, ax1 = plt.subplots()
    ax1.pie([prob_ai, prob_human], labels=['AI', 'Human'], autopct='%1.1f%%', startangle=90, colors=['#FF6F61', '#6FA8DC'])
    ax1.axis('equal')
    st.pyplot(fig1)

    # 設定中文字型
    rcParams['font.family'] = 'Microsoft JhengHei'  # Windows 可用
    # rcParams['font.family'] = 'SimHei'           # Linux/Matplotlib 可用
    rcParams['axes.unicode_minus'] = False         # 避免負號顯示成方塊

    # 文章統計柱狀圖
    fig2, ax2 = plt.subplots()
    features = ['字數', '句子數', '平均句長', '標點比例*100']
    values = [num_words, num_sentences, avg_sentence_len, punctuation_ratio*100]
    ax2.bar(features, values, color='#6FA8DC')
    ax2.set_ylabel('數值')
    st.pyplot(fig2)

    st.success("分析完成！")
