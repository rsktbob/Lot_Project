# app.py
import os
import streamlit as st
import aisuite as ai
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np
import pandas as pd

# -----------------------------
# 1. 設定 API Key
# -----------------------------
api_key = st.secrets["GROQ"]["api_key"]
os.environ['GROQ_API_KEY'] = api_key

# -----------------------------
# 2. 載入 CSV 文件
# -----------------------------
docs_path = "docs"
index_file = "faiss_index.index"
docs_file = "documents.npy"

documents = []

for filename in os.listdir(docs_path):
    if filename.endswith(".csv"):
        df = pd.read_csv(os.path.join(docs_path, filename))
        if 'Description' in df.columns:
            for text in df['Description']:
                if pd.notna(text) and str(text).strip():
                    documents.append(str(text).strip())

if not documents:
    st.error("沒有找到任何文件內容，請確認 docs 資料夾內有 CSV 並包含 Description 欄位。")
    st.stop()

# -----------------------------
# 3. 建立或載入 Embedding + FAISS
# -----------------------------
model = SentenceTransformer('all-MiniLM-L6-v2')

if os.path.exists(index_file) and os.path.exists(docs_file):
    st.info("載入現有 FAISS 向量資料庫...")
    index = faiss.read_index(index_file)
    documents = np.load(docs_file, allow_pickle=True).tolist()
else:
    st.info("建立文件向量並生成 FAISS 資料庫...")
    doc_embeddings = model.encode(documents, convert_to_numpy=True)
    if doc_embeddings.ndim == 1:
        doc_embeddings = np.expand_dims(doc_embeddings, axis=0)

    dimension = doc_embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(doc_embeddings)

    # 儲存索引與文件
    faiss.write_index(index, index_file)
    np.save(docs_file, np.array(documents))

# -----------------------------
# 4. Streamlit UI
# -----------------------------
st.title("🧠 黃仁勳思考產生器")

user_question = st.text_input(
    "輸入你的問題",
    placeholder="例如：\n1. GeForce RTX 5090的記憶體規格是多少？\n2. NVIDIA GPU 和 AMD GPU 的差異是什麼？\n3. RTX 5070適合筆電遊戲嗎？"
)

if user_question:
    with st.spinner("檢索相關文件..."):
        query_vec = model.encode([user_question], convert_to_numpy=True)
        if query_vec.ndim == 1:
            query_vec = np.expand_dims(query_vec, axis=0)
        k = min(3, len(documents))
        D, I = index.search(query_vec, k=k)
        retrieved_docs = [documents[i] for i in I[0]]

    st.markdown("**檢索到的相關文件:**")
    for doc in retrieved_docs:
        st.write("- " + doc)

    # -----------------------------
    # 5. 呼叫黃仁勳 AI
    # -----------------------------
    system_prompt = """
    你要扮演 NVIDIA 黃仁勳，回答與 GPU 及相關技術問題。
    回答請使用繁體中文，並且幽默且直接，例如有人提到 AMD GPU 你可以強調 NVIDIA 的優勢。
    請依據以下文件內容生成回答，務必以文件資訊為主：
    """
    context = "\n".join(retrieved_docs)
    prompt = f"{system_prompt}\n{context}\n使用者提問: {user_question}"

    client = ai.Client()
    response = client.chat.completions.create(
        model="groq:openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]
    )

    try:
        answer = response.choices[0].message.content
    except AttributeError:
        answer = response.choices[0].content

    st.markdown("**黃仁勳回答:**")
    st.write(answer)
