"""
模型訓練腳本
訓練垃圾郵件分類模型（Logistic Regression + TF-IDF）
"""
import os
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from src.data.load_data import load_dataset, preprocess_dataset
from src.utils.text_processing import label_to_int


def train_model(
    data_path: str = "datasets/sms_spam_no_header.csv",
    models_dir: str = "models",
    test_size: float = 0.2,
    random_state: int = 42,
    pos_label: str = "spam"
):
    """
    訓練垃圾郵件分類模型
    
    Args:
        data_path: 資料集路徑
        models_dir: 模型儲存目錄
        test_size: 測試集比例
        random_state: 隨機種子
        pos_label: 正標籤（預設 "spam"）
    """
    print("=" * 60)
    print("開始訓練垃圾郵件分類模型")
    print("=" * 60)
    
    # 1. 載入資料
    print(f"\n1. 載入資料集: {data_path}")
    df = load_dataset(data_path)
    print(f"   - 資料集大小: {len(df)} 筆")
    print(f"   - 欄位: {list(df.columns)}")
    
    # 2. 預處理資料
    print("\n2. 預處理資料")
    X, y_str = preprocess_dataset(df)
    
    # 標準化文字（在訓練前統一標準化）
    print("   - 標準化文字")
    from src.utils.text_processing import normalize_text
    X = X.apply(normalize_text)
    
    # 轉換標籤為整數
    y = label_to_int(y_str, pos_label=pos_label)
    
    # 顯示類別分布
    label_counts = y_str.value_counts()
    print(f"   - 類別分布:")
    for label, count in label_counts.items():
        print(f"     * {label}: {count} ({count/len(y_str)*100:.1f}%)")
    
    # 3. 分割資料
    print(f"\n3. 分割資料 (test_size={test_size}, random_state={random_state})")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"   - 訓練集: {len(X_train)} 筆")
    print(f"   - 測試集: {len(X_test)} 筆")
    
    # 4. 文字向量化
    print("\n4. 文字向量化 (TF-IDF)")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    print(f"   - 特徵維度: {X_train_vec.shape[1]}")
    
    # 5. 訓練模型
    print("\n5. 訓練 Logistic Regression 模型")
    model = LogisticRegression(random_state=random_state, max_iter=1000)
    model.fit(X_train_vec, y_train)
    print("   - 模型訓練完成")
    
    # 6. 評估模型
    print("\n6. 評估模型性能")
    y_pred = model.predict(X_test_vec)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    print(f"   - Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"   - Precision: {precision:.4f}")
    print(f"   - Recall:    {recall:.4f}")
    print(f"   - F1-score:  {f1:.4f}")
    
    # 7. 儲存模型
    print(f"\n7. 儲存模型到: {models_dir}")
    
    # 建立目錄
    os.makedirs(models_dir, exist_ok=True)
    
    # 儲存模型
    model_path = os.path.join(models_dir, "spam_logreg_model.joblib")
    joblib.dump(model, model_path)
    print(f"   - 模型已儲存: {model_path}")
    
    # 儲存向量化器
    vectorizer_path = os.path.join(models_dir, "spam_tfidf_vectorizer.joblib")
    joblib.dump(vectorizer, vectorizer_path)
    print(f"   - 向量化器已儲存: {vectorizer_path}")
    
    # 儲存元資料
    meta = {
        "positive": pos_label,
        "negative": "ham" if pos_label == "spam" else "spam"
    }
    meta_path = os.path.join(models_dir, "spam_label_mapping.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"   - 元資料已儲存: {meta_path}")
    
    print("\n" + "=" * 60)
    print("模型訓練完成！")
    print("=" * 60)
    
    return model, vectorizer, {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


if __name__ == "__main__":
    # 執行模型訓練
    train_model()

