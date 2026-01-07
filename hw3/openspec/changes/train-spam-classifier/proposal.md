## Why
需要建立垃圾郵件分類模型的核心功能，包括資料預處理、模型訓練和模型儲存。這是視覺化應用程式的基礎，必須先完成模型訓練才能進行後續的視覺化和推論。

## What Changes
- 建立資料預處理流程（讀取 CSV、文字清理與標準化、特徵提取）
- 訓練垃圾郵件分類模型（使用 Logistic Regression + TF-IDF）
- 儲存訓練好的模型和向量化器（使用 joblib）
- 實作資料分割功能（train/test split）
- 實作模型評估功能（計算 accuracy, precision, recall, F1-score）
- 儲存模型元資料（label mapping JSON）

## Impact
- Affected specs: `spam-classifier` (新功能)
- Affected code:
  - 資料處理：`src/data/` 模組
  - 模型訓練：`src/models/` 模組或 `train_model.py`
  - 工具函數：`src/utils/`
- Dependencies: 
  - scikit-learn
  - pandas
  - numpy
  - joblib

