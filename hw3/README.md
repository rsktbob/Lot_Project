# 垃圾郵件分類系統

基於機器學習的垃圾郵件分類系統，使用 Logistic Regression + TF-IDF 進行分類，並提供 Streamlit 互動式視覺化介面。

## 功能特色

1. **模型訓練**：訓練垃圾郵件分類模型（Logistic Regression）
2. **資料視覺化**：
   - 資料集類別分布
   - Top Tokens 分析（各類別高頻詞彙）
   - 文字標準化替換統計
3. **模型性能視覺化**：
   - 混淆矩陣
   - ROC 曲線（含 AUC）
   - Precision-Recall 曲線
   - 閾值掃描表格
4. **即時推論**：輸入郵件內容，即時獲得分類結果和機率

## 專案結構

```
lot_hw3/
├── app/
│   └── streamlit_app.py      # Streamlit 視覺化應用程式
├── src/
│   ├── data/
│   │   └── load_data.py       # 資料載入模組
│   ├── models/                # 模型模組（預留）
│   └── utils/
│       └── text_processing.py # 文字處理工具函數
├── datasets/
│   └── sms_spam_no_header.csv # 訓練資料集
├── models/                    # 訓練好的模型檔案
│   ├── spam_logreg_model.joblib
│   ├── spam_tfidf_vectorizer.joblib
│   └── spam_label_mapping.json
├── train_model.py             # 模型訓練腳本
├── requirements.txt           # Python 依賴套件
└── README.md                  # 本檔案
```

## 安裝步驟

1. **創建虛擬環境**（建議）：
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python -m venv venv
source venv/bin/activate
```

2. **安裝 Python 依賴套件**：
```bash
pip install -r requirements.txt
```

3. **訓練模型**（首次使用）：
```bash
python train_model.py
```

這會：
- 讀取 `datasets/sms_spam_no_header.csv` 資料集
- 訓練 Logistic Regression 分類模型
- 儲存模型檔案到 `models/` 目錄

## 使用方法

### 1. 啟動 Streamlit 應用程式

```bash
streamlit run app/streamlit_app.py
```

應用程式會在瀏覽器中自動開啟（預設 `http://localhost:8501`）。

### 2. 使用介面

- **側邊欄**：
  - 選擇資料集
  - 選擇標籤和文字欄位
  - 調整模型參數（測試集比例、隨機種子、決策閾值）

- **資料概覽**：
  - 查看類別分布
  - 查看文字標準化替換統計

- **Top Tokens**：
  - 調整 Top-N 詞彙數量（10-40）
  - 查看各類別的高頻詞彙

- **模型性能**：
  - 查看混淆矩陣
  - 查看 ROC 和 PR 曲線
  - 查看不同閾值下的性能指標

- **即時推論**：
  - 輸入郵件內容（或使用範例按鈕）
  - 點擊 "Predict" 獲得分類結果
  - 查看預測機率和視覺化長條圖

## 技術細節

### 資料預處理
- URL 替換為 `<URL>`
- EMAIL 替換為 `<EMAIL>`
- PHONE 替換為 `<PHONE>`
- NUM 替換為 `<NUM>`
- 小寫轉換、移除特殊字元、合併空白

### 模型架構
- **文字向量化**：TF-IDF（max_features=5000, ngram_range=(1,2)）
- **分類器**：Logistic Regression
- **評估指標**：Accuracy, Precision, Recall, F1-score

### 性能
- Accuracy: ~97.94%
- Precision: ~0.9846
- Recall: ~0.8591
- F1-score: ~0.9176

## 依賴套件

- pandas >= 2.0.0
- numpy >= 1.24.0
- scikit-learn >= 1.3.0
- joblib >= 1.3.0
- streamlit >= 1.28.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0

## 注意事項

1. **首次使用**：必須先執行 `train_model.py` 訓練模型，模型檔案才會存在。
2. **資料集格式**：資料集應為 CSV 格式，包含兩欄（標籤和文字內容）。
3. **模型檔案**：模型檔案需存在於 `models/` 目錄才能使用視覺化功能。

## 部署到 Streamlit Cloud

1. 將專案推送到 GitHub
2. 在 [Streamlit Cloud](https://streamlit.io/cloud) 註冊並連接 GitHub
3. 選擇此專案倉庫
4. 設定 Main file path 為 `app/streamlit_app.py`
5. 部署

