## 1. 資料預處理與探索
- [ ] 1.1 建立資料讀取模組，讀取 `datasets/sms_spam_no_header.csv`
- [ ] 1.2 實作資料清理功能（normalize_text 函數）
  - [ ] 1.2.1 URL 替換為 `<URL>`（正則表達式：`https?://\S+|www\.\S+`）
  - [ ] 1.2.2 EMAIL 替換為 `<EMAIL>`（正則表達式：標準電子郵件格式）
  - [ ] 1.2.3 PHONE 替換為 `<PHONE>`（正則表達式：國際電話格式）
  - [ ] 1.2.4 NUM 替換為 `<NUM>`（可選，數字序列）
  - [ ] 1.2.5 小寫轉換、移除特殊字元、合併空白
- [ ] 1.3 實作欄位自動推斷功能（infer_cols 函數）
  - [ ] 1.3.1 自動識別標籤欄位（label, target, col_0）
  - [ ] 1.3.2 自動識別文字欄位（text, message, text_clean, col_1）
- [ ] 1.4 實作文字向量化（TF-IDF，使用 scikit-learn TfidfVectorizer）

## 2. 模型開發與訓練
- [ ] 2.1 建立模型訓練腳本（例如：`train_model.py` 或 `src/models/train.py`）
- [ ] 2.2 實作資料分割（train_test_split，支援 stratify、random_state）
- [ ] 2.3 訓練 Logistic Regression 分類模型
  - [ ] 2.3.1 使用 TF-IDF 向量化訓練資料
  - [ ] 2.3.2 訓練模型
  - [ ] 2.3.3 在測試集上評估模型（計算 accuracy, precision, recall, F1-score）
- [ ] 2.4 實作標籤轉換功能（label_to_int 函數）
  - [ ] 2.4.1 將字串標籤轉換為整數（0=negative, 1=positive）
  - [ ] 2.4.2 支援可配置的 positive label（預設 "spam"）

## 3. 模型儲存
- [ ] 3.1 建立模型儲存目錄（例如：`models/`）
- [ ] 3.2 儲存訓練好的模型（使用 joblib，檔名：`spam_logreg_model.joblib`）
- [ ] 3.3 儲存 vectorizer（使用 joblib，檔名：`spam_tfidf_vectorizer.joblib`）
- [ ] 3.4 儲存模型元資料（label mapping JSON，檔名：`spam_label_mapping.json`）
  - [ ] 儲存 positive label（預設 "spam"）
  - [ ] 儲存 negative label（預設 "ham"）

## 4. 測試
- [ ] 4.1 撰寫單元測試
  - [ ] 測試 normalize_text 函數（各種輸入情況）
  - [ ] 測試 infer_cols 函數（不同欄位名稱）
  - [ ] 測試 label_to_int 函數（不同標籤格式）
- [ ] 4.2 測試模型訓練流程
  - [ ] 確保模型能成功訓練
  - [ ] 確保模型達到基本性能要求（>85% accuracy）
  - [ ] 確保模型檔案正確儲存

## 5. 文件
- [ ] 5.1 撰寫模型訓練腳本的使用說明
- [ ] 5.2 記錄模型訓練參數和性能指標

