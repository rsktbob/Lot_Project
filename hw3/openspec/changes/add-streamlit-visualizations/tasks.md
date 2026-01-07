## 1. Streamlit 應用程式基礎設定
- [ ] 1.1 建立 Streamlit 應用主程式（`app/streamlit_app.py`）
- [ ] 1.2 設定頁面配置（st.set_page_config，title: "Spam Classifier — Visualizations", layout: "wide"）
- [ ] 1.3 建立主標題與副標題
- [ ] 1.4 建立時間戳記工具函數（ts 函數，如需要）

## 2. 側邊欄功能
- [ ] 2.1 實作資料集掃描功能（list_datasets 函數，掃描 datasets 和 datasets/processed 目錄）
- [ ] 2.2 建立資料集選擇下拉選單
- [ ] 2.3 實作欄位自動推斷功能（infer_cols 函數，與訓練模組共用或獨立實作）
- [ ] 2.4 建立標籤欄位和文字欄位選擇下拉選單
- [ ] 2.5 建立模型目錄輸入框（預設："models"）
- [ ] 2.6 建立測試集比例滑桿（0.1-0.4，預設 0.2）
- [ ] 2.7 建立隨機種子輸入框（預設：42）
- [ ] 2.8 建立決策閾值滑桿（0.1-0.9，預設 0.5）

## 3. 資料讀取與快取
- [ ] 3.1 實作資料集讀取功能（load_csv 函數，使用 @st.cache_data 快取）
- [ ] 3.2 實作模型載入功能（load_artifacts 函數，使用 @st.cache_resource 快取）
  - [ ] 載入 vectorizer
  - [ ] 載入分類模型
  - [ ] 載入 label mapping JSON（如存在）
  - [ ] 處理模型檔案不存在的情況

## 4. 資料概覽視覺化
- [ ] 4.1 實作類別分布長條圖（使用 st.bar_chart）
- [ ] 4.2 實作文字標準化替換統計表格
  - [ ] 統計 <URL>、<EMAIL>、<PHONE>、<NUM> 出現次數
  - [ ] 使用 st.table 顯示統計結果

## 5. Top Tokens 視覺化
- [ ] 5.1 實作詞彙頻率統計功能（token_topn 函數）
  - [ ] 使用 Counter 計算詞頻
  - [ ] 支援 Top-N 詞彙選擇（滑桿：10-40，預設 20）
- [ ] 5.2 實作各類別頂部詞彙並排顯示
  - [ ] 使用 st.columns 建立兩欄布局
  - [ ] 為每個類別（ham/spam）分別顯示詞彙長條圖
  - [ ] 使用 seaborn barplot，viridis 配色方案
  - [ ] 處理無詞彙情況（顯示資訊訊息）

## 6. 模型性能視覺化
- [ ] 6.1 實作模型檔案檢查（檢查 vectorizer 和 model 是否存在）
- [ ] 6.2 實作標籤轉換功能（label_to_int 函數，與訓練模組共用或獨立實作）
- [ ] 6.3 實作資料分割與預測（在測試集上計算機率）
- [ ] 6.4 實作混淆矩陣顯示
  - [ ] 計算混淆矩陣（confusion_matrix）
  - [ ] 建立 DataFrame（index: true_0/true_1, columns: pred_0/pred_1）
  - [ ] 使用 st.dataframe 顯示
- [ ] 6.5 實作 ROC 曲線與 AUC
  - [ ] 計算 ROC 曲線（roc_curve）
  - [ ] 計算 AUC（auc）
  - [ ] 繪製圖表（包含對角參考線）
  - [ ] 圖例顯示 AUC 值
- [ ] 6.6 實作 Precision-Recall 曲線
  - [ ] 計算 PR 曲線（precision_recall_curve）
  - [ ] 使用 PrecisionRecallDisplay 繪製
  - [ ] 與 ROC 曲線並排顯示（兩個子圖）
- [ ] 6.7 實作閾值掃描表格
  - [ ] 對多個閾值（0.3-0.8，11 個點）計算指標
  - [ ] 計算每個閾值的 precision、recall、F1
  - [ ] 使用 st.dataframe 顯示表格

## 7. 即時推論功能
- [ ] 7.1 實作文字標準化功能（normalize_text 函數，與訓練模組共用或獨立實作）
- [ ] 7.2 建立即時推論頁面區塊
- [ ] 7.3 實作快速範例按鈕
  - [ ] 建立兩個範例按鈕（spam example、ham example）
  - [ ] 使用 st.columns 並排顯示
  - [ ] 使用 session_state 管理輸入文字
- [ ] 7.4 實作文字輸入框（st.text_area）
  - [ ] 綁定到 session_state
  - [ ] 支援範例按鈕自動填入
- [ ] 7.5 實作預測功能
  - [ ] 文字標準化（normalize_text）
  - [ ] 顯示標準化後文字（st.expander，預設收合）
  - [ ] 向量化並預測機率
  - [ ] 顯示分類結果（格式：`Prediction: label | spam-prob = 0.XXXX (threshold = 0.XX)`）
- [ ] 7.6 實作機率視覺化長條圖
  - [ ] 建立水平長條圖（barh）
  - [ ] 顏色依據預測結果（spam 紅色 #d62728，ham 藍色 #1f77b4）
  - [ ] 添加閾值標記（黑色虛線）
  - [ ] 顯示機率數值標籤
- [ ] 7.7 處理空輸入情況（顯示資訊訊息）

## 8. 測試與優化
- [ ] 8.1 撰寫單元測試
  - [ ] 測試 token_topn 函數（詞頻計算）
  - [ ] 測試資料集掃描功能
  - [ ] 測試模型載入功能
- [ ] 8.2 測試邊界情況
  - [ ] 空輸入處理
  - [ ] 模型檔案不存在的情況
  - [ ] 資料集格式錯誤的情況
  - [ ] 模型載入失敗的情況
- [ ] 8.3 優化應用程式使用者體驗
  - [ ] 確保圖表清晰可讀
  - [ ] 確保響應式設計（多欄布局正確）
  - [ ] 確保錯誤訊息清晰

## 9. 文件與部署
- [ ] 9.1 更新 requirements.txt（包含 streamlit 相關依賴）
- [ ] 9.2 撰寫 README.md（使用說明、安裝步驟、執行方法）
- [ ] 9.3 準備部署文件（本地執行、Streamlit Cloud 部署指南）

