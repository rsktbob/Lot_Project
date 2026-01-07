## ADDED Requirements

### Requirement: Streamlit 應用程式基礎
系統 SHALL 提供 Streamlit 互動式網頁應用程式，用於展示資料分析和模型推論。

#### Scenario: 應用程式配置
- **WHEN** Streamlit 應用程式啟動
- **THEN** 頁面標題設定為 "Spam Classifier — Visualizations"
- **AND** 頁面布局設定為 "wide"（寬版布局）
- **AND** 主標題顯示 "Spam/Ham Classifier — Phase 4 Visualizations"
- **AND** 副標題顯示 "Interactive dashboard for data distribution, token patterns, and model performance"

#### Scenario: 資料集讀取與快取
- **WHEN** 系統載入 CSV 資料集
- **THEN** 使用 @st.cache_data 裝飾器快取資料集
- **AND** 避免重複讀取相同檔案，提升載入速度
- **AND** 不顯示載入動畫（show_spinner=False）

#### Scenario: 模型載入與快取
- **WHEN** 系統載入模型檔案（vectorizer 和 classifier）
- **THEN** 使用 @st.cache_resource 裝飾器快取模型物件
- **AND** 避免重複載入模型，提升回應速度
- **AND** 不顯示載入動畫（show_spinner=False）
- **AND** 載入 label mapping JSON（如存在）

### Requirement: 側邊欄控制功能
系統 SHALL 提供側邊欄控制介面，允許使用者調整資料集、欄位和模型參數。

#### Scenario: 側邊欄資料與模型設定
- **WHEN** 使用者查看側邊欄
- **THEN** 側邊欄標題顯示 "Inputs"
- **AND** 提供資料集選擇下拉選單（從 datasets 目錄和 datasets/processed 目錄掃描 CSV 檔案）
- **AND** 自動推斷標籤欄位和文字欄位（可手動選擇）
- **AND** 提供模型目錄輸入框（預設值："models"）
- **AND** 提供測試集比例滑桿（範圍 0.1-0.4，預設 0.2，步長 0.05）
- **AND** 提供隨機種子輸入框（預設值：42）
- **AND** 提供決策閾值滑桿（範圍 0.1-0.9，預設 0.5，步長 0.01）

#### Scenario: 欄位自動推斷
- **WHEN** 資料集載入完成
- **THEN** 系統嘗試自動推斷標籤欄位（尋找 "label", "target", "col_0" 等關鍵字）
- **AND** 系統嘗試自動推斷文字欄位（尋找 "text", "message", "text_clean", "col_1" 等關鍵字）
- **AND** 如未找到匹配欄位，標籤欄位預設為第一欄，文字欄位預設為最後一欄
- **AND** 使用者可手動從所有欄位中選擇標籤和文字欄位

### Requirement: 資料概覽視覺化
系統 SHALL 提供資料集的統計資訊和視覺化，幫助使用者了解資料分布。

#### Scenario: 類別分布長條圖
- **WHEN** 使用者查看資料概覽頁面
- **THEN** 系統顯示類別分布長條圖（使用 Streamlit 的 bar_chart）
- **AND** 圖表顯示每個類別（ham/spam）的數量
- **AND** 類別按字母順序排序（sort_index）
- **AND** 圖表包含清楚標籤和數值

#### Scenario: 文字標準化替換統計
- **WHEN** 使用者查看資料概覽頁面
- **THEN** 系統統計並顯示文字清理過程中的替換統計
- **AND** 統計包含 <URL>、<EMAIL>、<PHONE>、<NUM> 的替換次數
- **AND** 以表格形式顯示替換統計（DataFrame，欄位：count）
- **AND** 說明這些是「cleaned text 中近似替換」的統計

### Requirement: Top Tokens 視覺化
系統 SHALL 提供各類別頂部詞彙的視覺化分析。

#### Scenario: 各類別頂部詞彙分析
- **WHEN** 使用者查看「Top Tokens by Class」頁面
- **THEN** 系統允許使用者選擇 Top-N 詞彙數量（滑桿，範圍 10-40，預設 20）
- **AND** 為每個類別（ham 和 spam）分別計算並顯示頂部詞彙
- **AND** 使用並排顯示（兩欄布局）展示兩個類別的詞彙
- **AND** 每個類別顯示長條圖（barplot），X 軸為頻率，Y 軸為詞彙
- **AND** 使用 viridis 配色方案
- **AND** 圖表清楚標註類別名稱

#### Scenario: 處理無詞彙情況
- **WHEN** 某個類別的資料中沒有找到詞彙
- **THEN** 系統顯示資訊訊息（"No tokens found."）
- **AND** 不顯示圖表

### Requirement: 模型性能視覺化
系統 SHALL 在 Streamlit 應用程式中展示模型性能指標的可視化圖表。

#### Scenario: 顯示混淆矩陣
- **WHEN** 使用者查看模型性能頁面且模型檔案存在
- **THEN** 系統在測試集上計算混淆矩陣
- **AND** 以資料框（dataframe）形式顯示混淆矩陣
- **AND** 矩陣清楚標示 true_0/true_1（實際類別）和 pred_0/pred_1（預測類別）
- **AND** 包含所有四個值：True Negative, False Positive, False Negative, True Positive

#### Scenario: 顯示 ROC 曲線與 AUC
- **WHEN** 使用者查看模型性能頁面且模型支援機率輸出
- **THEN** 系統計算並顯示 ROC 曲線圖
- **AND** 曲線包含 AUC 值標示（顯示在圖例中，格式為 "AUC=0.XXX"）
- **AND** 圖表包含對角參考線（隨機分類器的表現）
- **AND** 圖表標註 X 軸為 FPR（False Positive Rate），Y 軸為 TPR（True Positive Rate）

#### Scenario: 顯示 Precision-Recall 曲線
- **WHEN** 使用者查看模型性能頁面且模型支援機率輸出
- **THEN** 系統計算並顯示 Precision-Recall 曲線圖
- **AND** 曲線清楚顯示精確率與召回率的關係
- **AND** 圖表與 ROC 曲線並排顯示（兩個子圖）

#### Scenario: 顯示閾值掃描表格
- **WHEN** 使用者查看模型性能頁面
- **THEN** 系統對不同決策閾值（例如 0.3 到 0.8，11 個點）計算評估指標
- **AND** 以表格形式顯示每個閾值對應的 precision、recall、F1 分數
- **AND** 表格包含欄位：threshold, precision, recall, f1
- **AND** 數值以適當的小數位數顯示（建議 3 位小數）

#### Scenario: 模型檔案檢查
- **WHEN** 模型目錄中缺少必要檔案（vectorizer 或 model）
- **THEN** 系統顯示資訊訊息（"Model artifacts not found in 'models/'. Train the model first to enable performance plots."）
- **AND** 不顯示模型性能視覺化
- **AND** 不顯示即時推論功能

### Requirement: 即時推論功能
使用者 SHALL 能夠在 Streamlit 應用程式中輸入單封郵件內容，並獲得即時的分類結果與詳細視覺化。

#### Scenario: 成功分類正常郵件
- **WHEN** 使用者輸入正常郵件內容並點擊「Predict」按鈕
- **THEN** 系統顯示分類結果（格式：`Prediction: ham | spam-prob = 0.XXXX (threshold = 0.XX)`）
- **AND** 使用 success 樣式顯示結果訊息
- **AND** 顯示標準化後的文字（在可展開的 expander 中，預設收合）
- **AND** 顯示機率長條圖（horizontal bar），顏色依據預測結果（spam 紅色，ham 藍色）
- **AND** 長條圖包含閾值標記（黑色虛線）
- **AND** 長條圖顯示機率數值標籤（位置在機率值右側）

#### Scenario: 成功分類垃圾郵件
- **WHEN** 使用者輸入垃圾郵件內容並點擊「Predict」按鈕
- **THEN** 系統顯示分類結果為 "spam"
- **AND** 顯示 spam 機率值
- **AND** 機率長條圖使用紅色標示（#d62728）
- **AND** 顯示標準化後的文字

#### Scenario: 快速範例輸入
- **WHEN** 使用者查看即時推論頁面
- **THEN** 系統提供兩個快速範例按鈕（並排顯示）
- **AND** 點擊「Use spam example」按鈕時，自動填入垃圾郵件範例文字
- **AND** 點擊「Use ham example」按鈕時，自動填入正常郵件範例文字
- **AND** 範例文字自動填入文字輸入框（使用 session_state）

#### Scenario: 處理空輸入
- **WHEN** 使用者未輸入任何內容或輸入僅包含空白字元並點擊「Predict」
- **THEN** 系統顯示資訊訊息（"Please enter a non-empty message."）
- **AND** 不執行分類預測
- **AND** 不顯示結果或圖表

### Requirement: 響應式設計與多欄布局
系統 SHALL 使用多欄布局提升使用者體驗。

#### Scenario: 響應式設計與多欄布局
- **WHEN** 應用程式顯示內容
- **THEN** 使用 Streamlit columns 功能進行多欄布局
- **AND** 資料概覽部分使用兩欄布局（類別分布、替換統計）
- **AND** Top Tokens 部分使用兩欄布局（ham 和 spam 並排顯示）
- **AND** ROC/PR 曲線並排顯示（兩個子圖）
- **AND** 快速範例按鈕使用兩欄布局

