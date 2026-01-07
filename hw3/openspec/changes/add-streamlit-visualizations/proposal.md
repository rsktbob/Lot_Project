## Why
需要建立 Streamlit 互動式視覺化介面，讓使用者能夠查看資料集統計、模型性能指標，並進行即時推論。這個變更建立在已訓練好的模型基礎上（`train-spam-classifier` 變更），提供完整的視覺化功能。

## What Changes
- 建立 Streamlit 互動式網頁應用程式（wide layout）
- 實作完整的視覺化功能：
  - **資料概覽**：類別分布長條圖、文字標準化替換統計表格
  - **Top Tokens 分析**：各類別頂部詞彙並排長條圖（可調整 Top-N）
  - **模型性能視覺化**：混淆矩陣表格、ROC 曲線（含 AUC）、Precision-Recall 曲線、閾值掃描表格
  - **即時推論**：文字輸入、標準化預覽、預測結果、機率長條圖（含閾值標記）
- 實作側邊欄控制功能（資料集選擇、欄位選擇、模型參數調整、決策閾值調整）
- 實作資料快取機制（@st.cache_data、@st.cache_resource）提升效能
- 實作欄位自動推斷功能（自動識別標籤和文字欄位）

## Impact
- Affected specs: `streamlit-dashboard` (新功能)
- Affected code:
  - Streamlit 應用：`app/streamlit_app.py`
  - 視覺化工具函數（如需要）
- Dependencies: 
  - streamlit
  - scikit-learn (用於評估指標)
  - pandas
  - numpy
  - matplotlib/seaborn (視覺化)
  - joblib (載入模型)
- Prerequisites:
  - 需要已完成 `train-spam-classifier` 變更
  - 模型檔案必須存在於 `models/` 目錄

