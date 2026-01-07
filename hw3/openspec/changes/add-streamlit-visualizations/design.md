## Context
本變更專注於建立 Streamlit 互動式視覺化介面，用於展示垃圾郵件分類模型的性能分析和即時推論功能。這個變更建立在 `train-spam-classifier` 變更的基礎上，需要已訓練好的模型檔案才能運作。

## Goals / Non-Goals

### Goals
- 建立完整的 Streamlit 互動式視覺化介面
- 提供資料集探索視覺化
- 提供模型性能視覺化（混淆矩陣、ROC、PR 曲線等）
- 提供即時推論功能
- 提供側邊欄控制功能

### Non-Goals
- 不實作模型訓練功能（由 `train-spam-classifier` 變更處理）
- 不實作資料預處理模組（可共用或獨立實作，但不屬於訓練流程）
- 不實作模型版本管理系統
- 不實作使用者認證或權限管理

## Decisions

### Decision: Streamlit 作為前端框架
**理由**：
- Streamlit 專為資料科學應用設計，快速建立互動式介面
- 不需要複雜的前端開發知識
- 原生支援 Python 資料科學工具鏈（pandas, matplotlib 等）

**替代方案**：
- Flask/FastAPI + React：過於複雜，開發時間長
- Gradio：類似 Streamlit，但社群規模較小

### Decision: 使用 matplotlib 和 seaborn 進行視覺化
**理由**：
- matplotlib 提供完整的繪圖功能（ROC、PR 曲線等）
- seaborn 提供美觀的統計圖表（barplot 等）
- 與 Streamlit 整合良好（st.pyplot）
- 參考實作使用相同工具鏈，保持一致

### Decision: 使用 Streamlit session_state 管理使用者輸入
**理由**：
- 允許範例按鈕自動填入文字輸入框
- 保持使用者輸入狀態，提升使用者體驗
- Streamlit 原生支援，無需額外狀態管理

### Decision: 使用 Streamlit 快取機制提升效能
**理由**：
- @st.cache_data 用於快取資料集，避免重複讀取
- @st.cache_resource 用於快取模型物件，避免重複載入
- 顯著提升應用程式回應速度

### Decision: 共用或獨立實作共用函數
**理由**：
- normalize_text、infer_cols、label_to_int 等函數可能在訓練和視覺化中都需要
- 可選擇共用模組（放在 src/utils/）或獨立實作
- 建議共用以保持一致性

**實作建議**：
- 將共用函數放在 `src/utils/` 模組中
- 或直接複製實作到 Streamlit 應用中（如果不需要共用）

## Risks / Trade-offs

### Risk: 模型檔案不存在時應用程式無法運作
**緩解措施**：
- 實作模型檔案檢查功能
- 提供清晰的錯誤訊息
- 提示使用者先完成模型訓練

### Risk: 大量資料時視覺化載入慢
**緩解措施**：
- 使用 Streamlit 快取機制
- 對大資料集實作抽樣顯示
- 使用高效的資料處理工具

### Trade-off: 功能完整性 vs 開發時間
- 選擇：實作完整的視覺化功能（包含 ROC 曲線、PR 曲線、閾值掃描等），確保與參考實作功能一致
- 理由：參考實作已提供完整的視覺化範例，可直接參考實作，減少設計成本

## Migration Plan

### 前提條件
1. 必須先完成 `train-spam-classifier` 變更
2. 模型檔案必須存在於 `models/` 目錄

### 實作步驟
1. 建立 Streamlit 應用程式基礎結構
2. 實作側邊欄控制功能
3. 實作資料讀取與快取
4. 實作資料概覽視覺化
5. 實作 Top Tokens 視覺化
6. 實作模型性能視覺化
7. 實作即時推論功能
8. 測試與優化

## Open Questions
- 共用函數（normalize_text、infer_cols 等）應該放在哪裡？
  - 建議：如果訓練腳本也需要，放在 `src/utils/`；如果僅視覺化需要，放在 Streamlit 應用中

