## ADDED Requirements

### Requirement: 資料讀取與預處理
系統 SHALL 能夠讀取 CSV 資料集並進行預處理，將原始文字資料轉換為模型可用的格式。

#### Scenario: 成功讀取資料集
- **WHEN** 系統載入 `datasets/sms_spam_no_header.csv`
- **THEN** 資料被正確解析為標籤欄位和訊息內容欄位
- **AND** 資料集統計資訊被計算（總數、ham/spam 數量、類別分布）

#### Scenario: 資料清理與標準化
- **WHEN** 原始文字資料經過預處理（normalize_text 函數）
- **THEN** 文字被轉換為小寫
- **AND** URL 被替換為 `<URL>`（匹配 https://、http://、www.）
- **AND** 電子郵件被替換為 `<EMAIL>`（匹配標準電子郵件格式）
- **AND** 電話號碼被替換為 `<PHONE>`（匹配國際電話格式）
- **AND** 數字序列被替換為 `<NUM>`（可選，依據 keep_numbers 參數）
- **AND** 移除所有非字母數字和空白字元（保留已插入的標籤如 <URL>）
- **AND** 多個連續空白字元被合併為單一空白
- **AND** 移除首尾空白字元

### Requirement: 欄位自動推斷
系統 SHALL 能夠自動推斷 CSV 檔案中的標籤欄位和文字欄位。

#### Scenario: 自動推斷標籤欄位
- **WHEN** 資料集載入完成
- **THEN** 系統嘗試自動推斷標籤欄位（尋找 "label", "target", "col_0" 等關鍵字）
- **AND** 如未找到匹配欄位，預設為第一欄

#### Scenario: 自動推斷文字欄位
- **WHEN** 資料集載入完成
- **THEN** 系統嘗試自動推斷文字欄位（尋找 "text", "message", "text_clean", "col_1" 等關鍵字）
- **AND** 如未找到匹配欄位，預設為最後一欄

### Requirement: 文字向量化
系統 SHALL 使用 TF-IDF 將文字資料轉換為數值特徵向量，供機器學習模型使用。

#### Scenario: 特徵提取
- **WHEN** 文字資料準備完成
- **THEN** 使用 TF-IDF 向量化器提取特徵
- **AND** 特徵向量維度適合模型訓練
- **AND** 常見停用詞被過濾（如可選功能）

### Requirement: 模型訓練
系統 SHALL 訓練垃圾郵件分類模型，能夠區分 ham（正常郵件）和 spam（垃圾郵件）。

#### Scenario: 模型訓練成功
- **WHEN** 訓練資料準備完成並啟動訓練
- **THEN** 模型成功訓練並儲存
- **AND** 模型在測試集上達到可接受的準確度（>85%）
- **AND** 模型檔案被儲存到指定目錄

#### Scenario: 資料分割
- **WHEN** 訓練流程啟動
- **THEN** 資料被分割為訓練集和測試集
- **AND** 使用 stratify 保持類別分布
- **AND** 使用 random_state 確保可重現性

#### Scenario: 模型評估
- **WHEN** 模型訓練完成
- **THEN** 計算並顯示準確度（Accuracy）
- **AND** 計算並顯示精確率（Precision）
- **AND** 計算並顯示召回率（Recall）
- **AND** 計算並顯示 F1 分數

### Requirement: 標籤轉換
系統 SHALL 能夠將字串標籤轉換為數值標籤。

#### Scenario: 標籤轉換為整數
- **WHEN** 字串標籤需要轉換為數值
- **THEN** 標籤被轉換為整數（0=negative, 1=positive）
- **AND** 支援可配置的 positive label（預設 "spam"）

### Requirement: 模型儲存
系統 SHALL 將訓練好的模型、向量化器和元資料儲存到檔案系統。

#### Scenario: 儲存模型檔案
- **WHEN** 模型訓練完成
- **THEN** 模型被儲存為 `spam_logreg_model.joblib`
- **AND** 向量化器被儲存為 `spam_tfidf_vectorizer.joblib`
- **AND** 模型元資料被儲存為 `spam_label_mapping.json`
- **AND** 所有檔案儲存在指定的模型目錄（例如：`models/`）

#### Scenario: 模型元資料儲存
- **WHEN** 模型儲存
- **THEN** 儲存 positive label（預設 "spam"）
- **AND** 儲存 negative label（預設 "ham"）
- **AND** 元資料格式為 JSON

