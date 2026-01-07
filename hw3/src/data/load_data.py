"""
資料載入模組
"""
import pandas as pd
from src.utils.text_processing import infer_cols


def load_dataset(file_path: str) -> pd.DataFrame:
    """
    載入 CSV 資料集
    
    Args:
        file_path: CSV 檔案路徑
    
    Returns:
        載入的資料框
    """
    # 讀取無標題的 CSV（使用 header=None）
    df = pd.read_csv(file_path, header=None)
    
    # 為無標題的 CSV 設定欄位名稱（預設：col_0, col_1）
    if df.columns[0] == 0:
        df.columns = ['col_0', 'col_1']
    
    return df


def preprocess_dataset(df: pd.DataFrame, label_col: str = None, text_col: str = None) -> tuple:
    """
    預處理資料集（僅提取標籤和文字，不進行標準化）
    
    標準化應在訓練時對整個資料集統一進行，以保持一致性
    
    Args:
        df: 原始資料框
        label_col: 標籤欄位名稱（None 時自動推斷）
        text_col: 文字欄位名稱（None 時自動推斷）
    
    Returns:
        (X, y): 文字資料序列和標籤序列（未標準化）
    """
    # 自動推斷欄位（如未指定）
    if label_col is None or text_col is None:
        inferred_label, inferred_text = infer_cols(df)
        label_col = label_col or inferred_label
        text_col = text_col or inferred_text
    
    # 提取標籤和文字
    y = df[label_col]
    X = df[text_col].astype(str).fillna("")
    
    return X, y

