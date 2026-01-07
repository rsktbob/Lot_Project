"""
文字處理工具函數
包含文字標準化和欄位推斷功能
"""
import re
from typing import Tuple
import pandas as pd

# 正則表達式模式
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w\.-]+@[\w\.-]+\.[a-zA-Z]{2,}\b")
PHONE_RE = re.compile(r"\b(?:\+?\d[\d\-\s]{7,}\d)\b")


def normalize_text(text: str, keep_numbers: bool = False) -> str:
    """
    標準化文字資料
    
    將 URL、EMAIL、PHONE、NUM 替換為標籤，並進行基本清理
    
    Args:
        text: 原始文字
        keep_numbers: 是否保留數字（False 時將數字替換為 <NUM>）
    
    Returns:
        標準化後的文字
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    
    # 轉換為小寫
    t = text.lower()
    
    # 替換 URL
    t = URL_RE.sub("<URL>", t)
    
    # 替換 EMAIL
    t = EMAIL_RE.sub("<EMAIL>", t)
    
    # 替換 PHONE
    t = PHONE_RE.sub("<PHONE>", t)
    
    # 替換數字（可選）
    if not keep_numbers:
        t = re.sub(r"\d+", "<NUM>", t)
    
    # 移除所有非字母數字和空白字元（保留已插入的標籤如 <URL>）
    # 只保留字母、數字、空白和 < > 符號
    t = re.sub(r"[^\w\s<>]", " ", t)
    
    # 合併多個連續空白字元為單一空白
    t = re.sub(r"\s+", " ", t)
    
    # 移除首尾空白
    t = t.strip()
    
    return t


def infer_cols(df: pd.DataFrame) -> Tuple[str, str]:
    """
    自動推斷資料框中的標籤欄位和文字欄位
    
    Args:
        df: 資料框
    
    Returns:
        (label_col, text_col): 標籤欄位名稱和文字欄位名稱
    """
    cols = list(df.columns)
    
    # 尋找標籤欄位候選（label, target, col_0）
    label_candidates = [c for c in cols if c.lower() in ("label", "target", "col_0")]
    
    # 尋找文字欄位候選（text, message, text_clean, col_1）
    text_candidates = [c for c in cols if c.lower() in ("text", "message", "text_clean", "col_1")]
    
    # 如果找到候選，使用第一個；否則使用預設
    label = label_candidates[0] if label_candidates else cols[0]
    text = text_candidates[0] if text_candidates else cols[-1]
    
    return label, text


def label_to_int(series: pd.Series, pos_label: str = "spam") -> pd.Series:
    """
    將字串標籤轉換為整數標籤
    
    Args:
        series: 字串標籤序列
        pos_label: 正標籤（預設 "spam"）
    
    Returns:
        整數標籤序列（0=negative, 1=positive）
    """
    s = series.astype(str).str.lower()
    return (s == pos_label.lower()).astype(int)

