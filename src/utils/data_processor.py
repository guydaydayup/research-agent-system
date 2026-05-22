"""
数据处理器 - 科研数据清洗、转换、统计
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple

from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataProcessor:
    """科研数据处理器"""

    @staticmethod
    def normalize(df: pd.DataFrame, method: str = "minmax") -> pd.DataFrame:
        """数据归一化"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        result = df.copy()

        for col in numeric_cols:
            if method == "minmax":
                min_val = result[col].min()
                max_val = result[col].max()
                if max_val != min_val:
                    result[col] = (result[col] - min_val) / (max_val - min_val)
            elif method == "zscore":
                mean_val = result[col].mean()
                std_val = result[col].std()
                if std_val != 0:
                    result[col] = (result[col] - mean_val) / std_val

        return result

    @staticmethod
    def describe_data(df: pd.DataFrame) -> Dict[str, Any]:
        """数据描述统计"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        stats = {}

        for col in numeric_cols:
            stats[col] = {
                "mean": float(df[col].mean()),
                "std": float(df[col].std()),
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "median": float(df[col].median()),
                "q25": float(df[col].quantile(0.25)),
                "q75": float(df[col].quantile(0.75)),
                "missing": int(df[col].isna().sum()),
            }

        return stats

    @staticmethod
    def correlation_matrix(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """计算相关性矩阵"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) < 2:
            return {}

        corr = df[numeric_cols].corr()
        return corr.to_dict()

    @staticmethod
    def detect_outliers_iqr(
        df: pd.DataFrame,
        threshold: float = 1.5
    ) -> Dict[str, List[int]]:
        """IQR异常值检测"""
        outliers = {}
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - threshold * IQR
            upper = Q3 + threshold * IQR

            mask = (df[col] < lower) | (df[col] > upper)
            indices = df[mask].index.tolist()
            if indices:
                outliers[col] = indices

        return outliers
