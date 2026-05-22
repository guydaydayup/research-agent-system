"""
数据解析运算Agent - 数据处理层
替代人工科研数据操作，完成数据清洗、计算、建模
"""

import json
import os
from typing import Dict, Any, List, Optional

import pandas as pd
import numpy as np

from src.core.base_agent import BaseAgent, AgentInput, AgentOutput
from src.core.llm_engine import LLMEngine, LLMMessage
from src.prompts.data_prompts import DataPrompts
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataAnalysisAgent(BaseAgent):
    """
    数据解析运算Agent
    
    核心功能：
    - 解析文献图表数据
    - 导入并清洗实验数据
    - 科研指标统计与计算
    - 异常值检测与校验
    """

    def __init__(self, llm_engine: LLMEngine, config: Optional[Dict[str, Any]] = None):
        super().__init__("data_analysis_agent", llm_engine, config)
        self.supported_formats = self.config.get("supported_formats", ["csv", "xlsx", "json"])
        self.auto_normalize = self.config.get("auto_normalize", True)
        self.outlier_detection = self.config.get("outlier_detection", True)
        self.prompts = DataPrompts()

    def validate_input(self, agent_input: AgentInput) -> bool:
        return True  # 数据分析可处理空输入

    def get_name(self) -> str:
        return self.name

    def _load_data(self, file_path: str) -> Optional[pd.DataFrame]:
        """加载数据文件"""
        try:
            ext = os.path.splitext(file_path)[1].lower()
            if ext == ".csv":
                return pd.read_csv(file_path)
            elif ext in (".xlsx", ".xls"):
                return pd.read_excel(file_path)
            elif ext == ".json":
                return pd.read_json(file_path)
            else:
                logger.warning(f"不支持的文件格式: {ext}")
                return None
        except Exception as e:
            logger.error(f"数据加载失败: {file_path} | error={e}")
            return None

    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """数据清洗"""
        original_size = len(df)
        
        # 去除全空行
        df = df.dropna(how='all')
        
        # 去除重复行
        df = df.drop_duplicates()
        
        # 填充数值列的缺失值（用中位数）
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            median_val = df[col].median()
            if pd.notna(median_val):
                df[col] = df[col].fillna(median_val)
        
        cleaned_size = len(df)
        logger.info(f"数据清洗完成 | original={original_size} | cleaned={cleaned_size}")
        return df

    def _detect_outliers(self, df: pd.DataFrame) -> Dict[str, List[int]]:
        """IQR异常值检测"""
        outliers = {}
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            
            outlier_indices = df[(df[col] < lower) | (df[col] > upper)].index.tolist()
            if outlier_indices:
                outliers[col] = outlier_indices
        
        logger.info(f"异常值检测完成 | outlier_columns={len(outliers)}")
        return outliers

    def _statistical_analysis(self, df: pd.DataFrame) -> Dict[str, Any]:
        """统计分析"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        stats = {
            "descriptive": {},
            "correlation": {},
            "data_shape": list(df.shape),
            "column_types": {col: str(dtype) for col, dtype in df.dtypes.items()},
        }
        
        # 描述性统计
        if len(numeric_cols) > 0:
            desc = df[numeric_cols].describe().to_dict()
            stats["descriptive"] = desc
            
            # 相关性分析
            if len(numeric_cols) >= 2:
                corr = df[numeric_cols].corr().to_dict()
                stats["correlation"] = corr
        
        logger.info(f"统计分析完成 | numeric_columns={len(numeric_cols)}")
        return stats

    def _llm_data_interpretation(
        self,
        df: pd.DataFrame,
        stats: Dict[str, Any],
        research_topic: str
    ) -> str:
        """使用LLM解读数据"""
        data_summary = f"数据维度: {df.shape}\n列名: {list(df.columns)}\n"
        data_summary += f"\n描述性统计:\n{json.dumps(stats.get('descriptive', {}), ensure_ascii=False, indent=2)[:2000]}"

        prompt = self.prompts.build_interpretation_prompt(data_summary, research_topic)

        return self.llm.simple_chat(
            system_prompt=self.prompts.get_system_prompt(),
            user_message=prompt
        )

    def execute(self, agent_input: AgentInput) -> AgentOutput:
        """
        执行数据解析运算
        
        流程：
        1. 加载用户数据文件（如有）
        2. 数据清洗
        3. 异常值检测
        4. 统计分析
        5. LLM数据解读
        """
        research_topic = agent_input.data.get("research_topic", "")
        data_files = agent_input.data.get("data_files", [])
        literature_data = agent_input.data.get("literature_data", [])

        logger.info(f"数据解析Agent开始执行 | topic={research_topic} | files={data_files}")

        all_results = {}
        processed_data = {}

        # 处理用户上传的数据文件
        for file_path in data_files:
            df = self._load_data(file_path)
            if df is not None:
                df = self._clean_data(df)
                
                if self.outlier_detection:
                    outliers = self._detect_outliers(df)
                    processed_data[file_path] = {
                        "shape": list(df.shape),
                        "columns": list(df.columns),
                        "outliers": outliers,
                    }
                
                stats = self._statistical_analysis(df)
                all_results[file_path] = stats

        # 处理文献中提取的数据
        if literature_data:
            lit_data_summary = self._summarize_literature_data(literature_data)
            all_results["literature_extracted_data"] = lit_data_summary

        # LLM数据解读
        interpretation = ""
        if all_results:
            interpretation = self._llm_data_interpretation(
                pd.DataFrame(), all_results, research_topic
            )

        result = {
            "analysis_data": all_results,
            "processed_data": processed_data,
            "data_interpretation": interpretation,
            "files_processed": len(data_files),
            "research_topic": research_topic,
        }

        logger.info(f"数据解析Agent完成 | files_processed={len(data_files)}")

        return AgentOutput(
            success=True,
            result=result,
            message=f"完成{len(data_files)}个数据文件的分析",
            artifacts=[]
        )

    def _summarize_literature_data(self, literature_data: List[Dict]) -> Dict[str, Any]:
        """汇总文献中提取的数据"""
        summary = {
            "total_papers": len(literature_data),
            "methods_mentioned": [],
            "key_findings": [],
        }
        for paper in literature_data:
            if paper.get("research_method"):
                summary["methods_mentioned"].append(paper["research_method"])
            if paper.get("core_conclusion"):
                summary["key_findings"].append(paper["core_conclusion"])
        return summary
