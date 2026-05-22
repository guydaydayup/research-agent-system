"""
数据Schema定义 - 使用Pydantic定义数据模型
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from enum import Enum


class TaskStatus(str, Enum):
    """任务状态"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class LiteraturePaper(BaseModel):
    """文献数据模型"""
    title: str = Field(..., description="文献标题")
    authors: List[str] = Field(default_factory=list, description="作者列表")
    published: str = Field(default="", description="发表日期")
    url: str = Field(default="", description="文献链接")
    abstract: str = Field(default="", description="摘要")
    research_method: str = Field(default="", description="研究方法")
    key_data: List[str] = Field(default_factory=list, description="关键数据")
    core_conclusion: str = Field(default="", description="核心结论")
    innovation: str = Field(default="", description="创新点")
    limitations: str = Field(default="", description="局限性")
    quality_score: float = Field(default=0.5, description="质量评分 0-1")


class DataAnalysisResult(BaseModel):
    """数据分析结果模型"""
    file_path: str = Field(default="", description="数据文件路径")
    data_shape: List[int] = Field(default_factory=list, description="数据维度")
    descriptive_stats: Dict[str, Any] = Field(default_factory=dict, description="描述性统计")
    correlation: Dict[str, Any] = Field(default_factory=dict, description="相关性分析")
    outliers: Dict[str, List[int]] = Field(default_factory=dict, description="异常值")
    interpretation: str = Field(default="", description="LLM数据解读")


class ReasoningResult(BaseModel):
    """推理结果模型"""
    task_type: str = Field(..., description="推理类型")
    conclusion: str = Field(default="", description="推理结论")
    confidence: float = Field(default=0.0, description="置信度")
    reasoning_rounds: int = Field(default=0, description="推理轮数")
    key_findings: List[str] = Field(default_factory=list, description="核心发现")
    gaps: List[str] = Field(default_factory=list, description="发现的漏洞")


class ResearchReport(BaseModel):
    """科研报告模型"""
    title: str = Field(..., description="报告标题")
    research_topic: str = Field(..., description="研究主题")
    content: str = Field(default="", description="报告内容")
    format: str = Field(default="markdown", description="输出格式")
    word_count: int = Field(default=0, description="字数")
    generated_at: str = Field(default="", description="生成时间")


class PipelineTask(BaseModel):
    """流水线任务模型"""
    task_id: str = Field(default="", description="任务ID")
    research_topic: str = Field(..., description="研究主题")
    literature_keywords: List[str] = Field(default_factory=list, description="文献关键词")
    data_files: List[str] = Field(default_factory=list, description="数据文件")
    output_format: str = Field(default="markdown", description="输出格式")
    status: TaskStatus = Field(default=TaskStatus.PENDING, description="任务状态")
