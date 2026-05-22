"""
LLM引擎模块 - 统一大模型调用接口
支持OpenAI、智谱、自定义端点等多种LLM后端
"""

import os
import json
import time
from typing import Optional, Dict, Any, List, Generator
from dataclasses import dataclass, field

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class LLMMessage:
    """LLM消息封装"""
    role: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    """LLM响应封装"""
    content: str
    model: str
    usage: Dict[str, int] = field(default_factory=dict)
    finish_reason: str = ""
    latency_ms: float = 0.0
    raw_response: Optional[Dict] = None


class LLMEngine:
    """
    统一LLM调用引擎
    
    功能：
    - 支持多种LLM后端（OpenAI兼容接口）
    - 自动重试与错误处理
    - Token用量统计
    - 流式/非流式输出
    - 上下文窗口管理
    """

    def __init__(self, config: Dict[str, Any]):
        """
        初始化LLM引擎
        
        Args:
            config: LLM配置字典，包含provider, model, api_key, base_url等
        """
        self.provider = config.get("provider", "openai")
        self.model = config.get("model", "gpt-4o")
        self.temperature = config.get("temperature", 0.3)
        self.max_tokens = config.get("max_tokens", 8192)
        self.timeout = config.get("timeout", 120)

        # 解析API密钥（支持环境变量引用）
        api_key = config.get("api_key", "")
        if api_key.startswith("${") and api_key.endswith("}"):
            env_var = api_key[2:-1]
            api_key = os.getenv(env_var, "")

        base_url = config.get("base_url", "https://api.openai.com/v1")

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=self.timeout
        )
        self._total_tokens_used = 0
        self._total_calls = 0

        logger.info(f"LLM引擎初始化完成 | provider={self.provider} | model={self.model}")

    @property
    def total_tokens_used(self) -> int:
        return self._total_tokens_used

    @property
    def total_calls(self) -> int:
        return self._total_calls

    def _build_messages(self, messages: List[LLMMessage]) -> List[Dict[str, str]]:
        """将LLMMessage列表转换为API格式"""
        return [{"role": msg.role, "content": msg.content} for msg in messages]

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=30))
    def chat(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> LLMResponse:
        """
        非流式对话调用
        
        Args:
            messages: 消息列表
            temperature: 采样温度（可选，覆盖默认值）
            max_tokens: 最大生成token数（可选）
            
        Returns:
            LLMResponse对象
        """
        start_time = time.time()
        api_messages = self._build_messages(messages)

        logger.debug(f"LLM调用 | model={self.model} | messages_count={len(api_messages)}")

        response = self.client.chat.completions.create(
            model=self.model,
            messages=api_messages,
            temperature=temperature or self.temperature,
            max_tokens=max_tokens or self.max_tokens,
            **kwargs
        )

        latency = (time.time() - start_time) * 1000
        content = response.choices[0].message.content or ""
        usage = {
            "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
            "completion_tokens": response.usage.completion_tokens if response.usage else 0,
            "total_tokens": response.usage.total_tokens if response.usage else 0,
        }

        self._total_tokens_used += usage["total_tokens"]
        self._total_calls += 1

        logger.info(
            f"LLM响应完成 | latency={latency:.0f}ms | "
            f"tokens={usage['total_tokens']} | total_tokens={self._total_tokens_used}"
        )

        return LLMResponse(
            content=content,
            model=response.model,
            usage=usage,
            finish_reason=response.choices[0].finish_reason or "",
            latency_ms=latency,
            raw_response=response.model_dump() if hasattr(response, 'model_dump') else None
        )

    def chat_stream(
        self,
        messages: List[LLMMessage],
        temperature: Optional[float] = None,
        **kwargs
    ) -> Generator[str, None, None]:
        """
        流式对话调用
        
        Yields:
            str: 逐步生成的文本片段
        """
        api_messages = self._build_messages(messages)

        logger.debug(f"LLM流式调用 | model={self.model}")

        stream = self.client.chat.completions.create(
            model=self.model,
            messages=api_messages,
            temperature=temperature or self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
            **kwargs
        )

        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def simple_chat(self, system_prompt: str, user_message: str) -> str:
        """
        简化对话接口
        
        Args:
            system_prompt: 系统提示词
            user_message: 用户消息
            
        Returns:
            str: 模型回复文本
        """
        messages = [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_message)
        ]
        response = self.chat(messages)
        return response.content

    def get_stats(self) -> Dict[str, Any]:
        """获取引擎使用统计"""
        return {
            "provider": self.provider,
            "model": self.model,
            "total_calls": self._total_calls,
            "total_tokens_used": self._total_tokens_used,
        }
