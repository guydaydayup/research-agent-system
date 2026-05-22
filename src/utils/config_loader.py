"""
配置加载器 - 支持YAML配置文件和环境变量
"""

import os
import yaml
from typing import Dict, Any, Optional

from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_CONFIG_PATH = "config/config.yaml"


class ConfigLoader:
    """配置加载器"""

    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or DEFAULT_CONFIG_PATH
        self._config: Optional[Dict[str, Any]] = None

    def load(self) -> Dict[str, Any]:
        """加载配置"""
        if self._config is not None:
            return self._config

        # 加载YAML配置文件
        config = self._load_yaml(self.config_path)

        # 加载.env环境变量覆盖
        self._load_env_overrides(config)

        self._config = config
        logger.info(f"配置加载完成 | path={self.config_path}")
        return config

    def _load_yaml(self, path: str) -> Dict[str, Any]:
        """加载YAML文件"""
        if not os.path.exists(path):
            logger.warning(f"配置文件不存在: {path}，使用默认配置")
            return self._default_config()

        try:
            with open(path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
                return config or {}
        except Exception as e:
            logger.error(f"配置文件加载失败: {e}")
            return self._default_config()

    def _load_env_overrides(self, config: Dict[str, Any]):
        """从环境变量加载覆盖配置"""
        # OpenAI配置
        if os.getenv("OPENAI_API_KEY"):
            config.setdefault("llm", {})["api_key"] = "${OPENAI_API_KEY}"
        if os.getenv("OPENAI_BASE_URL"):
            config.setdefault("llm", {})["base_url"] = os.getenv("OPENAI_BASE_URL")
        if os.getenv("OPENAI_MODEL"):
            config.setdefault("llm", {})["model"] = os.getenv("OPENAI_MODEL")

    @staticmethod
    def _default_config() -> Dict[str, Any]:
        """默认配置"""
        return {
            "llm": {
                "provider": "openai",
                "model": "gpt-4o",
                "api_key": "${OPENAI_API_KEY}",
                "base_url": "https://api.openai.com/v1",
                "temperature": 0.3,
                "max_tokens": 8192,
            },
            "chain_reasoning": {
                "max_context_length": 32000,
                "max_reasoning_rounds": 5,
                "enable_self_reflection": True,
            },
            "pipeline": {
                "mode": "sequential",
                "output_dir": "output",
            }
        }
