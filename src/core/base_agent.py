"""
Agent基类 - 所有Agent的抽象基类
定义统一接口、生命周期管理和消息传递协议
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from enum import Enum

from src.core.llm_engine import LLMEngine
from src.utils.logger import get_logger

logger = get_logger(__name__)


class AgentStatus(Enum):
    """Agent状态枚举"""
    IDLE = "idle"
    INITIALIZING = "initializing"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class AgentInput:
    """Agent输入数据"""
    task_description: str
    data: Dict[str, Any] = field(default_factory=dict)
    context: Optional[str] = None
    config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentOutput:
    """Agent输出数据"""
    success: bool
    result: Dict[str, Any] = field(default_factory=dict)
    artifacts: List[str] = field(default_factory=list)  # 输出文件路径
    message: str = ""
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseAgent(ABC):
    """
    Agent抽象基类
    
    所有Agent必须实现：
    - execute(): 核心执行逻辑
    - validate_input(): 输入校验
    - get_name(): 返回Agent名称
    """

    def __init__(
        self,
        name: str,
        llm_engine: LLMEngine,
        config: Optional[Dict[str, Any]] = None
    ):
        self.name = name
        self.llm = llm_engine
        self.config = config or {}
        self.status = AgentStatus.IDLE
        self._execution_history: List[Dict[str, Any]] = []

        logger.info(f"Agent初始化 | name={self.name}")

    @abstractmethod
    def execute(self, agent_input: AgentInput) -> AgentOutput:
        """
        执行Agent核心逻辑
        
        Args:
            agent_input: Agent输入
            
        Returns:
            AgentOutput: Agent输出
        """
        pass

    @abstractmethod
    def validate_input(self, agent_input: AgentInput) -> bool:
        """校验输入数据合法性"""
        pass

    @abstractmethod
    def get_name(self) -> str:
        """返回Agent名称"""
        return self.name

    def _update_status(self, status: AgentStatus):
        """更新Agent状态"""
        old_status = self.status
        self.status = status
        logger.info(f"Agent状态变更 | {self.name}: {old_status.value} -> {status.value}")

    def _record_execution(self, record: Dict[str, Any]):
        """记录执行历史"""
        self._execution_history.append(record)

    def run(self, agent_input: AgentInput) -> AgentOutput:
        """
        运行Agent（含状态管理和错误处理）
        
        Args:
            agent_input: Agent输入
            
        Returns:
            AgentOutput: Agent输出
        """
        logger.info(f"Agent开始运行 | name={self.name} | task={agent_input.task_description[:50]}")

        # 输入校验
        if not self.validate_input(agent_input):
            self._update_status(AgentStatus.FAILED)
            return AgentOutput(
                success=False,
                message="输入校验失败",
                error="Invalid input"
            )

        self._update_status(AgentStatus.RUNNING)

        try:
            result = self.execute(agent_input)
            self._update_status(AgentStatus.COMPLETED)
            self._record_execution({
                "task": agent_input.task_description,
                "status": "success",
                "output_files": result.artifacts
            })
            logger.info(f"Agent运行完成 | name={self.name} | success={result.success}")
            return result

        except Exception as e:
            self._update_status(AgentStatus.FAILED)
            logger.error(f"Agent运行失败 | name={self.name} | error={str(e)}")
            return AgentOutput(
                success=False,
                message="Agent执行异常",
                error=str(e)
            )

    def get_status(self) -> Dict[str, Any]:
        """获取Agent当前状态"""
        return {
            "name": self.name,
            "status": self.status.value,
            "execution_count": len(self._execution_history),
        }
