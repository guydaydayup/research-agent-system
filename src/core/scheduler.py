"""
调度器 - 管理多Agent协同执行
支持串行主流程和轻量并行辅流程
"""

import time
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field

from src.core.base_agent import BaseAgent, AgentInput, AgentOutput
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class PipelineStep:
    """流水线步骤"""
    agent: BaseAgent
    input_mapping: Dict[str, str] = field(default_factory=dict)  # 输入映射规则
    condition: Optional[str] = None  # 条件执行


@dataclass
class PipelineResult:
    """流水线执行结果"""
    success: bool
    steps_completed: int
    total_steps: int
    agent_outputs: Dict[str, AgentOutput] = field(default_factory=dict)
    error: Optional[str] = None
    execution_time_seconds: float = 0.0


class Scheduler:
    """
    多Agent调度器
    
    功能：
    - 串行/半并行调度模式
    - Agent间数据传递
    - 断点续传（checkpoint）
    - 执行状态监控
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.mode = self.config.get("mode", "sequential")
        self.enable_checkpoint = self.config.get("enable_checkpoint", True)
        self.checkpoint_dir = self.config.get("checkpoint_dir", "output/checkpoints")
        self.agents: Dict[str, BaseAgent] = {}
        self.pipeline_steps: List[PipelineStep] = []
        self._execution_log: List[Dict[str, Any]] = []

        logger.info(f"调度器初始化 | mode={self.mode}")

    def register_agent(self, agent: BaseAgent):
        """注册Agent"""
        self.agents[agent.get_name()] = agent
        logger.info(f"Agent注册 | name={agent.get_name()}")

    def add_pipeline_step(self, agent_name: str, input_mapping: Optional[Dict[str, str]] = None):
        """添加流水线步骤"""
        if agent_name not in self.agents:
            raise ValueError(f"Agent '{agent_name}' 未注册")

        step = PipelineStep(
            agent=self.agents[agent_name],
            input_mapping=input_mapping or {}
        )
        self.pipeline_steps.append(step)
        logger.info(f"流水线步骤添加 | agent={agent_name} | step_index={len(self.pipeline_steps)}")

    def _build_agent_input(
        self,
        step: PipelineStep,
        task_data: Dict[str, Any],
        previous_outputs: Dict[str, AgentOutput]
    ) -> AgentInput:
        """根据映射规则构建Agent输入"""
        data = {}

        # 合并任务数据
        data.update(task_data)

        # 根据映射规则注入前序Agent输出
        for source_key, target_key in step.input_mapping.items():
            if source_key in previous_outputs:
                source_output = previous_outputs[source_key]
                data[target_key] = source_output.result

        return AgentInput(
            task_description=task_data.get("task_description", ""),
            data=data,
            context=task_data.get("context", "")
        )

    def run_pipeline(self, task_data: Dict[str, Any]) -> PipelineResult:
        """
        执行完整流水线
        
        Args:
            task_data: 任务数据，包含task_description和各Agent所需数据
            
        Returns:
            PipelineResult: 流水线执行结果
        """
        start_time = time.time()
        logger.info(f"流水线开始执行 | total_steps={len(self.pipeline_steps)}")

        previous_outputs: Dict[str, AgentOutput] = {}
        steps_completed = 0

        for i, step in enumerate(self.pipeline_steps, 1):
            agent_name = step.agent.get_name()
            logger.info(f"执行步骤 {i}/{len(self.pipeline_steps)} | agent={agent_name}")

            # 构建输入
            agent_input = self._build_agent_input(step, task_data, previous_outputs)

            # 执行Agent
            output = step.agent.run(agent_input)
            previous_outputs[agent_name] = output

            # 记录执行日志
            self._execution_log.append({
                "step": i,
                "agent": agent_name,
                "success": output.success,
                "message": output.message,
            })

            if output.success:
                steps_completed += 1
                logger.info(f"步骤完成 | agent={agent_name} | artifacts={output.artifacts}")
            else:
                logger.error(f"步骤失败 | agent={agent_name} | error={output.error}")
                # 串行模式下，某步骤失败则终止
                if self.mode == "sequential":
                    return PipelineResult(
                        success=False,
                        steps_completed=steps_completed,
                        total_steps=len(self.pipeline_steps),
                        agent_outputs=previous_outputs,
                        error=f"Agent '{agent_name}' 执行失败: {output.error}",
                        execution_time_seconds=time.time() - start_time
                    )

        execution_time = time.time() - start_time
        logger.info(
            f"流水线执行完成 | success=True | "
            f"steps={steps_completed}/{len(self.pipeline_steps)} | "
            f"time={execution_time:.1f}s"
        )

        return PipelineResult(
            success=True,
            steps_completed=steps_completed,
            total_steps=len(self.pipeline_steps),
            agent_outputs=previous_outputs,
            execution_time_seconds=execution_time
        )

    def get_pipeline_status(self) -> Dict[str, Any]:
        """获取流水线状态"""
        return {
            "mode": self.mode,
            "registered_agents": list(self.agents.keys()),
            "pipeline_steps": [
                {"agent": step.agent.get_name(), "mapping": step.input_mapping}
                for step in self.pipeline_steps
            ],
            "execution_log": self._execution_log,
        }

    def get_agent_status(self, agent_name: str) -> Optional[Dict[str, Any]]:
        """获取指定Agent状态"""
        if agent_name in self.agents:
            return self.agents[agent_name].get_status()
        return None
