# 多Agent协同智能科研分析与数据研判系统

## 项目简介

轻量化四Agent协同科研研判系统，依托大模型长链推理能力，面向科研学习、算法研究、医学文献研读场景，实现科研全流程自动化闭环。

## 核心架构

```
全局长链推理中枢 + 四大专业化子Agent模块化协同
├── 文献检索Agent（数据采集层）
├── 数据解析运算Agent（数据处理层）
├── 逻辑推演Agent（核心智能层 - 长链推理载体）
└── 文稿整编Agent（成果输出层）
```

## 快速开始

### 环境配置

```bash
# 安装依赖
pip install -r requirements.txt

# 配置环境变量
cp .env.example .env
# 编辑 .env 填入你的API密钥
```

### 运行

```bash
# 基础运行
python -m src.main

# 使用配置文件运行
python -m src.main --config config/config.yaml

# 运行测试
python -m pytest tests/ -v
```

## 项目结构

```
research-agent-system/
├── src/
│   ├── agents/           # 四大Agent模块
│   │   ├── literature_agent.py      # 文献检索Agent
│   │   ├── data_analysis_agent.py   # 数据解析运算Agent
│   │   ├── reasoning_agent.py       # 逻辑推演Agent
│   │   └── writing_agent.py         # 文稿整编Agent
│   ├── core/             # 核心框架
│   │   ├── llm_engine.py            # LLM引擎
│   │   ├── chain_engine.py          # 长链推理引擎
│   │   ├── base_agent.py            # Agent基类
│   │   ├── scheduler.py             # 调度器
│   │   └── pipeline.py              # 流水线管理
│   ├── utils/            # 工具层
│   │   ├── logger.py                # 日志工具
│   │   ├── file_handler.py          # 文件处理
│   │   ├── data_processor.py        # 数据处理器
│   │   └── config_loader.py         # 配置加载
│   ├── prompts/          # Prompt模板
│   │   ├── literature_prompts.py
│   │   ├── data_prompts.py
│   │   ├── reasoning_prompts.py
│   │   └── writing_prompts.py
│   └── schemas/          # 数据Schema
│       └── models.py
├── tests/                # 测试用例
├── config/               # 配置文件
├── docs/                 # 文档
├── output/               # 输出目录
└── scripts/              # 辅助脚本
```

## 开发阶段

1. **阶段1（基础层）**：文献检索Agent - 文献检索、筛选、摘要萃取
2. **阶段2（数据层）**：数据解析运算Agent - 数据清洗、计算、图表解析
3. **阶段3（核心智能层）**：长链推理引擎 + 逻辑推演Agent
4. **阶段4（成果层）**：文稿整编Agent - 全模块对接、报告生成
5. **阶段5（优化层）**：全流程联调、异常容错、性能微调

## 技术特点

- **模块化解耦**：四大Agent完全独立，支持分批开发与单独测试
- **长链推理**：基于大模型上下文能力，支持万字级文献串联与多轮因果推演
- **轻量化部署**：无复杂工程架构，适配个人本地部署
- **灵活扩展**：支持新增专项数据计算、垂直领域文献筛选等扩展能力

## License

MIT
