# hizAgent

一个用于学习 AI Agent 开发的最小 Python 框架，实现了 ReAct 循环、工具调用、会话持久化、结构化日志与 RAG 向量记忆。

## 功能模块

- **LLM Gateway**：OpenAI 兼容 API，支持同步/流式与 function calling
- **Tool Registry**：可注册工具，内置 `calculator`、`get_current_time`、`read_file`、`web_fetch`、`search_knowledge`
- **Agent Loop**：ReAct 风格多步编排
- **Session Store**：SQLite 会话历史
- **Vector Memory**：Chroma 持久化向量库
- **FastAPI**：`/chat`、`/memory/ingest`、`/memory/search`

## 快速开始

```bash
# 安装依赖
uv sync --extra dev

# 配置环境变量
cp .env.example .env
# 编辑 .env，填入 OPENAI_API_KEY

# 单次对话
uv run hiz-agent chat "现在几点？再帮我算 123*456"

# 交互模式
uv run hiz-agent interactive

# 导入知识库
uv run hiz-agent ingest ./docs/notes.md --source notes

# 启动 API
uv run hiz-agent serve --host 127.0.0.1 --port 8000
```

## 运行测试

```bash
uv run pytest
uv run ruff check src tests
```

## API 示例

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"搜索知识库中关于 hizAgent 的介绍"}'

curl -X POST http://127.0.0.1:8000/memory/ingest \
  -H 'Content-Type: application/json' \
  -d '{"texts":["hizAgent 是一个学习型 Agent 框架"],"source":"manual"}'
```

## 项目结构

```
src/hiz_agent/
├── agent/          # ReAct 循环与 prompts
├── llm/            # LLM 接入层
├── tools/          # 工具注册与内置工具
├── session/        # SQLite 会话
├── memory/         # 向量记忆 / RAG
├── api/            # FastAPI 接口
├── config.py
├── logging_config.py
└── main.py         # CLI 入口
```
