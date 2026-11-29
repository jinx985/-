# 多智能体研究助手

给一个主题，自动拆检索式、搜资料、分析、写报告，输出带来源的 Markdown。

编排用 LangGraph 的状态机，模型走任何 OpenAI 兼容接口，DeepSeek / 智谱 / 千问 / Ollama 都行。

## 流程

supervisor 先把主题拆成最多 3 条检索式，之后循环派活：

- **search** — 多条检索式并发去搜，按 URL 去重，拼成材料
- **analyst** — 从材料里提炼关键发现、分歧点、信息缺口
- **reflect** — 判断材料够不够；不够就给出补充检索式
- **writer** — 写报告，要求不编造材料外的数字

每个 worker 干完回 supervisor 重新判断。reflect 说不够时会被排回 search 补一轮，
补完重新分析、重新反思，最多两轮（`MAX_ROUNDS`）。到顶之后不管够不够都进 writer。

补搜是累加材料而不是覆盖，所以报告里 `[2]` 这种编号不会错位。

## 跑起来

```bash
python -m venv .venv
.venv\Scripts\activate           # Linux / macOS 用 source

pip install -e ".[ui,ddg,dev]"   # 只跑命令行不用装 ui

cp .env.example .env
# 填 OPENAI_API_KEY / OPENAI_BASE_URL / MODEL_NAME
python scripts/check_env.py      # 先确认模型和搜索都能通
```

命令行：

```bash
python -m app.main -t "国产大模型在教育行业的落地情况"
python -m app.main -t "..." -m deepseek-chat --quiet
```

网页界面（装过 `[ui]` 才能用）：

```bash
python -m app.gradio_app     # 127.0.0.1:7860
```

HTTP：

```bash
uvicorn app.api:app --reload --port 8000
curl -X POST http://127.0.0.1:8000/research \
  -H "Content-Type: application/json" \
  -d '{"topic": "国产大模型在教育行业的落地情况"}'
```

## 配置

全在 `.env`。`app/config.py` 被 import 时会读项目根目录这一份，命令行、HTTP、Gradio
三个入口不用各写一次。

| 变量 | 必填 | 说明 |
|---|---|---|
| `OPENAI_API_KEY` | 是 | 任意 OpenAI 兼容服务的 Key；本地 Ollama 随便填 |
| `OPENAI_BASE_URL` | 否 | 留空走 OpenAI 官方 |
| `MODEL_NAME` | 是 | 比如 `deepseek-chat`、`qwen-plus` |
| `TAVILY_API_KEY` | 否 | 有免费额度，配了检索质量明显好于抓网页 |
| `MAX_SUB_TASKS` | 否 | 拆几条检索式，默认 3 |
| `MAX_QUERIES` | 否 | 每轮跑几条检索式，默认 3 |
| `RESULTS_PER_QUERY` | 否 | 每条检索式取几条结果，默认 4 |
| `MAX_ATTEMPTS` | 否 | 单节点重试上限，默认 2 |
| `MAX_ROUNDS` | 否 | 最多几轮检索，默认 2 |
| `MAX_CONCURRENCY` | 否 | 检索并发数，默认 4；设 1 就是串行 |
| `RECURSION_LIMIT` | 否 | 状态机步数上限，默认 30 |

## 目录

```
app/
├── config.py          Settings，读环境变量
├── state.py           ResearchState + 失败计数
├── graph.py           装配状态图
├── main.py            run_research 和命令行
├── api.py             FastAPI
├── gradio_app.py      Gradio
├── llm.py             模型工厂
├── agents/
│   ├── supervisor.py     拆检索式、路由
│   ├── search_agent.py   并发检索、去重、拼材料
│   ├── analyst_agent.py  提炼发现
│   ├── reflect_agent.py  判断材料够不够
│   └── writer_agent.py   写报告
└── tools/search.py    三个引擎降级 + 并发调度
```

## 几个地方说明一下

路由只写在 `supervisor.next_step` 一处，节点自己不碰 `current_step`，加角色的时候改这一个函数。

检索节点不调模型。搜索是确定性调用，让模型决定搜什么词，等于在两次模型调用中间夹一个可能超时的网络请求，慢还难查。

`requests.Session` 不是线程安全的，所以并发时每条查询各开一个 session。

补搜如果一直说"不够"会卡死，所以 `max_rounds` 和 `max_attempts` 都得有。

reflect 解析不出 JSON 就当材料够用。宁可少搜一轮，也别让格式问题把流水线卡住。

## 已知限制

- Bing 是解析网页，改版就失效，那时候只能靠 Tavily 或 DDG
- DuckDuckGo 要额外装 `pip install -e ".[ddg]"`
- 补搜最多一轮。调大 `MAX_ROUNDS` 能多反思几次，但每轮都是完整的一次检索 + 分析 + 反思
- 没做缓存，同一个主题跑两次就是两遍完整调用
- 材料是搜索结果的摘要，不是正文，单条约 240 字
- 报告质量看模型，小模型不一定听"别编数字"
- TODO 补搜没排除已经收录过的来源，可能搜回来重复内容

## 测试

```bash
pytest
pytest --cov=app --cov-report=term-missing
```

五十多个用例，全部离线跑：模型用 `tests/fakes.py` 里的假对象，检索结果也是固定的，
不需要 Key 也不发网络请求。

CI 在 3.10 / 3.11 / 3.12 上跑，卡 70% 覆盖率下限。另外有个 job 只装核心依赖，
确认图、命令行、HTTP 接口在不装 gradio / duckduckgo 的情况下也能 import。

## 改动

v1.2 — 检索并发、反思补搜，补搜改成累加材料，CI 补了覆盖率门禁
v1.1 — 修 stream 之后又 invoke 导致跑两遍，修失败重试不推进状态的死循环
