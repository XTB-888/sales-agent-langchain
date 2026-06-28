# 销冠智配师 · SalesTune Agent (LangChain 简化版)

> 基于岗位「业务场景诊断与产品适配调优」职责构建的轻量级销售诊断助手。
> 用 **LangChain LCEL** 串联 Prompt → LLM → OutputParser，单文件 FastAPI + 内嵌 HTML 前端，开箱即用。

---

## 一、产品定位

面向地产 / 家装 / 医美 / 教培等前线销售场景，**输入客户访谈纪要 → 输出结构化诊断报告 + Agent 调参建议**。

把资深交付顾问"业务流解构 → 卡点识别 → 参数适配"的经验，沉淀为一条 LangChain Chain。

## 二、核心能力

| 能力 | 对应岗位职责 | 实现 |
|------|------------|------|
| 业务流解构 | 业务场景诊断 | 抽取 SOP 节点（获客→转化→成交→复购） |
| 信息化成熟度评估 | 客户信息化基础评估 | 5 级评分（纸质化→智能化） |
| 卡点识别 | 业务流诊断 | 关键词识别 + 行业知识库 |
| Agent 调参建议 | 产品适配调优 | 输出参数清单（转人工阈值、合规过滤、RAG 开关等） |

## 三、技术栈

- **LangChain 0.1.x** — LCEL Chain（`prompt | llm | parser`）
- **FastAPI** — 后端 + 静态前端
- **ChatOpenAI** — 兼容 OpenAI 接口的 LLM
- **规则引擎 fallback** — 无 LLM Key 时自动降级，保证可演示

## 四、快速开始

### 本地运行

```bash
cd sales-agent-langchain
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 可选：配置 LLM（不配则走规则引擎）
cp .env.example .env
# 编辑 .env 填入 LLM_API_KEY

python app.py
```

访问 **http://localhost:8000**

### Docker 运行

```bash
docker build -t sales-agent-langchain .
docker run -p 8000:8000 --env-file .env sales-agent-langchain
```

## 五、API 概览

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/` | 前端页面（内嵌 HTML） |
| GET | `/health` | 健康检查 + 引擎状态 |
| POST | `/api/diagnose` | 业务诊断 |

### 诊断接口示例

```bash
curl -X POST http://localhost:8000/api/diagnose \
  -H "Content-Type: application/json" \
  -d '{
    "industry": "医美",
    "info_level": 3,
    "notes": "客户目前用 Excel 录入客户信息，销售转化低，线索流失严重"
  }'
```

响应：

```json
{
  "industry": "医美",
  "maturity_score": 3,
  "maturity_label": "系统化",
  "business_features": ["高客单", "长决策链", "强合规要求", "效果不确定"],
  "sop_nodes": ["线上咨询", "到院面诊", "方案设计", "比价谈判", "成交", "术后回访"],
  "detected_pain_points": ["转化环节卡点", "客户留存卡点", "人工依赖过重", "数据采集卡点"],
  "tuning_suggestions": [
    {"param": "transfer_to_human_threshold", "value": 0.45, "reason": "高客单需更早人工介入"},
    {"param": "compliance_filter", "value": "strict", "reason": "强制启用医美合规话术库"},
    {"param": "objection_handling_strength", "value": "high", "reason": "强化异议处理能力"}
  ],
  "engine": "rule-based (mock)"
}
```

## 六、项目结构

```
sales-agent-langchain/
├── app.py              # 主程序（FastAPI + LangChain Chain + 内嵌前端）
├── requirements.txt
├── Dockerfile
├── .env.example
└── README.md
```

## 七、LangChain Chain 设计

```python
# LCEL 风格：Prompt → LLM → Parser
DIAGNOSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "你是资深销售数智化交付顾问..."),
    ("human",   "客户访谈纪要：{notes}"),
])

chain = DIAGNOSE_PROMPT | ChatOpenAI(...) | StrOutputParser()
result = await chain.ainvoke({"industry": ..., "notes": ...})
```

- **降级策略**：未配置 `LLM_API_KEY` 或调用失败时，自动走规则引擎 mock，保证产品始终可演示
- **结构化输出**：Prompt 强制 LLM 返回 JSON，前端直接渲染

## 八、覆盖行业

| 行业 | 特征 | 内置调参项 |
|------|------|----------|
| 医美 | 高客单 / 长决策链 / 强合规 | 转人工阈值、合规过滤、异议处理强度 |
| 地产 | 超高客单 / 家庭决策 / 政策敏感 | 转人工阈值、政策 RAG、多决策人模式 |
| 家装 | 中客单 / 方案定制 / 周期长 | 转人工阈值、案例 RAG、预算预警 |
| 教培 | 家长决策 / 效果外显 / 续费驱动 | 转人工阈值、效果展示、续费提醒 |

## License

MIT
