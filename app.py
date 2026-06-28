"""
销冠智配师 · SalesTune Agent (LangChain 简化版)
基于岗位"业务场景诊断与产品适配调优"职责构建的轻量级销售诊断助手。

设计思路：
- 用 LangChain LCEL 串联 Prompt → LLM → OutputParser
- 不依赖真实 LLM Key，未配置时自动走规则引擎 mock
- 单文件 FastAPI 应用，同时 serve 前端 HTML
"""
from __future__ import annotations

import json
import os
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

# ────────────────────────────────────────────────────────────
# LangChain 引入（按需 mock，无网络也能跑）
# ────────────────────────────────────────────────────────────
try:
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnablePassthrough, RunnableLambda
    from langchain_openai import ChatOpenAI
    LANGCHAIN_AVAILABLE = True
except ImportError:  # 兼容环境
    LANGCHAIN_AVAILABLE = False
    ChatPromptTemplate = None
    StrOutputParser = None
    RunnablePassthrough = None
    RunnableLambda = None
    ChatOpenAI = None


# ────────────────────────────────────────────────────────────
# 规则引擎 mock（岗位知识内置，无 LLM Key 时使用）
# ────────────────────────────────────────────────────────────
INDUSTRY_KNOWLEDGE: dict[str, dict[str, Any]] = {
    "医美": {
        "features": ["高客单", "长决策链", "强合规要求", "效果不确定"],
        "pain_points": ["方案阶段转化低", "客户安全顾虑", "比价严重", "效果承诺风险"],
        "tuning": [
            {"param": "transfer_to_human_threshold", "value": 0.45, "reason": "高客单需更早人工介入"},
            {"param": "compliance_filter", "value": "strict", "reason": "强制启用医美合规话术库"},
            {"param": "objection_handling_strength", "value": "high", "reason": "强化异议处理能力"},
        ],
        "sop_nodes": ["线上咨询", "到院面诊", "方案设计", "比价谈判", "成交", "术后回访"],
    },
    "地产": {
        "features": ["超 高客单", "家庭决策", "周期长", "政策敏感"],
        "pain_points": ["到访率低", "决策周期长", "竞品对比频繁", "贷款流程复杂"],
        "tuning": [
            {"param": "transfer_to_human_threshold", "value": 0.30, "reason": "超 高客单需尽快转人工"},
            {"param": "policy_knowledge_rag", "value": "enabled", "reason": "加载本地房产政策库"},
            {"param": "family_decision_mode", "value": "enabled", "reason": "支持多决策人对话"},
        ],
        "sop_nodes": ["线上咨询", "到访看房", "意向确认", "谈判签约", "贷款办理", "交付"],
    },
    "家装": {
        "features": ["中客单", "方案定制", "施工周期长", "口碑依赖强"],
        "pain_points": ["方案反复修改", "预算超支", "施工质量顾虑", "工期延误"],
        "tuning": [
            {"param": "transfer_to_human_threshold", "value": 0.55, "reason": "中客单可放宽自动应答"},
            {"param": "case_rag", "value": "enabled", "reason": "加载同户型案例库"},
            {"param": "budget_alert", "value": "enabled", "reason": "预算超支预警"},
        ],
        "sop_nodes": ["线上咨询", "上门量房", "方案设计", "报价谈判", "签约", "施工跟进"],
    },
    "教培": {
        "features": ["家长决策", "效果外显", "续费驱动", "试听转化"],
        "pain_points": ["试听到访率低", "续费流失", "效果难量化", "竞品低价冲击"],
        "tuning": [
            {"param": "transfer_to_human_threshold", "value": 0.50, "reason": "家长决策需顾问介入"},
            {"param": "effect_showcase", "value": "enabled", "reason": "强化效果外显话术"},
            {"param": "renewal_reminder", "value": "enabled", "reason": "续费节点自动提醒"},
        ],
        "sop_nodes": ["线上咨询", "试听预约", "试听到访", "课程推荐", "签约付费", "续费跟进"],
    },
}


def rule_based_diagnose(industry: str, info_level: int, notes: str) -> dict[str, Any]:
    """无 LLM 时的规则引擎兜底，输出结构化诊断结果。"""
    knowledge = INDUSTRY_KNOWLEDGE.get(industry, INDUSTRY_KNOWLEDGE["医美"])

    # 信息化成熟度评分（1-5）
    maturity_labels = {
        1: "纸质化", 2: "单点系统", 3: "系统化", 4: "在线化", 5: "智能化",
    }

    # 识别访谈纪要中的关键词，标注卡点
    keywords_map = {
        "转化低": "转化环节卡点",
        "流失": "客户留存卡点",
        "人工": "人工依赖过重",
        "录入": "数据采集卡点",
        "断层": "信息流转断层",
        "比价": "价格谈判卡点",
    }
    detected_pains = [
        label for kw, label in keywords_map.items() if kw in notes
    ] or knowledge["pain_points"][:2]

    return {
        "industry": industry,
        "maturity_score": info_level,
        "maturity_label": maturity_labels.get(info_level, "未知"),
        "business_features": knowledge["features"],
        "sop_nodes": knowledge["sop_nodes"],
        "detected_pain_points": detected_pains,
        "tuning_suggestions": knowledge["tuning"],
        "engine": "rule-based (mock)",
    }


# ────────────────────────────────────────────────────────────
# LangChain Chain 构建
# ────────────────────────────────────────────────────────────
DIAGNOSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一名资深的销售数智化交付顾问，专注于 {industry} 行业。
根据客户的访谈纪要和信息化基础，输出一份结构化的业务诊断报告。

请严格按以下 JSON 格式返回（不要包含 markdown 代码块标记）：
{{
  "industry": "{industry}",
  "maturity_score": {info_level},
  "maturity_label": "成熟度标签",
  "business_features": ["行业特征1", "行业特征2"],
  "sop_nodes": ["流程节点1", "流程节点2", "流程节点3"],
  "detected_pain_points": ["卡点1", "卡点2"],
  "tuning_suggestions": [
    {{"param": "参数名", "value": "建议值", "reason": "理由"}}
  ],
  "engine": "langchain-llm"
}}"""),
    ("human", "客户访谈纪要：\n{notes}\n\n请输出诊断报告。"),
])


def build_chain(llm_api_key: str | None):
    """构建 LangChain 诊断 Chain。无 key 时返回 None。"""
    if not LANGCHAIN_AVAILABLE or not llm_api_key:
        return None

    llm = ChatOpenAI(
        model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        api_key=llm_api_key,
        base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
        temperature=0.3,
    )
    # LCEL 风格：prompt | llm | parser
    chain = DIAGNOSE_PROMPT | llm | StrOutputParser()
    return chain


# ────────────────────────────────────────────────────────────
# FastAPI 应用
# ────────────────────────────────────────────────────────────
app = FastAPI(title="SalesTune Agent (LangChain)", version="1.0.0")

LLM_API_KEY = os.getenv("LLM_API_KEY", "")
CHAIN = build_chain(LLM_API_KEY)


class DiagnoseRequest(BaseModel):
    industry: str  # 医美/地产/家装/教培
    info_level: int  # 1-5
    notes: str  # 访谈纪要


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "langchain_available": LANGCHAIN_AVAILABLE,
        "llm_enabled": bool(CHAIN),
        "engine": "langchain-llm" if CHAIN else "rule-based",
    }


@app.post("/api/diagnose")
async def diagnose(req: DiagnoseRequest):
    """业务诊断接口：调用 LangChain Chain 或规则引擎兜底。"""
    # 1. 优先用 LangChain LLM
    if CHAIN is not None:
        try:
            raw = await CHAIN.ainvoke({
                "industry": req.industry,
                "info_level": req.info_level,
                "notes": req.notes,
            })
            # 清理可能的 markdown 代码块
            text = raw.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1]
                if text.endswith("```"):
                    text = text.rsplit("```", 1)[0]
            result = json.loads(text)
            return JSONResponse(result)
        except Exception as e:
            # LLM 调用失败，降级到规则引擎
            result = rule_based_diagnose(req.industry, req.info_level, req.notes)
            result["llm_error"] = str(e)
            return JSONResponse(result)

    # 2. 无 LLM 时走规则引擎
    return rule_based_diagnose(req.industry, req.info_level, req.notes)


# ────────────────────────────────────────────────────────────
# 前端 HTML（单文件内嵌）
# ────────────────────────────────────────────────────────────
HTML_CONTENT = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>销冠智配师 · SalesTune Agent (LangChain)</title>
<style>
  :root {
    --bg: #0a0e1a; --bg2: #111827; --ink: #f1f5f9; --muted: #94a3b8;
    --rule: #1e293b; --accent: #3b82f6; --accent2: #f59e0b;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'PingFang SC', 'Microsoft YaHei', sans-serif;
    background: var(--bg); color: var(--ink); line-height: 1.7; padding: 2rem 1rem;
  }
  .container { max-width: 960px; margin: 0 auto; }
  header { text-align: center; margin-bottom: 2.5rem; }
  header h1 {
    font-size: 2rem; font-weight: 700; background: linear-gradient(135deg, var(--accent), var(--accent2));
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0.5rem;
  }
  header p { color: var(--muted); font-size: 0.95rem; }
  .tag { display: inline-block; padding: 2px 10px; background: var(--bg2);
    border: 1px solid var(--rule); border-radius: 12px; font-size: 0.75rem; color: var(--accent); margin-left: 8px; }
  .card { background: var(--bg2); border: 1px solid var(--rule); border-radius: 12px; padding: 1.5rem; margin-bottom: 1.5rem; }
  .card h2 { font-size: 1.1rem; color: var(--accent); margin-bottom: 1rem; display: flex; align-items: center; }
  label { display: block; color: var(--muted); font-size: 0.85rem; margin-bottom: 0.4rem; }
  select, textarea, input {
    width: 100%; background: var(--bg); color: var(--ink); border: 1px solid var(--rule);
    border-radius: 8px; padding: 0.6rem 0.8rem; font-size: 0.9rem; margin-bottom: 1rem; font-family: inherit;
  }
  textarea { min-height: 120px; resize: vertical; }
  .radio-group { display: flex; gap: 1rem; margin-bottom: 1rem; flex-wrap: wrap; }
  .radio-group label { display: flex; align-items: center; gap: 4px; cursor: pointer; color: var(--ink); margin: 0; }
  .radio-group input { width: auto; margin: 0; }
  button {
    background: linear-gradient(135deg, var(--accent), #2563eb); color: white; border: none;
    padding: 0.7rem 1.5rem; border-radius: 8px; font-size: 0.95rem; cursor: pointer;
    transition: opacity 0.2s; width: 100%; font-weight: 600;
  }
  button:hover { opacity: 0.9; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  .result { display: none; }
  .result.show { display: block; }
  .result-section { margin-bottom: 1.2rem; }
  .result-section h3 { font-size: 0.95rem; color: var(--accent2); margin-bottom: 0.5rem; }
  .chip { display: inline-block; padding: 3px 10px; background: var(--bg); border: 1px solid var(--rule);
    border-radius: 12px; font-size: 0.8rem; margin: 2px; }
  .chip.pain { border-color: #f43f5e; color: #fda4af; }
  .chip.feature { border-color: var(--accent); color: #93c5fd; }
  .chip.node { border-color: var(--accent2); color: #fcd34d; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
  th, td { padding: 0.5rem; text-align: left; border-bottom: 1px solid var(--rule); }
  th { color: var(--muted); font-weight: 600; }
  .score-badge { display: inline-block; padding: 4px 12px; border-radius: 16px;
    background: var(--accent); color: white; font-weight: 700; }
  .loading { text-align: center; color: var(--muted); padding: 2rem; }
  .loading::after { content: '...'; animation: dots 1.4s infinite; }
  @keyframes dots { 0%,20% { content: '.'; } 40% { content: '..'; } 60%,100% { content: '...'; } }
  .footer { text-align: center; color: var(--muted); font-size: 0.8rem; margin-top: 2rem; padding-top: 1.5rem; border-top: 1px solid var(--rule); }
  .engine-badge { font-size: 0.75rem; padding: 2px 8px; border-radius: 4px;
    background: var(--bg); border: 1px solid var(--rule); color: var(--muted); margin-left: 8px; }
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>销冠智配师 · SalesTune Agent <span class="tag">LangChain</span></h1>
    <p>业务场景诊断与产品适配调优 · 简化版</p>
  </header>

  <div class="card">
    <h2>📝 业务诊断输入</h2>
    <label>客户行业</label>
    <select id="industry">
      <option value="医美">医美</option>
      <option value="地产">地产</option>
      <option value="家装">家装</option>
      <option value="教培">教培</option>
    </select>

    <label>信息化基础成熟度（1-5）</label>
    <div class="radio-group">
      <label><input type="radio" name="info_level" value="1"> 1 纸质化</label>
      <label><input type="radio" name="info_level" value="2"> 2 单点系统</label>
      <label><input type="radio" name="info_level" value="3" checked> 3 系统化</label>
      <label><input type="radio" name="info_level" value="4"> 4 在线化</label>
      <label><input type="radio" name="info_level" value="5"> 5 智能化</label>
    </div>

    <label>客户访谈纪要（可填写关键词，如"转化低、流失、人工录入、断层"）</label>
    <textarea id="notes" placeholder="例：客户目前用 Excel 录入客户信息，销售转化低，线索流失严重，方案阶段人工依赖过重..."></textarea>

    <button id="submitBtn" onclick="runDiagnose()">开始诊断</button>
  </div>

  <div id="result" class="card result">
    <h2>🎯 诊断报告 <span id="engineBadge" class="engine-badge"></span></h2>
    <div id="resultContent"></div>
  </div>

  <div class="footer">
    基于岗位「业务场景诊断与产品适配调优」职责构建 · LangChain LCEL · FastAPI
  </div>
</div>

<script>
async function runDiagnose() {
  const industry = document.getElementById('industry').value;
  const info_level = parseInt(document.querySelector('input[name=info_level]:checked').value);
  const notes = document.getElementById('notes').value || '客户业务流程存在卡点，需要诊断';
  const btn = document.getElementById('submitBtn');
  const resultDiv = document.getElementById('result');
  const contentDiv = document.getElementById('resultContent');

  btn.disabled = true; btn.textContent = '诊断中...';
  resultDiv.classList.add('show');
  contentDiv.innerHTML = '<div class="loading">Agent 正在分析业务流</div>';

  try {
    const resp = await fetch('/api/diagnose', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ industry, info_level, notes })
    });
    const data = await resp.json();
    renderResult(data);
  } catch (e) {
    contentDiv.innerHTML = '<p style="color:#f43f5e">诊断失败：' + e.message + '</p>';
  } finally {
    btn.disabled = false; btn.textContent = '开始诊断';
  }
}

function renderResult(d) {
  const content = document.getElementById('resultContent');
  const badge = document.getElementById('engineBadge');
  badge.textContent = d.engine || 'unknown';

  const features = (d.business_features || []).map(f => '<span class="chip feature">' + f + '</span>').join('');
  const nodes = (d.sop_nodes || []).map(n => '<span class="chip node">' + n + '</span>').join('');
  const pains = (d.detected_pain_points || []).map(p => '<span class="chip pain">' + p + '</span>').join('');
  const tuningRows = (d.tuning_suggestions || []).map(t =>
    '<tr><td><code>' + t.param + '</code></td><td>' + t.value + '</td><td>' + t.reason + '</td></tr>'
  ).join('');

  content.innerHTML = `
    <div class="result-section">
      <h3>行业画像</h3>
      <p><strong>${d.industry}</strong> · 成熟度 <span class="score-badge">${d.maturity_score}/5</span> ${d.maturity_label || ''}</p>
    </div>
    <div class="result-section">
      <h3>行业特征</h3>
      <div>${features}</div>
    </div>
    <div class="result-section">
      <h3>业务流节点（SOP）</h3>
      <div>${nodes}</div>
    </div>
    <div class="result-section">
      <h3>识别卡点</h3>
      <div>${pains}</div>
    </div>
    <div class="result-section">
      <h3>Agent 调参建议</h3>
      <table>
        <thead><tr><th>参数</th><th>建议值</th><th>理由</th></tr></thead>
        <tbody>${tuningRows}</tbody>
      </table>
    </div>
  `;
}
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_CONTENT


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
