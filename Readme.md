# Marketing LLM / Agent Demo

> 一个面向短视频/广告营销场景的 LLM + RAG + Multi-Agent 实习向项目

## 1. 背景 & 业务问题
- 场景：抖音/短视频广告投放、评论洞察、运营问答
- 用户痛点：
  - 评论量大，人工总结慢
  - 热点/情绪/品牌口碑难实时追踪
  - 投放策略需要结合知识库 + 数据 + 用户反馈

## 2. 功能总览
- [ ] 文本分析：情感 / 实体 / 热点
- [ ] RAG 营销问答
- [ ] NLU：意图识别 + NL2SQL
- [ ] 简易知识图谱
- [ ] 多智能体投放策略助手
- [ ] （可选）LoRA 微调小实验

## 3. 项目结构
（贴目录树）

## 4. 快速开始
```bash
pip install -r requirements.txt
cp .env.example .env
python scripts/run_rag_agent.py
