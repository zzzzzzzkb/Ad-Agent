#!/usr/bin/env bash
set -e

ROOT="marketing-llm-agent"

# 1) root
mkdir -p "$ROOT"
cd "$ROOT"

# 2) top-level files
touch README.md requirements.txt .gitignore .env.example

# 3) folders
mkdir -p data/{raw,processed,external}
mkdir -p notebooks
mkdir -p assets
mkdir -p tests
mkdir -p scripts

mkdir -p src/{utils,text_analysis,rag_agent,nlu,kg,multi_agent,finetune}

# 4) empty python files
touch src/__init__.py
touch src/config.py

touch src/utils/__init__.py src/utils/logger.py src/utils/io.py src/utils/text_clean.py

touch src/text_analysis/__init__.py \
      src/text_analysis/sentiment.py \
      src/text_analysis/ner.py \
      src/text_analysis/hotspot.py \
      src/text_analysis/pipeline.py

touch src/rag_agent/__init__.py \
      src/rag_agent/embeddings.py \
      src/rag_agent/index_faiss.py \
      src/rag_agent/retriever.py \
      src/rag_agent/llm_client.py \
      src/rag_agent/agent.py

touch src/nlu/__init__.py \
      src/nlu/intent_clf.py \
      src/nlu/intent_router.py \
      src/nlu/nl2sql.py

touch src/kg/__init__.py \
      src/kg/triple_extract.py \
      src/kg/build_graph.py \
      src/kg/query_graph.py

touch src/multi_agent/__init__.py \
      src/multi_agent/agents.py \
      src/multi_agent/workflow.py

touch src/finetune/__init__.py \
      src/finetune/data_prepare.py \
      src/finetune/train_lora.py \
      src/finetune/eval.py

touch scripts/run_text_analysis.py scripts/run_rag_agent.py scripts/run_multi_agent.py scripts/build_kg.py

touch tests/__init__.py tests/test_smoke.py

echo "✅ Repo skeleton created at: $(pwd)"
