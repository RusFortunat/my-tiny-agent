# TinyAgent

Here I built a minimal AI agent harness that runs on local models, following the book *[An Illustrated Guide to AI Agents](https://www.oreilly.com/library/view/an-illustrated-guide/9798341662681/)* by Maarten Grootendorst and Jay Alammar.

```
TinyAgent/
├── agent.py           # the agent loop: think, act, observe
├── llm.py             # LLM and embedding clients
├── memory.py          # chat history, summarization, vanilla RAG
├── qdrant_memory.py   # RAG with Qdrant, dense or hybrid search
├── planning.py        # ReAct planning
├── tools/             # tool calling, built-in tools, MCP tools
├── mcp/               # example MCP server
├── skills.py          # loads skills from skills/
├── trajectory.py      # record of the agent's steps
├── evaluator.py       # benchmarks, metrics, LLM judge
├── display.py         # terminal output
└── cli.py             # coding agent for the terminal
workbooks/             # notebooks, chapter by chapter
evals/                 # evaluation results and plots
```

## Installation

You need Python 3.12+ and [Ollama](https://ollama.com).

```bash
git clone https://github.com/RusFortunat/my-tiny-agent.git
cd my-tiny-agent
python -m venv .venv && source .venv/bin/activate
pip install -e .

ollama pull gemma4:e4b
ollama pull embeddinggemma
```

Start the coding agent:

```bash
python -m TinyAgent.cli
```

To use the Qdrant memory, install the extra and start the server (needs Docker):

```bash
pip install -e ".[qdrant]"
docker run -p 6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant
```

## Evaluation: vanilla RAG vs Qdrant

I can't just go through the book without bringing anything to the table, so i decided to try answering the following question: Does RAGs in the market do better than simple cosine similarity retrieval? It turns out "kind of", as long as you don't need go up the scale. 

All setups use the same LLM (`gemma4:e4b`) and embeddings (`embeddinggemma`), and retrieve 3 passages per question:

- **No RAG**: the model answers on its own
- **Vanilla**: cosine similarity in NumPy
- **Qdrant dense**: semantic search in Qdrant
- **Qdrant hybrid**: semantic and keyword (BM25) search combined

Each question is asked 3 times. **Pass@1** is the share answered correctly on the first try, **Pass@3** at least once, and **Pass³** all three times.

![Pass rates per setup](evals/pass_rates.png)

| Dataset | Setup | Recall@3 | Pass@1 | Pass@3 | Pass³ |
|---|---|---|---|---|---|
| **Natural Questions** | No RAG | – | 43% | 50% | 36% |
| | Vanilla | 95% | 85% | 89% | 79% |
| | Qdrant dense | 95% | 85% | 89% | 81% |
| **LongMemEval** | No RAG | – | 6% | 10% | 6% |
| | Vanilla | 79% | 83% | 86% | 78% |
| | Qdrant dense | 79% | 83% | 86% | 80% |
| | **Qdrant hybrid** | **91%** | **94%** | **98%** | **92%** |

- **With the same embeddings, it's a tie.** Vanilla and Qdrant dense retrieve the same passages, and at 10k passages they are about equally fast.
- **How you search matters.** Adding keyword search finds details in chat histories that semantic search misses.

Natural Questions (BeIR) uses 10k passages, with 1,000 questions for recall and 500 for pass rates. LongMemEval uses 120 single-session questions, each with its own chat history of about 500 messages. Answers are graded by the same local model, so treat the absolute scores as approximate.

To reproduce the results, see [`workbooks/bonus_evals.ipynb`](workbooks/bonus_evals.ipynb).
