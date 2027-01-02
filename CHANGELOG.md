# Changelog

## 0.3.0 — 02/01/2027

A safer `agent-harness`, with ideas from
[DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness). Every new function is empty.

- **Evals never wait for a person.** `run_agent` takes an `ApprovalPolicy`; with `NEVER`, a call
  that needs a yes is refused.
- **A reply that was cut off no longer looks like an answer.** `ModelTurn` has a `stop_reason`, in an
  `llm-app` with an agent too.
- **Repeated calls are noticed**: `count_repeats` and `repeat_warning` in `limits.py`.
- **The model can read the rest of a long output**: `save_output`, a `read_output` tool, and line
  ranges in `read_file`.
- **The log can rebuild a run.** `run_log.py` records the start, each reply and each tool call,
  instead of one `Step` per call.
- **Tools say whether they only read** (`is_read_only`), and permissions use that, not their names.
- **`SECURITY.md`** covers network access, secrets in the logs and runs nobody watches.

In an existing project, `moarch-ai update` changes only the files you have not edited, and these files
depend on each other: if you have started writing them, copy the changes from a new project instead.

## 0.2.1 — 01/01/2027

- **Fixed:** `init` refuses project names that clash with what 0.2.0 added: `mcp`, `langgraph`,
  `langfuse`, `phoenix`, `bm25s`, `notes`, `sandbox` and `runs`. A project called `mcp` hid the real
  `mcp` library.

## 0.2.0 — 01/01/2027

For AI engineers: agents, MCP, guardrails and tracing. Every new function is empty, like the others.

- **Two project types.** `mcp-server` offers tools and data to AI apps. `agent-harness` is an agent
  whose loop, permissions and limits you write, with the same agent on the Claude Agent SDK as an
  option.
- **New parts for an `llm-app`**: `hybrid-search`, `mcp-server`, `mcp-client`, `guardrails` with
  attacks to measure them, and `tracing` with Langfuse or Phoenix. `--framework langgraph` builds the
  agent on LangGraph instead of your own loop.
- **`SECURITY.md`** in every project with an LLM app, an agent, an MCP server or an API: what can go
  wrong, and the file where you deal with it.
- **A generated API refuses every request** until you write `require_api_key` and `limit_requests`.
- **Generated projects check their packages** for known flaws every week, and Dependabot proposes
  updates.
- **Changed:** Qdrant is the default vector store; Chroma is `--vector-store chroma`. The example
  tools of an agent are `search_notes` and `create_note`.
- **Changed:** `create` prints the change to make by hand when you have edited a file it needs.

In an existing project, run `moarch-ai create <part>` for a new part, and `moarch-ai update` for the
new project files. Files you edited stay as they are, so an API you already wrote does not get the
two security functions: copy them from a new project.

## 0.1.1 — 01/01/2027

- **The READMEs start with a short version for everyone**, before the technical part: this one
  with an example, and a generated project's with how that kind of program works. In an existing
  project, `moarch-ai update` brings it if you have not edited the README.

## 0.1.0 — 01/01/2027

First version.

- `init` scaffolds 17 project types: images, text, audio, tables, LLM apps, embedding search and
  reinforcement learning. Functions come named, typed and described, with empty bodies.
- Options: RAG, agent, experiment tracking, FastAPI, Docker, notebook, CI and `AGENTS.md`.
- LLM providers: Claude, OpenAI, Gemini, Ollama, Hugging Face and any OpenAI-compatible server.
- `create`, `update`, `doctor`, `types` and `release bump`.
