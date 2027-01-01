# moarch-ai

Sets up an AI project for you: the right folders and files, with every function named and explained
but empty. You write the code inside.

## In short

Starting an AI project, the first question is "which files do I need, and what goes in each?".
moarch-ai answers it, like a colouring book: the lines are drawn, and you do the colouring. You
learn by writing the real code, and you always know what comes next.

**Example:** you want an app that looks at a photo of a leaf and says which disease it has.

```sh
uv tool install moarch-ai
moarch-ai init leaf-doctor      # asks what you are building: pick "image-classification"
```

```text
your photos  →  prepare them  →  train a model  →  test it      →  use it
                splits.py        train.py          evaluate.py     predict.py
                                                                   "leaf.jpg: rust"
```

Each file is there, waiting for you, and the project's README lists them in the order to write them.

The rest of this page is for developers.

## Create a project

`moarch-ai init <name>` asks what you are building. To skip the questions:

```sh
moarch-ai init leaf-doctor --type image-classification --all --torch cuda
moarch-ai init shop-pilot --type llm-app --all --rag --agent --provider ollama
moarch-ai init my-notes --type mcp-server --all
```

Needs [uv](https://docs.astral.sh/uv/getting-started/installation/). Generated projects use
Python 3.13.

## What a function looks like

```python
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[Tensor, Tensor]],
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train on every batch once and return the average loss."""
    raise NotImplementedError
```

Already written for you: paths (`config.py`), two models in the YAML config with matching typed
classes, `Makefile`, `pyproject.toml`, CI, `.gitignore` and a README that lists the files in the
order to write them.

## Project types

| Area | Type | What it does |
| --- | --- | --- |
| Images | `image-classification` | One label for a whole image |
| | `segmentation` | A class for every pixel |
| | `object-detection` | A box around each object |
| | `image-generation` | New images, with a VAE or diffusion |
| Text | `text-classification` | One label for a text |
| | `language-model` | A small GPT from scratch |
| | `llm-fine-tuning` | LoRA on an open LLM, compared with prompting |
| Audio | `audio-classification` | One label for a recording |
| | `speech-to-text` | Whisper fine-tuned on your recordings |
| Tables | `tabular` | A class or a number from a row |
| | `time-series` | The next values of a series |
| | `clustering` | Groups of similar rows, without labels |
| | `anomaly-detection` | Rows unlike the others |
| | `recommender` | Items for each user |
| Apps | `llm-app` | Chat or extraction, with optional RAG, agent, MCP and guardrails |
| | `agent-harness` | An agent whose loop, permissions and limits you write |
| | `mcp-server` | Tools and data for AI apps, over MCP |
| | `embedding-search` | Search by meaning |
| Other | `reinforcement-learning` | An agent that learns from rewards |

## A generated project

```txt
leaf-doctor/
├── README.md  Makefile  pyproject.toml  AGENTS.md
├── configs/train.yaml        # two models to start with
├── data/raw/  data/processed/
├── notebooks/  models/  reports/figures/
└── leafdoctor/
    ├── config.py             # paths (done)
    ├── train_config.py       # train.yaml as typed classes
    ├── transforms.py         # changes with the type: features.py, windows.py, audio.py...
    ├── splits.py  dataset.py  model.py  plots.py
    └── train.py  evaluate.py  predict.py
```

```yaml
# configs/train.yaml
seed: 42
image_size: 224
num_workers: 0

models:
  - name: resnet18
    pretrained: true
    freeze: true
    lr: 0.001
    epochs: 5
    batch_size: 64
  - name: convnext_tiny
    pretrained: true
    freeze: true
    lr: 0.0005
    epochs: 5
    batch_size: 32
```

## Commands

`moarch-ai -h` lists them, and `-h` after any command shows its options.

| Command | What it does |
| --- | --- |
| `init [name]` | Create a project. Useful flags: `--type`, `--all`, `--dry-run`, `--no-install` |
| `types` | List the project types |
| `create model <name>` | Add a model to the YAML, and its empty builder to `model.py` |
| `create rag`, `create agent`, … | Add a part to an `llm-app` (next table) |
| `create agent-sdk` | Add the same agent on the Claude Agent SDK to an `agent-harness` |
| `create api`, `create docker` | Add a FastAPI endpoint, and an image that serves it |
| `create tracking` | Add MLflow, or Weights & Biases with `--tool wandb` |
| `create notebook` | Add a starter notebook |
| `update [file\|group]` | Refresh generated files you have not edited. Your code is never replaced |
| `doctor [--fix]` | Check files, YAML, `.env`, packages and `uv.lock` |
| `release bump <part>` | Raise the project's version |

## Parts of an `llm-app`

Add each one at `init` with its flag, or later with `create`.

| `init` flag | `create` | What it adds |
| --- | --- | --- |
| `--rag` | `rag` | Answers from your documents. `--vector-store qdrant` (default) or `chroma` |
| `--hybrid-search` | `hybrid-search` | Search by keywords and meaning together, then reranked. Brings RAG |
| `--agent` | `agent` | A model that calls your functions, in a loop you write. `--framework langgraph` builds it on LangGraph |
| `--mcp-server` | `mcp-server` | Your tools, offered to other AI apps. Brings the agent |
| `--mcp-client` | `mcp-client` | The tools of other MCP servers, for your agent. Brings the agent |
| `--guardrails` | `guardrails` | Checks on what goes in and comes out, and attacks to measure them |
| `--tracing langfuse` | `tracing` | A record of every step, its time and cost. `phoenix` is the other choice |

## Security

An `llm-app`, an `agent-harness`, an `mcp-server` and any project with an API get a `SECURITY.md`:
what can go wrong, and the file where you deal with it. The functions it names are empty like the others, and nothing passes them
until you write them: a generated API refuses every request.

## LLM providers

| `--provider` | Runs |
| --- | --- |
| `claude`, `openai`, `gemini` | On their servers, with an API key |
| `ollama` | On your computer, with [Ollama](https://ollama.com) |
| `huggingface` | On your computer, inside Python |
| `openai-compatible` | Any server with that API: vLLM, LM Studio, OpenRouter |

RAG makes its embeddings on your computer with `sentence-transformers`, whatever the provider.

## License

MIT
