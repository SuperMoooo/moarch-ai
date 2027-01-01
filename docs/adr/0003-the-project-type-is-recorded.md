# The project type is recorded

In moarch-py a preset only pre-ticks options and is never stored. Here the project type decides
which files exist, so `.moarch-ai.yaml` records it, and a project has exactly one. A project that
mixes two, such as images and RAG, is two projects. RAG and agents are options of `llm-app`, not
types, because such an app usually starts with a plain prompt and grows into them.
