# moarch-ai

A CLI that scaffolds AI, machine learning and deep learning projects. These are
the words it uses for what a generated project is and has.

## Project shape

**Project type**:
The one kind of problem a generated project solves, such as tabular or
llm-app. It decides which files exist and is recorded in the project.
_Avoid_: Preset (in moarch-py that is an unrecorded starting point), template, kind, category

**Option**:
One thing a project type can have on top of its base, added at the start or
later, such as RAG in an llm-app.
_Avoid_: Flag, add-on, plugin, feature

**Stub**:
A generated function with its name, types and a one-line description, whose
body the owner writes.
_Avoid_: Placeholder, skeleton, empty function

**Model entry**:
One item under `models:` in a project's YAML config: a model's name and its own settings.
_Avoid_: Model config, experiment, candidate

**Provider**:
Who runs the LLM an llm-app calls: a company's servers, or a program on the owner's computer.
_Avoid_: Backend, vendor, LLM type

**Tool**:
A function of the project that a model may ask to run.
_Avoid_: Action, skill, plugin, function call

**Agent**:
A model in a loop: it asks for tools, reads their results and repeats until it can answer.
_Avoid_: Bot, assistant

**Harness**:
Everything around the model that makes it an agent: the loop, tools, permissions, limits and log.
In an agent-harness it is the product; in an llm-app the agent is only one option.
_Avoid_: Framework, runtime, orchestrator

**MCP server**:
A program that offers tools and data to AI apps over the Model Context Protocol. It is a project
type of its own, or an option that offers the tools an llm-app already has.
_Avoid_: Integration, connector

**MCP client**:
The side of an app that uses the tools of MCP servers.
_Avoid_: Connector

**Guardrail**:
A check in code before or after the model.
_Avoid_: Filter, moderation, safety prompt

**Attack**:
One attempt to make the app break its own rules, kept in a file to measure the guardrails.
_Avoid_: Jailbreak, red-team case

**Tracing**:
Recording each step of one request in an llm-app, with its time and cost.
_Avoid_: Logging, monitoring, tracking (that compares training runs)

**Anchor**:
A `# moarch:<name>` line in a generated file, marking where `create` adds lines later.
_Avoid_: Marker, hook
