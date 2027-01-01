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

**Anchor**:
A `# moarch:<name>` line in a generated file, marking where `create` adds lines later.
_Avoid_: Marker, hook
