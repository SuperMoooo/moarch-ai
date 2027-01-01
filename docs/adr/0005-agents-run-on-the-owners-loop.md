# Agents run on the owner's loop

The agent option generates a loop the owner writes, and LangGraph is a choice on top of it
(`--framework langgraph`). Starting from a framework was the alternative: it gives pause, resume
and state for free, but hides the loop that explains every agent, and each framework has its own
vocabulary.

With LangGraph the model is still called by the project's own `llm.py`, not by LangChain's model
classes. That costs LangChain's ready-made integrations and keeps all six providers working with
one package. `agent-harness` offers no framework, because its loop is the product; its
`agent-sdk` option exists to compare that loop with a finished one.
