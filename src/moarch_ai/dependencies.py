"""The packages a generated project installs; `uv add` picks their versions."""

from __future__ import annotations

from dataclasses import dataclass

from moarch_ai.options import ProjectOptions, Tracking, VectorStore

_TRACKING_PACKAGES = {Tracking.MLFLOW: "mlflow", Tracking.WANDB: "wandb"}
_VECTOR_STORE_PACKAGES = {
    VectorStore.CHROMA: "chromadb",
    VectorStore.QDRANT: "qdrant-client",
}


@dataclass(frozen=True)
class Dependencies:
    """Package names, sorted: what the project runs on and what its owner works with."""

    runtime: tuple[str, ...]
    development: tuple[str, ...]


def dependencies_for(options: ProjectOptions) -> Dependencies:
    """Every package a project with [options] needs."""
    runtime = {"python-dotenv", "pyyaml", *options.type.packages}
    development = {"mypy", "pre-commit", "ruff", "types-pyyaml"}
    if options.provider is not None:
        runtime |= set(options.provider.packages)
    if options.has("rag"):
        runtime |= {"sentence-transformers", "torch", _VECTOR_STORE_PACKAGES[options.vector_store]}
    if options.tracking is not Tracking.NONE:
        runtime.add(_TRACKING_PACKAGES[options.tracking])
    if options.has("api"):
        runtime |= {"fastapi", "uvicorn"}
        if options.type.api.request is None:
            runtime.add("python-multipart")
    if options.has("notebook"):
        development.add("ipykernel")
    if "pandas" in runtime:
        development.add("pandas-stubs")
    return Dependencies(tuple(sorted(runtime)), tuple(sorted(development)))
