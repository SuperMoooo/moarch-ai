"""The registry of project types. A new type is an entry here plus its templates."""

from __future__ import annotations

from moarch_ai.specs import Api, Builder, MakeCommand, ModelEntry, Module, ProjectType

_SEED = Module("seed", "Same random numbers on every run", "shared/seed.py.j2")
_DEVICE = Module("device", "Picks the GPU or the CPU", "shared/device.py.j2")
_TRAIN_CONFIG = Module(
    "train_config", "configs/train.yaml as typed classes", "shared/settings.py.j2"
)
_APP_CONFIG = Module("app_config", "configs/app.yaml as typed classes", "shared/settings.py.j2")
_PROMPT_FILES = Module("prompt_files", "Read a prompt from prompts/", "shared/prompt_files.py.j2")

_MATPLOTLIB_TABLES = ("matplotlib", "pandas", "scikit-learn")
_VISION = (*_MATPLOTLIB_TABLES, "pillow", "torch", "torchvision")

_DATA = MakeCommand("data", "splits", "Raw data to train, validation and test files")
_TRAIN = MakeCommand("train", "train", "Train the models in configs/train.yaml")
_EVAL = MakeCommand("eval", "evaluate", "Final score on the test set")


def _predict(example: str, purpose: str) -> MakeCommand:
    return MakeCommand("predict", "predict", purpose, argument="INPUT", example=example)


_LABEL_RESPONSE = {"label": "str", "probability": "float"}
_FEATURES_REQUEST = {"features": "dict[str, float | str]"}


def _torch_model(name: str, lr: float, epochs: int, batch_size: int) -> ModelEntry:
    return ModelEntry(name, {"lr": lr, "epochs": epochs, "batch_size": batch_size})


def _pretrained_model(name: str, lr: float, epochs: int, batch_size: int) -> ModelEntry:
    return ModelEntry(
        name,
        {
            "pretrained": True,
            "freeze": True,
            "lr": lr,
            "epochs": epochs,
            "batch_size": batch_size,
        },
    )


def _table_model(name: str, **params: bool | int | float | str) -> ModelEntry:
    return ModelEntry(name, {"params": params})


IMAGE_CLASSIFICATION = ProjectType(
    slug="image-classification",
    area="Images",
    summary="Predicts one label for a whole image",
    modules=(
        _SEED,
        _DEVICE,
        _TRAIN_CONFIG,
        Module("transforms", "Raw image to model input"),
        Module("splits", "Raw images to train, validation and test CSVs", "shared/splits.py.j2"),
        Module("dataset", "One image and its label"),
        Module("model", "Build, save and load the models", "shared/torch_model.py.j2"),
        Module("plots", "Numbers to figures", "shared/plots.py.j2"),
        Module("train", "Train, validate, save the best", "shared/torch_train.py.j2"),
        Module("evaluate", "Final score on the test set", "shared/torch_evaluate.py.j2"),
        Module("predict", "One image to one label"),
    ),
    commands=(_DATA, _TRAIN, _EVAL, _predict("leaf.jpg", "Predict one image")),
    models=(
        _pretrained_model("resnet18", 0.001, 5, 64),
        _pretrained_model("convnext_tiny", 0.0005, 5, 32),
    ),
    settings={"seed": 42, "image_size": 224, "num_workers": 0},
    builder=Builder("n_classes: int, config: ModelConfig", "nn.Module"),
    packages=_VISION,
    split_format="csv",
    best_model="best.pt",
    api=Api("/predict", "predict", "Return the label of an uploaded image", _LABEL_RESPONSE),
)

SEGMENTATION = ProjectType(
    slug="segmentation",
    area="Images",
    summary="Predicts a class for every pixel of an image",
    modules=(
        _SEED,
        _DEVICE,
        _TRAIN_CONFIG,
        Module("masks", "Mask files to class numbers, and back to colours"),
        Module("transforms", "The same change to an image and its mask"),
        Module("splits", "Image and mask pairs to CSVs", "shared/splits.py.j2"),
        Module("dataset", "One image and its mask"),
        Module("model", "Build, save and load the models", "shared/torch_model.py.j2"),
        Module("metrics", "Intersection over union and Dice"),
        Module("plots", "Numbers to figures", "shared/plots.py.j2"),
        Module("train", "Train, validate, save the best", "shared/torch_train.py.j2"),
        Module("evaluate", "Final score on the test set", "shared/torch_evaluate.py.j2"),
        Module("predict", "One image to one mask"),
    ),
    commands=(_DATA, _TRAIN, _EVAL, _predict("leaf.jpg", "Save the mask of one image")),
    models=(
        ModelEntry(
            "unet",
            {"pretrained": False, "freeze": False, "lr": 0.001, "epochs": 20, "batch_size": 8},
        ),
        _pretrained_model("deeplabv3_resnet50", 0.0005, 10, 4),
    ),
    settings={"seed": 42, "image_size": 256, "num_workers": 0},
    builder=Builder("n_classes: int, config: ModelConfig", "nn.Module"),
    packages=_VISION,
    split_format="csv",
    best_model="best.pt",
    folders=("data/raw/images", "data/raw/masks"),
    api=Api(
        "/segment",
        "segment",
        "Return the mask of an uploaded image as a base64 PNG",
        {"mask_png_base64": "str"},
    ),
)

OBJECT_DETECTION = ProjectType(
    slug="object-detection",
    area="Images",
    summary="Finds each object in an image and draws a box around it",
    modules=(
        _SEED,
        _DEVICE,
        _TRAIN_CONFIG,
        Module("boxes", "Read, convert and filter boxes"),
        Module("transforms", "The same change to an image and its boxes"),
        Module("splits", "Annotated images to CSVs", "shared/splits.py.j2"),
        Module("dataset", "One image and its boxes"),
        Module("model", "Build, save and load the models", "shared/torch_model.py.j2"),
        Module("plots", "Numbers to figures", "shared/plots.py.j2"),
        Module("train", "Train, validate, save the best"),
        Module("evaluate", "Final mAP on the test set"),
        Module("predict", "One image to a list of boxes"),
    ),
    commands=(_DATA, _TRAIN, _EVAL, _predict("street.jpg", "Find the objects in one image")),
    models=(
        _pretrained_model("ssdlite320_mobilenet_v3_large", 0.001, 10, 16),
        _pretrained_model("fasterrcnn_resnet50_fpn_v2", 0.0005, 10, 4),
    ),
    settings={"seed": 42, "min_score": 0.5, "num_workers": 0},
    builder=Builder("n_classes: int, config: ModelConfig", "nn.Module"),
    packages=(*_VISION, "pycocotools", "torchmetrics"),
    split_format="csv",
    best_model="best.pt",
    folders=("data/raw/images", "data/raw/annotations"),
    api=Api(
        "/detect",
        "detect",
        "Return the boxes found in an uploaded image",
        {"boxes": "list[list[float]]", "labels": "list[str]", "scores": "list[float]"},
    ),
)

IMAGE_GENERATION = ProjectType(
    slug="image-generation",
    area="Images",
    summary="Learns from a folder of images and makes new ones",
    modules=(
        _SEED,
        _DEVICE,
        _TRAIN_CONFIG,
        Module("transforms", "Raw image to model input, and back"),
        Module("dataset", "One image, without a label"),
        Module("noise_schedule", "How much noise each diffusion step adds"),
        Module("model", "Build, save and load the models", "shared/torch_model.py.j2"),
        Module("plots", "Loss curves and image grids"),
        Module("train", "Train and save the best"),
        Module("sample", "Make new images"),
    ),
    commands=(
        _TRAIN,
        MakeCommand("sample", "sample", "Save new images", argument="COUNT", example="16"),
    ),
    models=(
        ModelEntry(
            "vae",
            {"lr": 0.001, "epochs": 30, "batch_size": 128, "params": {"latent_size": 64}},
        ),
        ModelEntry(
            "ddpm",
            {"lr": 0.0002, "epochs": 50, "batch_size": 64, "params": {"n_steps": 1000}},
        ),
    ),
    settings={"seed": 42, "image_size": 64, "num_workers": 0},
    builder=Builder("image_size: int, config: ModelConfig", "nn.Module"),
    packages=("matplotlib", "pillow", "torch", "torchvision"),
    best_model="best.pt",
    folders=("reports/samples",),
    api=Api(
        "/sample",
        "sample",
        "Return new images as base64 PNGs",
        {"images_png_base64": "list[str]"},
        request={"count": "int"},
    ),
)

TEXT_CLASSIFICATION = ProjectType(
    slug="text-classification",
    area="Text",
    summary="Predicts one label for a text",
    modules=(
        _TRAIN_CONFIG,
        Module("splits", "Raw texts to train, validation and test CSVs", "shared/splits.py.j2"),
        Module("features", "Text to numbers"),
        Module("model", "Build, save and load the models", "shared/table_model.py.j2"),
        Module("plots", "Numbers to figures", "shared/table_plots.py.j2"),
        Module("train", "Fit, compare, save the best", "shared/table_train.py.j2"),
        Module("evaluate", "Final score on the test set", "shared/table_evaluate.py.j2"),
        Module("predict", "One text to one label"),
    ),
    commands=(_DATA, _TRAIN, _EVAL, _predict('"win a prize"', "Predict one text")),
    models=(
        _table_model("logistic_regression", C=1.0, max_iter=1000),
        _table_model("linear_svc", C=1.0),
    ),
    settings={"seed": 42, "max_words_per_term": 2, "min_texts_per_term": 2},
    builder=Builder("config: TrainConfig, model: ModelConfig", "Pipeline"),
    packages=(*_MATPLOTLIB_TABLES, "joblib"),
    split_format="csv",
    best_model="best.joblib",
    api=Api("/predict", "predict", "Return the label of a text", _LABEL_RESPONSE, {"text": "str"}),
)

LANGUAGE_MODEL = ProjectType(
    slug="language-model",
    area="Text",
    summary="Trains a small GPT from scratch on your own text",
    modules=(
        _SEED,
        _DEVICE,
        _TRAIN_CONFIG,
        Module("tokenizer", "Text to token numbers, and back"),
        Module("splits", "Raw text to train, validation and test files"),
        Module("dataset", "A block of tokens and the same block shifted by one"),
        Module("attention", "Masked self-attention"),
        Module("model", "Build, save and load the models", "shared/torch_model.py.j2"),
        Module("plots", "Loss curves"),
        Module("train", "Train, validate, save the best"),
        Module("evaluate", "Final loss and perplexity on the test text"),
        Module("generate", "Continue a text"),
    ),
    commands=(
        _DATA,
        _TRAIN,
        _EVAL,
        MakeCommand("generate", "generate", "Continue a text", argument="INPUT", example='"To be"'),
    ),
    models=(
        ModelEntry(
            "bigram", {"lr": 0.01, "epochs": 5, "batch_size": 64, "params": {"dropout": 0.0}}
        ),
        ModelEntry(
            "small_gpt",
            {
                "lr": 0.0003,
                "epochs": 10,
                "batch_size": 64,
                "params": {"n_layers": 4, "n_heads": 4, "embedding_size": 128, "dropout": 0.1},
            },
        ),
    ),
    settings={"seed": 42, "block_size": 128, "vocabulary_size": 2000},
    builder=Builder("vocabulary_size: int, block_size: int, config: ModelConfig", "nn.Module"),
    packages=("matplotlib", "tokenizers", "torch"),
    split_format="txt",
    best_model="best.pt",
    api=Api(
        "/generate",
        "generate",
        "Continue a text",
        {"text": "str"},
        {"prompt": "str", "max_new_tokens": "int"},
    ),
)

LLM_FINE_TUNING = ProjectType(
    slug="llm-fine-tuning",
    area="Text",
    summary="Adapts an open LLM to a task with LoRA and compares it with prompting",
    modules=(
        _SEED,
        _DEVICE,
        _TRAIN_CONFIG,
        Module("splits", "Raw examples to train, validation and test JSONL"),
        Module("scoring", "Model outputs to one score"),
        Module("chat_format", "An example to chat messages"),
        Module("generation", "Load a model and answer with it"),
        Module("prompt_baseline", "The base model with a few-shot prompt: the score to beat"),
        Module("model", "The LoRA settings of each model", "shared/lora_model.py.j2"),
        Module("train", "Train each LoRA adapter with SFTTrainer"),
        Module("evaluate", "Base model and adapters on the test set"),
        Module("predict", "One prompt to one answer"),
    ),
    commands=(
        _DATA,
        MakeCommand("baseline", "prompt_baseline", "Score the base model with a prompt"),
        _TRAIN,
        _EVAL,
        _predict('"where is my order?"', "Answer one prompt"),
    ),
    models=(
        ModelEntry("lora_r8", {"rank": 8, "alpha": 16, "lr": 0.0002, "epochs": 2, "batch_size": 4}),
        ModelEntry(
            "lora_r16", {"rank": 16, "alpha": 32, "lr": 0.0002, "epochs": 2, "batch_size": 4}
        ),
    ),
    settings={"seed": 42, "base_model": "Qwen/Qwen3-0.6B", "max_new_tokens": 128},
    builder=Builder("config: ModelConfig", "LoraConfig"),
    packages=("accelerate", "datasets", "peft", "torch", "transformers", "trl"),
    split_format="jsonl",
    best_model="best",
    api=Api("/generate", "generate", "Answer one prompt", {"text": "str"}, {"prompt": "str"}),
)

AUDIO_CLASSIFICATION = ProjectType(
    slug="audio-classification",
    area="Audio",
    summary="Predicts one label for a recording",
    modules=(
        _SEED,
        _DEVICE,
        _TRAIN_CONFIG,
        Module("audio", "Load a recording at one sample rate", "shared/audio.py.j2"),
        Module("spectrogram", "Sound wave to log-mel spectrogram"),
        Module("splits", "Recordings to train, validation and test CSVs", "shared/splits.py.j2"),
        Module("dataset", "One spectrogram and its label"),
        Module("model", "Build, save and load the models", "shared/torch_model.py.j2"),
        Module("plots", "Numbers to figures", "shared/plots.py.j2"),
        Module("train", "Train, validate, save the best", "shared/torch_train.py.j2"),
        Module("evaluate", "Final score on the test set", "shared/torch_evaluate.py.j2"),
        Module("predict", "One recording to one label"),
    ),
    commands=(_DATA, _TRAIN, _EVAL, _predict("engine.wav", "Predict one recording")),
    models=(
        ModelEntry(
            "small_cnn",
            {"pretrained": False, "freeze": False, "lr": 0.001, "epochs": 15, "batch_size": 32},
        ),
        _pretrained_model("resnet18", 0.0005, 10, 32),
    ),
    settings={"seed": 42, "sample_rate": 16000, "clip_seconds": 5.0, "num_workers": 0},
    builder=Builder("n_classes: int, config: ModelConfig", "nn.Module"),
    packages=(*_MATPLOTLIB_TABLES, "librosa", "soundfile", "torch", "torchvision"),
    split_format="csv",
    best_model="best.pt",
    api=Api("/predict", "predict", "Return the label of an uploaded recording", _LABEL_RESPONSE),
)

SPEECH_TO_TEXT = ProjectType(
    slug="speech-to-text",
    area="Audio",
    summary="Fine-tunes Whisper to write down what is said in a recording",
    modules=(
        _SEED,
        _DEVICE,
        _TRAIN_CONFIG,
        Module("audio", "Load a recording at one sample rate", "shared/audio.py.j2"),
        Module("splits", "Recordings and transcripts to CSVs", "shared/splits.py.j2"),
        Module("dataset", "One recording and its transcript"),
        Module("model", "Build, save and load the models", "shared/whisper_model.py.j2"),
        Module("scoring", "Word error rate"),
        Module("plots", "Loss curves"),
        Module("train", "Train, validate, save the best"),
        Module("evaluate", "Final word error rate on the test set"),
        Module("transcribe", "One recording to text"),
    ),
    commands=(
        _DATA,
        _TRAIN,
        _EVAL,
        MakeCommand("transcribe", "transcribe", "Write down one recording", "INPUT", "meeting.wav"),
    ),
    models=(
        ModelEntry(
            "whisper_tiny",
            {"checkpoint": "openai/whisper-tiny", "lr": 0.00001, "epochs": 3, "batch_size": 16},
        ),
        ModelEntry(
            "whisper_small",
            {"checkpoint": "openai/whisper-small", "lr": 0.00001, "epochs": 3, "batch_size": 8},
        ),
    ),
    settings={"seed": 42, "sample_rate": 16000, "language": "en"},
    builder=Builder("config: ModelConfig", "WhisperForConditionalGeneration"),
    packages=(*_MATPLOTLIB_TABLES, "jiwer", "librosa", "soundfile", "torch", "transformers"),
    split_format="csv",
    best_model="best",
    api=Api("/transcribe", "transcribe", "Write down an uploaded recording", {"text": "str"}),
)

TABULAR = ProjectType(
    slug="tabular",
    area="Tables",
    summary="Predicts a class or a number from the columns of a table",
    modules=(
        _TRAIN_CONFIG,
        Module("splits", "Raw table to train, validation and test CSVs", "shared/splits.py.j2"),
        Module("features", "Columns to model input"),
        Module("model", "Build, save and load the models", "shared/table_model.py.j2"),
        Module("plots", "Numbers to figures", "shared/table_plots.py.j2"),
        Module("train", "Fit, compare, save the best", "shared/table_train.py.j2"),
        Module("evaluate", "Final score on the test set", "shared/table_evaluate.py.j2"),
        Module("predict", "One row to one answer"),
    ),
    commands=(_DATA, _TRAIN, _EVAL, _predict("row.json", "Predict one row")),
    models=(
        _table_model("logistic_regression", C=1.0, max_iter=1000),
        _table_model("hist_gradient_boosting", learning_rate=0.1, max_iter=200),
    ),
    number_models=(
        _table_model("ridge", alpha=1.0),
        _table_model("hist_gradient_boosting", learning_rate=0.1, max_iter=200),
    ),
    settings={"seed": 42, "label_column": "label"},
    builder=Builder("config: TrainConfig, model: ModelConfig", "Pipeline"),
    packages=(*_MATPLOTLIB_TABLES, "joblib"),
    split_format="csv",
    best_model="best.joblib",
    api=Api(
        "/predict",
        "predict",
        "Return the prediction for one row",
        {"prediction": "str | float"},
        _FEATURES_REQUEST,
    ),
)

TIME_SERIES = ProjectType(
    slug="time-series",
    area="Tables",
    summary="Predicts the next values of something measured over time",
    modules=(
        _TRAIN_CONFIG,
        Module("splits", "Past to train on, future to test on", "shared/splits.py.j2"),
        Module("windows", "A series to past windows and future targets"),
        Module("model", "Build, save and load the models", "shared/table_model.py.j2"),
        Module("plots", "Forecasts against what happened"),
        Module("train", "Fit, compare, save the best", "shared/table_train.py.j2"),
        Module("evaluate", "Final score on the test period", "shared/table_evaluate.py.j2"),
        Module("forecast", "The next values after the data ends"),
    ),
    commands=(
        _DATA,
        _TRAIN,
        _EVAL,
        MakeCommand("forecast", "forecast", "Predict the next values", "STEPS", "7"),
    ),
    models=(
        _table_model("seasonal_naive", season_length=7),
        _table_model("hist_gradient_boosting", learning_rate=0.1, max_iter=200),
    ),
    settings={
        "seed": 42,
        "time_column": "date",
        "value_column": "value",
        "window_size": 28,
        "horizon": 7,
    },
    builder=Builder("config: TrainConfig, model: ModelConfig", "BaseEstimator"),
    packages=(*_MATPLOTLIB_TABLES, "joblib"),
    split_format="csv",
    best_model="best.joblib",
    api=Api(
        "/forecast",
        "forecast",
        "Return the values that follow a history",
        {"values": "list[float]"},
        {"history": "list[float]", "steps": "int"},
    ),
)

CLUSTERING = ProjectType(
    slug="clustering",
    area="Tables",
    summary="Groups similar rows together, without labels",
    modules=(
        _TRAIN_CONFIG,
        Module("dataset", "Raw table to a clean one"),
        Module("features", "Columns to model input"),
        Module("model", "Build, save and load the models", "shared/table_model.py.j2"),
        Module("plots", "Clusters in two dimensions"),
        Module("train", "Fit, compare by silhouette, save the best"),
        Module("describe", "What makes each cluster different"),
        Module("predict", "One row to one cluster"),
    ),
    commands=(
        MakeCommand("data", "dataset", "Raw table to a clean one"),
        _TRAIN,
        MakeCommand("describe", "describe", "Summarise each cluster"),
        _predict("row.json", "Find the cluster of one row"),
    ),
    models=(
        _table_model("kmeans", n_clusters=5),
        _table_model("hdbscan", min_cluster_size=20),
    ),
    settings={"seed": 42},
    builder=Builder("config: TrainConfig, model: ModelConfig", "Pipeline"),
    packages=(*_MATPLOTLIB_TABLES, "joblib"),
    best_model="best.joblib",
    api=Api(
        "/predict",
        "predict",
        "Return the cluster of one row",
        {"cluster": "int"},
        _FEATURES_REQUEST,
    ),
)

ANOMALY_DETECTION = ProjectType(
    slug="anomaly-detection",
    area="Tables",
    summary="Finds the rows that do not look like the others",
    modules=(
        _TRAIN_CONFIG,
        Module("splits", "Normal rows to train on, both kinds to test on", "shared/splits.py.j2"),
        Module("features", "Columns to model input"),
        Module("model", "Build, save and load the models", "shared/table_model.py.j2"),
        Module("threshold", "From which score a row counts as an anomaly"),
        Module("plots", "Scores of normal rows and anomalies"),
        Module("train", "Fit, compare, save the best", "shared/table_train.py.j2"),
        Module("evaluate", "Final score on the test set", "shared/table_evaluate.py.j2"),
        Module("predict", "One row to a score"),
    ),
    commands=(_DATA, _TRAIN, _EVAL, _predict("row.json", "Score one row")),
    models=(
        _table_model("isolation_forest", n_estimators=200),
        _table_model("local_outlier_factor", n_neighbors=20, novelty=True),
    ),
    settings={"seed": 42, "label_column": "is_anomaly", "max_false_alarm_rate": 0.01},
    builder=Builder("config: TrainConfig, model: ModelConfig", "Pipeline"),
    packages=(*_MATPLOTLIB_TABLES, "joblib"),
    split_format="csv",
    best_model="best.joblib",
    api=Api(
        "/predict",
        "predict",
        "Say whether one row is an anomaly",
        {"score": "float", "is_anomaly": "bool"},
        _FEATURES_REQUEST,
    ),
)

RECOMMENDER = ProjectType(
    slug="recommender",
    area="Tables",
    summary="Suggests items to each user from what users liked before",
    modules=(
        _TRAIN_CONFIG,
        Module("splits", "Each user's latest interactions held out", "shared/splits.py.j2"),
        Module("interactions", "Who liked what, as a matrix"),
        Module("model", "Build, save and load the models", "shared/recommender_model.py.j2"),
        Module("metrics", "Recall and NDCG of the top suggestions"),
        Module("plots", "Score of each model"),
        Module("train", "Fit, compare, save the best"),
        Module("evaluate", "Final score on the held-out interactions"),
        Module("recommend", "One user to a list of items"),
    ),
    commands=(
        _DATA,
        _TRAIN,
        _EVAL,
        MakeCommand("recommend", "recommend", "Suggest items to one user", "USER", "42"),
    ),
    models=(
        _table_model("popularity", days=30),
        _table_model("matrix_factorization", n_factors=32, n_epochs=20),
    ),
    settings={"seed": 42, "top_k": 10},
    builder=Builder("config: TrainConfig, model: ModelConfig", "Recommender"),
    packages=(*_MATPLOTLIB_TABLES, "joblib", "numpy", "scipy"),
    split_format="csv",
    best_model="best.joblib",
    api=Api(
        "/recommend",
        "recommend",
        "Suggest items to one user",
        {"item_ids": "list[str]"},
        {"user_id": "str", "count": "int"},
    ),
)

LLM_APP = ProjectType(
    slug="llm-app",
    area="Apps",
    summary="Answers with an LLM: chat, extraction, RAG, an agent or MCP",
    modules=(
        _APP_CONFIG,
        Module("llm", "The only file that calls the model"),
        Module("schemas", "The shape of a structured answer"),
        _PROMPT_FILES,
        Module("answer", "One question to one answer"),
        Module("evals/graders", "One answer to a score", in_package=False),
        Module("evals/run_evals", "Every golden question to a score table", in_package=False),
    ),
    commands=(
        MakeCommand("ask", "answer", "Ask one question", "INPUT", '"how do returns work?"'),
        MakeCommand("evals", "evals/run_evals", "Score every golden question", in_package=False),
    ),
    models=(),
    settings={"prompt": "answer_v1"},
    packages=("pydantic",),
    asks_provider=True,
    options=(
        "rag",
        "hybrid-search",
        "agent",
        "mcp-server",
        "mcp-client",
        "guardrails",
        "tracing",
    ),
    folders=("evals/results",),
    api=Api("/chat", "chat", "Answer one message", {"text": "str"}, {"message": "str"}),
)

AGENT_HARNESS = ProjectType(
    slug="agent-harness",
    area="Apps",
    summary="Runs an agent in a loop you build, with permissions and limits",
    modules=(
        _APP_CONFIG,
        Module("tools", "What the agent can do in the sandbox folder"),
        Module("llm", "The only file that calls the model"),
        _PROMPT_FILES,
        Module("permissions", "Allow, ask or deny each tool call"),
        Module("limits", "When to stop or warn, and how much output to keep"),
        Module("run_log", "One JSON line per event, enough to rebuild a run"),
        Module("loop", "Call the model, run its tools, repeat"),
        Module("evals/graders", "One run to a score", in_package=False),
        Module("evals/run_evals", "Every task to a score table", in_package=False),
    ),
    commands=(
        MakeCommand("run", "loop", "Give the agent one task", "INPUT", '"plan my trip"'),
        MakeCommand("evals", "evals/run_evals", "Score every task", in_package=False),
    ),
    models=(),
    settings={
        "prompt": "agent_v1",
        "max_steps": 20,
        "token_budget": 50_000,
        "max_output_chars": 2000,
        "command_timeout": 30,
    },
    asks_provider=True,
    options=("agent-sdk",),
    unavailable_options=("api", "docker", "tracking", "notebook"),
    folders=("evals/results", "runs"),
)

MCP_SERVER = ProjectType(
    slug="mcp-server",
    area="Apps",
    summary="Gives AI apps tools and data to use, over MCP",
    modules=(
        Module("tools", "Functions an AI app can call"),
        Module("resources", "Data an AI app can read"),
        Module("prompts", "Ready-made prompts an AI app can offer"),
        Module("server", "Register all three and start the server"),
        Module("try_server", "Connect as an AI app would, and call one tool"),
    ),
    commands=(MakeCommand("try", "try_server", "Connect to the server and call one tool"),),
    models=(),
    packages=("mcp",),
    unavailable_options=("api", "tracking", "notebook"),
)

EMBEDDING_SEARCH = ProjectType(
    slug="embedding-search",
    area="Apps",
    summary="Finds texts by meaning instead of exact words",
    modules=(
        _APP_CONFIG,
        _DEVICE,
        Module("documents", "Read the texts to search in"),
        Module("embed", "Text to vectors"),
        Module("index", "Save, load and query the vectors"),
        Module("search", "One question to the closest texts"),
        Module("evals/run_evals", "How often the right text is found", in_package=False),
    ),
    commands=(
        MakeCommand("index", "index", "Embed and save every text"),
        MakeCommand("search", "search", "Find the closest texts", "INPUT", '"broken screen"'),
        MakeCommand("evals", "evals/run_evals", "Score every golden question", in_package=False),
    ),
    models=(
        ModelEntry("intfloat/multilingual-e5-small", {"batch_size": 64}),
        ModelEntry(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", {"batch_size": 64}
        ),
    ),
    settings={"top_k": 5},
    packages=("numpy", "sentence-transformers", "torch"),
    folders=("data/raw", "data/processed", "evals/results"),
    api=Api(
        "/search",
        "search",
        "Return the texts closest to a query",
        {"texts": "list[str]", "scores": "list[float]"},
        {"query": "str", "count": "int"},
    ),
)

REINFORCEMENT_LEARNING = ProjectType(
    slug="reinforcement-learning",
    area="Other",
    summary="Trains an agent that learns by trying actions and getting rewards",
    modules=(
        _SEED,
        _TRAIN_CONFIG,
        Module("envs/gridworld", "The world: states, actions and rewards"),
        Module("agents/base_agent", "What every agent can do"),
        Module("agents/random_agent", "Random actions: the score to beat"),
        Module("agents/q_learning", "A table of values, updated after every step"),
        Module("agents/ppo", "A neural network policy from Stable-Baselines3"),
        Module("model", "Build, save and load the agents", "shared/rl_model.py.j2"),
        Module("episodes", "Play episodes and add up the rewards"),
        Module("plots", "Reward over time"),
        Module("train", "Train every agent, save the best"),
        Module("evaluate", "Average reward over several seeds"),
        Module("play", "Watch the best agent play one episode"),
    ),
    commands=(_TRAIN, _EVAL, MakeCommand("play", "play", "Watch one episode")),
    models=(
        _table_model("q_learning", learning_rate=0.1, discount=0.99, min_epsilon=0.05),
        _table_model("ppo", learning_rate=0.0003, discount=0.99),
    ),
    settings={"seed": 42, "n_episodes": 1000, "n_eval_episodes": 100, "max_steps": 50},
    builder=Builder("env: GridWorld, config: TrainConfig, model: ModelConfig", "BaseAgent"),
    packages=("gymnasium", "matplotlib", "numpy", "stable-baselines3", "torch"),
    best_model="best",
    api=Api(
        "/act",
        "act",
        "Return the action to take in a state",
        {"action": "int"},
        {"state": "int"},
    ),
)

PROJECT_TYPES: tuple[ProjectType, ...] = (
    IMAGE_CLASSIFICATION,
    SEGMENTATION,
    OBJECT_DETECTION,
    IMAGE_GENERATION,
    TEXT_CLASSIFICATION,
    LANGUAGE_MODEL,
    LLM_FINE_TUNING,
    AUDIO_CLASSIFICATION,
    SPEECH_TO_TEXT,
    TABULAR,
    TIME_SERIES,
    CLUSTERING,
    ANOMALY_DETECTION,
    RECOMMENDER,
    LLM_APP,
    AGENT_HARNESS,
    MCP_SERVER,
    EMBEDDING_SEARCH,
    REINFORCEMENT_LEARNING,
)

TYPES_BY_SLUG = {project_type.slug: project_type for project_type in PROJECT_TYPES}
