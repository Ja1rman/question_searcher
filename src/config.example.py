import os


# Copy this file to config.py and replace placeholders with your company values.

DEFAULT_DIR = os.getenv("DEFAULT_DIR", "/tmp")


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_list(name: str) -> list[str]:
    return [item.strip() for item in os.getenv(name, "").split(",") if item.strip()]


# Messenger bot token. Keep it in env/secret storage, never in git.
TIME_BOT_TOKEN = os.getenv("TIME_BOT_TOKEN")
TIME_DRIVER_CONFIG = {
    "url": os.getenv("TIME_API_HOST", "messenger.example.com"),
    "scheme": os.getenv("TIME_API_SCHEME", "https"),
    "port": _env_int("TIME_API_PORT", 443),
    "token": TIME_BOT_TOKEN,
}

# Workflow/system bot user ids. Messages from these users can be cleaned by header/footer rules.
BOTS_IDS = [
    "workflow_bot_user_id",
    "support_bot_user_id",
]

# Logging metadata.
SAGE_ENV = os.getenv("SAGE_ENV", "test")
SAGE_SYSTEM = os.getenv("SAGE_SYSTEM", "questions-searcher")
SAGE_SERVER = os.getenv("SAGE_SERVER", "local")
SAGE_GROUP = os.getenv("SAGE_GROUP", "support")
POD_NAME = os.getenv("POD_NAME", "local")

# S3-compatible storage for sources, cleaned messages, model archives and FAISS indexes.
S3_SECRET_KEY = os.getenv("S3_SECRET_KEY")
S3_ACCESS_KEY = os.getenv("S3_ACCESS_KEY")
S3_HOST = os.getenv("S3_HOST", "s3.example.com")
S3_BUCKET = os.getenv("S3_BUCKET", "questions-searcher")

# Optional summarizer endpoint. Leave answer=False in TIME_CHANNELS if you do not use it.
SUMMARIZER_URL = os.getenv("SUMMARIZER_URL", "https://summarizer.example.com/answer")

# Optional: update only one channel id.
TIME_UPDATE_ID = os.getenv("TIME_UPDATE_ID", "")

MODELS_PATH = os.getenv("MODELS_PATH", "/models")
SOURCE_PATH = os.getenv("SOURCE_PATH", "/sources")

# auto tries CUDA first and falls back to CPU when CUDA is not usable.
ML_DEVICE = os.getenv("ML_DEVICE", "auto")

# Index update settings.
INDEX_GROUPS = _env_list("INDEX_GROUPS")
INDEX_BATCH_SIZE = _env_int("INDEX_BATCH_SIZE", 64)
INDEX_SHOW_PROGRESS_BAR = _env_bool("INDEX_SHOW_PROGRESS_BAR", False)
INDEX_FORCE_REBUILD = _env_bool("INDEX_FORCE_REBUILD", False)
INDEX_EMBEDDINGS_CACHE_VERSION = os.getenv("INDEX_EMBEDDINGS_CACHE_VERSION", "1")

_CI_NODE_INDEX = _env_int("CI_NODE_INDEX", 0)
_CI_NODE_TOTAL = _env_int("CI_NODE_TOTAL", 1)
INDEX_SHARD_TOTAL = _env_int("INDEX_SHARD_TOTAL", _CI_NODE_TOTAL)
INDEX_SHARD_INDEX = _env_int(
    "INDEX_SHARD_INDEX",
    max(_CI_NODE_INDEX - 1, 0) if _CI_NODE_INDEX else 0,
)


TIME_CHANNELS_GROUPS = {
    "support": {
        # Human-readable channel name shown in bot answers.
        "channels_names": "~support-questions",
        # Markers used to remove workflow templates and keep only the actual question.
        "regex": {
            "header": [
                "**Question:**",
                "**Problem description:**",
            ],
            "footer": [
                "**Ticket:**",
                "**Priority:**",
            ],
        },
    },
    "plain_chat": {
        "channels_names": "~plain-chat",
        # Empty rules mean that the full root post text is indexed.
        "regex": {
            "header": [],
            "footer": [],
        },
    },
}


TIME_CHANNELS = {
    "channel_id_from_messenger": {
        # Start message id. Only newer messages are collected into the knowledge base.
        "post_after": "message_id_to_start_after",
        # If True, the bot can answer in this channel. If False, the channel is indexed only.
        "questions_searcher": True,
        # If True, the bot can add a short AI summary from SUMMARIZER_URL.
        "answer": False,
        # Users for which workflow cleanup rules are applied.
        "regex_users_ids": BOTS_IDS,
        # Minimum cross-encoder score required to answer.
        "answer_rate": 0.8,
        # Must exist in TIME_CHANNELS_GROUPS.
        "group": "support",
        # Use True when the question is often split across several author messages in a thread.
        "concat_thread_messages_from_author": False,
    },
    "plain_chat_channel_id": {
        "post_after": None,
        "questions_searcher": True,
        "answer": False,
        "regex_users_ids": [],
        "answer_rate": 0.85,
        "group": "plain_chat",
    },
}
