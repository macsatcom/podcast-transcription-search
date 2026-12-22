"""Setting key names and their defaults. The single place these are defined."""

OPENROUTER_API_KEY = "openrouter_api_key"
ABS_URL = "abs_url"
ABS_API_KEY = "abs_api_key"

EMBEDDING_MODEL = "embedding_model"
DEFAULT_EMBEDDING_MODEL = "openai/text-embedding-3-large"

# Empty means: 3072 (and no `dimensions` request param) for the legacy model, else the default.
EMBEDDING_DIMENSIONS = "embedding_dimensions"
DEFAULT_EMBEDDING_DIMENSIONS = 2048
LEGACY_EMBEDDING_DIMENSIONS = 3072  # text-embedding-3-large native size; existing data
SUPPORTED_EMBEDDING_DIMENSIONS = (LEGACY_EMBEDDING_DIMENSIONS, DEFAULT_EMBEDDING_DIMENSIONS)

# Prepended to search queries only, never to documents (e.g. Qwen3 instruction prefix).
EMBEDDING_QUERY_PREFIX = "embedding_query_prefix"

SEMANTIC_DISTANCE_THRESHOLD = "semantic_distance_threshold"
DEFAULT_DISTANCE_THRESHOLD = 0.65  # calibrated for text-embedding-3-large query→chunk distances

SUMMARIZATION_MODEL = "summarization_model"
DEFAULT_SUMMARIZATION_MODEL = "openai/gpt-4o-mini"

TRANSCRIPTION_MODEL = "transcription_model"
DEFAULT_TRANSCRIPTION_MODEL = "openai/gpt-audio-mini"

SELF_HOSTED_WHISPER_URL = "self_hosted_whisper_url"
DEFAULT_SELF_HOSTED_WHISPER_URL = "http://192.168.1.75:9000"

NOTIFY_URL = "notify_url"
NOTIFY_ON_READY = "notify_on_ready"

# USD per UTC calendar month; empty or 0 means no cap.
MONTHLY_BUDGET_USD = "monthly_budget_usd"

# Episodes processed at the same time; empty means the MAX_CONCURRENT_PROCESSING env default.
MAX_CONCURRENT_PROCESSING = "max_concurrent_processing"
MIN_CONCURRENT_PROCESSING = 1
MAX_CONCURRENT_PROCESSING_LIMIT = 8

# Empty means reranking is disabled.
RERANK_MODEL = "rerank_model"
# "true" opts the public portal search into (paid) reranking.
RERANK_PORTAL = "rerank_portal"

# System-managed (not in the settings allow-list): the (model, dims) being migrated away from.
# Set when a settings save changes the effective embedding config; cleared when the re-embed finishes.
EMBEDDING_PREVIOUS_MODEL = "embedding_previous_model"
EMBEDDING_PREVIOUS_DIMENSIONS = "embedding_previous_dimensions"
