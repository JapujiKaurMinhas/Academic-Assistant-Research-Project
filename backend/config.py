# Centralized Configuration for Document Intelligence Pipeline

# Conservative token budget for Groq models
MAX_INPUT_TOKENS = 3000       # Target budget for individual prompt input tokens
MAX_OUTPUT_TOKENS = 1000      # Target budget for individual LLM responses

# Text chunking specifications (optimized for free-tier 8,000 TPM token limits)
CHUNK_SIZE = 4000             # Text chunk size in characters (approx. 1000 tokens)
CHUNK_OVERLAP = 400           # Overlap in characters (approx. 100 tokens)
MAX_DOCUMENT_CHUNKS = 5       # Max chunks to process in order to control API load and rate limits

# API rate limit safeguards
REQUEST_DELAY = 1.8           # Time in seconds to pause between sequential API requests
MAX_RETRIES = 5               # Number of retries on Groq Rate Limit / transient errors

# Groq LLM model identifiers (adapted to account-specific active models)
LLM_MODEL_INTEL = "openai/gpt-oss-20b"        # Fast model for summarization/intel
LLM_MODEL_VERSATILE = "qwen/qwen3.8-27b"      # Strong model for detailed explanations, quizzes, etc.
