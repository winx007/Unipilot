"""Tunable configuration for the PAF-IAST university RAG system.

Every external dependency (LLM model, endpoint, API key, embedding model,
OAuth secret, retrieval knobs) is read from environment variables, with a
`.env` file as the editable home for them:

    university rag/.env        <- primary (created automatically if missing)
    university rag/rag/.env    <- fallback
    real environment           <- always wins over .env

Defaults below keep the system running even when no .env exists.
Safe limits are noted where they matter.
"""
import os

from dotenv import dotenv_values

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # .../university rag

# --- .env loading --------------------------------------------------------------
_env = {}
for _candidate in (os.path.join(BASE_DIR, ".env"),
                   os.path.join(BASE_DIR, "rag", ".env")):
    _env = dotenv_values(_candidate)
    if _env:
        break


def _get(key: str, default: str) -> str:
    """real environment > .env file > built-in default"""
    if os.environ.get(key):
        return os.environ[key]
    v = _env.get(key)
    return v if v not in (None, "") else default


LOG_DIR = os.path.join(BASE_DIR, "rag", "logs")

# --- LLM (any LangChain provider: OpenAI, Claude, Gemini, Groq, Ollama, ...) ----
# LLM_PROVIDER: "auto" (detect from model/URL), or any LangChain provider name:
#   openai (any OpenAI-compatible endpoint), anthropic/claude, google_genai,
#   groq, ollama, mistralai, cohere, deepseek, xai, together, fireworks, bedrock...
# The provider's integration package must be installed (pip install langchain-<provider>).
LLM_PROVIDER = _get("RAG_LLM_PROVIDER", "auto")
LLM_BASE_URL = _get("RAG_LLM_BASE_URL", "http://localhost:20128/v1")
LLM_MODEL = _get("RAG_LLM_MODEL", "agnes/agnes-2.5-flash")
LLM_API_KEY = _get("RAG_LLM_API_KEY", "sk-none")   # keep non-empty; local gateways ignore it
LLM_TEMPERATURE = float(_get("RAG_LLM_TEMPERATURE", "0.1"))   # 0.0-0.3 keeps answers grounded
LLM_MAX_TOKENS = int(_get("RAG_LLM_MAX_TOKENS", "500"))       # answers are short + cited

# --- Embedding (MUST match the model the FAISS index was built with) -----------
# The index is 384-d. all-MiniLM-L6-v2 = 384d. all-mpnet-base-v2 = 768d (mismatch).
EMBEDDING_MODEL = _get("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# --- Vector database -------------------------------------------------------------
DB_DIR = os.path.join(BASE_DIR, "pafiast_vector_db")
INDEX_PATH = os.path.join(DB_DIR, "pafiast_faiSS_index.faiss")
META_PATH = os.path.join(DB_DIR, "pafiast_chunk_metadata.jsonl")

# --- Retrieval -------------------------------------------------------------------
TOP_K = int(_get("RAG_TOP_K", "5"))                 # chunks sent to the LLM per query (3-8)
MIN_SCORE = float(_get("RAG_MIN_SCORE", "0.30"))     # below this the corpus has no answer -> refuse

# --- Roles / access ---------------------------------------------------------------
ROLE_ALLOWED = {
    "student": {"00_Site_Menu_Documents", "01_Forms_New_Students", "02_Forms_Students",
                "03_Academic_Guides_Policies", "04_IT_Manuals_Proformas",
                "05_Newsletter_Magazine", "06_Academic_Schedules", "10_Act_Statutes",
                "11_Fee_Structure"},
    "faculty": {"00_Site_Menu_Documents", "01_Forms_New_Students", "02_Forms_Students",
                "03_Academic_Guides_Policies", "04_IT_Manuals_Proformas",
                "05_Newsletter_Magazine", "06_Academic_Schedules", "09_Reports",
                "10_Act_Statutes", "11_Fee_Structure"},
}
DEFAULT_ROLE = _get("RAG_DEFAULT_ROLE", "student")
# 07_Admission_Ads and 08_Notice_Board are never served (ads / PII merit lists)

REFUSAL_MESSAGE = ("I could not find this in the PAF-IAST knowledge base. "
                   "For further details, please visit the admin block.")

# --- OAuth (local issuer — swap issuer for a real IdP when the backend lands) -----
OAUTH_AUDIENCE = _get("RAG_OAUTH_AUDIENCE", "pafiast-rag")
OAUTH_ISSUER = _get("RAG_OAUTH_ISSUER", "local-dev")
OAUTH_TTL_SECONDS = int(_get("RAG_OAUTH_TTL_SECONDS", str(8 * 3600)))  # tokens valid 8h
OAUTH_SECRET = _get("RAG_OAUTH_SECRET", "dev-secret-change-me")        # change on any shared deploy

# --- Semantic cache (free cost avoidance) -----------------------------------------
CACHE_THRESHOLD = float(_get("RAG_CACHE_THRESHOLD", "0.92"))  # cosine "same query" (0.90-0.95)
CACHE_TTL_SECONDS = int(_get("RAG_CACHE_TTL_SECONDS", str(24 * 3600)))
CACHE_MAX_ENTRIES = int(_get("RAG_CACHE_MAX_ENTRIES", "5000"))  # ~1 MB RAM ceiling

# --- Observability ------------------------------------------------------------------
OBSERVABILITY_LOG = os.path.join(LOG_DIR, "observability.jsonl")

# --- .env bootstrapping ---------------------------------------------------------------
# First run creates .env with the current effective values so the user has one
# editable file; later runs never overwrite a user-edited .env.
_ENV_PATH = os.path.join(BASE_DIR, ".env")
if not os.path.exists(_ENV_PATH):
    with open(_ENV_PATH, "w", encoding="utf-8") as fh:
        fh.write(
            "# PAF-IAST RAG configuration — edit and save; takes effect on next run.\n"
            "# Precedence: real environment variables > this file > defaults.\n\n"
            "# --- LLM provider: \"auto\", or any LangChain provider name (openai,\n"
            "#     anthropic/claude, google_genai/gemini, groq, ollama, mistralai, ...) ---\n"
            f"RAG_LLM_PROVIDER={LLM_PROVIDER}\n\n"
            "# --- LLM (any OpenAI-compatible endpoint: OmniRoute, OpenAI, Ollama, ...) ---\n"
            f"RAG_LLM_BASE_URL={LLM_BASE_URL}\n"
            f"RAG_LLM_MODEL={LLM_MODEL}\n"
            f"RAG_LLM_API_KEY={LLM_API_KEY}\n"
            f"RAG_LLM_TEMPERATURE={LLM_TEMPERATURE}\n"
            f"RAG_LLM_MAX_TOKENS={LLM_MAX_TOKENS}\n\n"
            "# --- Embedding: MUST match the model the FAISS index was built with ---\n"
            f"RAG_EMBEDDING_MODEL={EMBEDDING_MODEL}\n\n"
            "# --- Retrieval / cache tuning ---\n"
            f"RAG_TOP_K={TOP_K}\n"
            f"RAG_MIN_SCORE={MIN_SCORE}\n"
            f"RAG_CACHE_THRESHOLD={CACHE_THRESHOLD}\n\n"
            "# --- OAuth local issuer (change the secret before sharing the app) ---\n"
            f"RAG_OAUTH_SECRET={OAUTH_SECRET}\n"
        )
