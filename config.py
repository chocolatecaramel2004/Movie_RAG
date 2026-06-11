import os
from pathlib import Path
from dotenv import load_dotenv, set_key

BASE_DIR = Path(__file__).parent
ENV_FILE = BASE_DIR / ".env"
MOVIEQA_DIR = BASE_DIR / "MovieQA"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"


def load_config():
    """Load environment variables from .env file."""
    load_dotenv(ENV_FILE)


def get_api_key() -> str | None:
    """Return the OpenAI API key, or None if not configured."""
    load_config()
    return os.environ.get("OPENAI_API_KEY") or None


def save_api_key(key: str) -> None:
    """Persist the OpenAI API key to .env and update the current process env."""
    ENV_FILE.touch(exist_ok=True)
    set_key(str(ENV_FILE), "OPENAI_API_KEY", key.strip())
    os.environ["OPENAI_API_KEY"] = key.strip()


def get_proxy() -> str | None:
    """Return the HTTP proxy URL, or None if not configured."""
    load_config()
    return os.environ.get("OPENAI_PROXY") or None


def save_proxy(proxy: str) -> None:
    """Persist the proxy URL to .env. Pass empty string to clear."""
    ENV_FILE.touch(exist_ok=True)
    set_key(str(ENV_FILE), "OPENAI_PROXY", proxy.strip())
    if proxy.strip():
        os.environ["OPENAI_PROXY"] = proxy.strip()
    else:
        os.environ.pop("OPENAI_PROXY", None)


def is_index_built() -> bool:
    """Return True if the embedding index cache files exist on disk."""
    return (
        (VECTOR_STORE_DIR / "embeddings.npy").exists()
        and (VECTOR_STORE_DIR / "metadata.json").exists()
    )
