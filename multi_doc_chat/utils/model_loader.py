import json
import os
import sys
import hashlib
import re
import math
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEndpointEmbeddings, HuggingFaceEmbeddings

_LOCAL_EMBEDDINGS_CACHE: dict[str, HuggingFaceEmbeddings] = {}


class LocalHashEmbeddings:
    """Small deterministic local embeddings with no external model or API dependency."""

    dimensions = 384

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = [token for token in re.split(r"[^a-z0-9]+", text.lower()) if token]
        if not tokens:
            return vector

        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
            index = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def __call__(self, text: str) -> list[float]:
        return self._embed(text)

from multi_doc_chat.exception.custom_exception import DocumentPortalException
from multi_doc_chat.logger import GLOBAL_LOGGER as log
from multi_doc_chat.utils.config_loader import load_config


class ApiKeyManager:
    def __init__(self):
        self.api_keys = {}
        raw = os.getenv("apikeyliveclass")

        if raw:
            try:
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise ValueError("apikeyliveclass is not a valid JSON object")
                self.api_keys.update(parsed)
                log.info("Loaded API keys from ECS secret")
            except Exception as e:
                log.warning("Failed to parse apikeyliveclass JSON", error=str(e))

        self._load_individual_keys([
            "GROQ_API_KEY",
            "GOOGLE_API_KEY",
            "OPENAI_API_KEY",
            "OPENROUTER_API_KEY",
            "YOUR_OPENROUTER_API_KEY",
            "HUGGINGFACEHUB_API_TOKEN",
        ])

    def _load_individual_keys(self, keys):
        for key in keys:
            if key not in self.api_keys:
                env_val = os.getenv(key)
                if env_val:
                    self.api_keys[key] = env_val
                    log.info(f"Loaded {key} from individual env var")

    def get(self, key: str, fallback_keys: list[str] | None = None) -> str:
        value = self.api_keys.get(key)
        if not value and fallback_keys:
            for alias in fallback_keys:
                value = self.api_keys.get(alias) or os.getenv(alias)
                if value:
                    break
        if not value:
            raise KeyError(f"API key for {key} is missing")
        return value


class ModelLoader:
    def __init__(self):
        if os.getenv("ENV", "local").lower() != "production":
            load_dotenv(override=True)
            log.info("Running in LOCAL mode: .env loaded")
        else:
            log.info("Running in PRODUCTION mode")

        self.api_key_mgr = ApiKeyManager()
        self.config = load_config()
        log.info("YAML config loaded", config_keys=list(self.config.keys()))

    def load_embeddings(self):
        embedding_config = self.config.get("embedding_model", {})
        provider = embedding_config.get("provider", "local_hash")
        model_name = embedding_config.get("model_name")
        base_url = embedding_config.get("base_url")

        log.info("Loading embeddings", provider=provider, model=model_name)

        if provider == "local_hash":
            return LocalHashEmbeddings()

        if provider == "google":
            return GoogleGenerativeAIEmbeddings(
                model=model_name,
                google_api_key=self.api_key_mgr.get("GOOGLE_API_KEY"),
            )

        if provider == "openai":
            return OpenAIEmbeddings(
                model=model_name,
                api_key=self.api_key_mgr.get(
                    "OPENAI_API_KEY",
                    fallback_keys=["OPENROUTER_API_KEY", "YOUR_OPENROUTER_API_KEY"],
                ),
            )

        if provider == "openrouter":
            return OpenAIEmbeddings(
                model=model_name,
                api_key=self.api_key_mgr.get(
                    "OPENROUTER_API_KEY",
                    fallback_keys=["OPENAI_API_KEY", "YOUR_OPENROUTER_API_KEY"],
                ),
                base_url=base_url,
            )

        if provider == "huggingface":
            try:
                hf_token = self.api_key_mgr.get("HUGGINGFACEHUB_API_TOKEN")
                embeddings = HuggingFaceEndpointEmbeddings(
                    model=model_name,
                    huggingfacehub_api_token=hf_token,
                )
                # Smoke-test the API to confirm it's reachable
                embeddings.embed_query("test")
                log.info("HuggingFace Inference API embeddings loaded", model=model_name)
                return embeddings
            except KeyError:
                log.warning("HUGGINGFACEHUB_API_TOKEN missing; using local HuggingFaceEmbeddings", model=model_name)
                if model_name not in _LOCAL_EMBEDDINGS_CACHE:
                    try:
                        # Skip Hub HEAD checks when model is already cached locally
                        _LOCAL_EMBEDDINGS_CACHE[model_name] = HuggingFaceEmbeddings(
                            model_name=model_name,
                            model_kwargs={"local_files_only": True},
                        )
                    except Exception:
                        _LOCAL_EMBEDDINGS_CACHE[model_name] = HuggingFaceEmbeddings(model_name=model_name)
                return _LOCAL_EMBEDDINGS_CACHE[model_name]
            except Exception as e:
                log.error("HuggingFace Inference API failed to load", error=str(e), model=model_name)
                raise DocumentPortalException(f"HuggingFace Inference API failed: {e}", sys)

        raise DocumentPortalException(
            f"Unsupported embedding provider: {provider}", sys
        )

    def load_llm(self, provider_override: str | None = None):
        llm_block = self.config.get("llm", {})
        provider_key = provider_override or os.getenv("LLM_PROVIDER", "groq")
        provider_key = provider_key.strip().strip('"').strip("'").lower()

        if provider_key != "groq":
            log.warning("Ignoring non-Groq provider request", requested_provider=provider_key)
            provider_key = "groq"

        if "groq" not in llm_block:
            raise ValueError("Groq is not configured")

        llm_config = llm_block[provider_key]
        provider = llm_config.get("provider")
        model_name = llm_config.get("model_name")
        temperature = llm_config.get("temperature", 0.2)
        max_tokens = llm_config.get("max_output_tokens", 2048)
        base_url = llm_config.get("base_url")

        log.info("Loading LLM", provider=provider, model=model_name)

        if provider == "google":
            return ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=self.api_key_mgr.get("GOOGLE_API_KEY"),
                temperature=temperature,
                max_output_tokens=max_tokens,
            )

        if provider == "groq":
            return ChatGroq(
                model=model_name,
                api_key=self.api_key_mgr.get("GROQ_API_KEY"),
                temperature=temperature,
            )

        if provider == "openai":
            return ChatOpenAI(
                model=model_name,
                api_key=self.api_key_mgr.get(
                    "OPENAI_API_KEY",
                    fallback_keys=["OPENROUTER_API_KEY", "YOUR_OPENROUTER_API_KEY"],
                ),
                temperature=temperature,
                max_tokens=max_tokens,
                base_url=base_url,
            )

        if provider == "openrouter":
            return ChatOpenAI(
                model=model_name,
                api_key=self.api_key_mgr.get(
                    "OPENROUTER_API_KEY",
                    fallback_keys=["OPENAI_API_KEY", "YOUR_OPENROUTER_API_KEY"],
                ),
                temperature=temperature,
                max_tokens=max_tokens,
                base_url=base_url,
            )

        log.error("Unsupported LLM provider", provider=provider)
        raise ValueError(f"Unsupported LLM provider: {provider}")


if __name__ == "__main__":
    loader = ModelLoader()
    embeddings = loader.load_embeddings()
    print(f"Embedding Model Loaded: {embeddings}")
    result = embeddings.embed_query("Hello, how are you?")
    print(f"Embedding Result: {result}")

    llm = loader.load_llm()
    print(f"LLM Loaded: {llm}")
    response = llm.invoke("Hello, how are you?")
    print(f"LLM Result: {response}")