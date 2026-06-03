import os

os.environ.setdefault("USER", "questions_searcher")
os.environ.setdefault("LOGNAME", "questions_searcher")
os.environ.setdefault("HOME", "/tmp")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/.cache")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor")

import faiss
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.config import DEFAULT_DIR, INDEX_BATCH_SIZE, INDEX_SHOW_PROGRESS_BAR, ML_DEVICE
from src.logger import LogLevel, stdout_log
from src.s3 import s3_load_model_dir


def _cuda_is_usable() -> bool:
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        torch.empty(1, device="cuda")
        return True
    except Exception as e:
        stdout_log(f"CUDA недоступна, будет использоваться CPU: {e}", LogLevel.WARN)
        return False


def resolve_model_device(preferred_device: str | None = None) -> str:
    device = (preferred_device or ML_DEVICE or "auto").strip().lower()
    if device in {"", "auto"}:
        return "cuda" if _cuda_is_usable() else "cpu"
    if device == "cuda" and not _cuda_is_usable():
        stdout_log(
            "Запрошена CUDA, но она недоступна. Используется CPU.",
            LogLevel.WARN,
        )
        return "cpu"
    return device


def _is_cuda_error(error: Exception) -> bool:
    message = str(error).lower()
    return any(
        marker in message
        for marker in (
            "cuda",
            "cudnn",
            "nvidia",
            "driver",
            "no kernel image",
            "gpu",
        )
    )


def encode_messages(
    messages: list[str],
    model: SentenceTransformer,
    batch_size: int = INDEX_BATCH_SIZE,
) -> np.ndarray:
    embeddings = model.encode(
        messages,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=INDEX_SHOW_PROGRESS_BAR,
    )
    return np.ascontiguousarray(embeddings, dtype="float32")


def build_embedding_index_from_embeddings(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    embeddings = np.ascontiguousarray(embeddings, dtype="float32")
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("Нельзя построить FAISS-индекс без эмбеддингов")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)  # type: ignore
    return index


def build_embedding_index(messages, model: SentenceTransformer) -> faiss.IndexFlatIP:
    embeddings = encode_messages(messages, model)
    return build_embedding_index_from_embeddings(embeddings)


def load_embedding_model(model_path: str = "models/bi_encoder") -> SentenceTransformer:
    try:
        s3_load_model_dir(f"{model_path}.tar.gz", f"/{model_path}")
    except Exception as e:
        stdout_log(f"Ошибка загрузки bi-encoder модели: {e}", LogLevel.FATAL)
        raise

    device = resolve_model_device()
    try:
        return SentenceTransformer(f"{DEFAULT_DIR}/{model_path}", device=device)
    except Exception as e:
        if device == "cuda" and _is_cuda_error(e):
            stdout_log(
                f"CUDA не смогла загрузить bi-encoder, повторяю на CPU: {e}",
                LogLevel.WARN,
            )
            return SentenceTransformer(f"{DEFAULT_DIR}/{model_path}", device="cpu")
        raise


def load_model(
    model_path: str = "models/bi_encoder",
    cross_encoder_path: str = "models/cross_encoder",
):
    try:
        s3_load_model_dir(f"{model_path}.tar.gz", f"/{model_path}")
        s3_load_model_dir(f"{cross_encoder_path}.tar.gz", f"/{cross_encoder_path}")
    except Exception as e:
        stdout_log(f"Ошибка загрузки моделей: {e}", LogLevel.FATAL)
        raise

    device = resolve_model_device()
    try:
        model = SentenceTransformer(f"{DEFAULT_DIR}/{model_path}", device=device)
        cross_encoder = CrossEncoder(f"{DEFAULT_DIR}/{cross_encoder_path}", device=device)
    except Exception as e:
        if device == "cuda" and _is_cuda_error(e):
            stdout_log(
                f"CUDA не смогла загрузить модели, повторяю на CPU: {e}",
                LogLevel.WARN,
            )
            model = SentenceTransformer(f"{DEFAULT_DIR}/{model_path}", device="cpu")
            cross_encoder = CrossEncoder(f"{DEFAULT_DIR}/{cross_encoder_path}", device="cpu")
        else:
            raise
    return model, cross_encoder


def search_with_rerank(
    query: str,
    model: SentenceTransformer,
    cross_encoder: CrossEncoder,
    index: faiss.IndexFlatIP,
    ids: list[str],
    texts: list[str],
    top_k_faiss: int = 100,
    top_k_final: int = 5,
):
    query_embed = model.encode([query], normalize_embeddings=True)
    scores, idxs = index.search(query_embed, top_k_faiss)  # type: ignore

    candidates = []
    for score, idx in zip(scores[0], idxs[0]):
        candidates.append(
            {
                "id": ids[idx],
                "text": texts[idx],
                "url": f"https://time.tbank.ru/tinkoff/pl/{ids[idx]}",
                "score": score,
            }
        )

    pairs = [(query, c["text"]) for c in candidates]

    scores = cross_encoder.predict(pairs)

    for i, score in enumerate(scores):
        candidates[i]["rerank_score"] = float(score)

    candidates = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
    return candidates[:top_k_final]
