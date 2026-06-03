import hashlib
import io

import numpy as np

from src.ml import (
    build_embedding_index_from_embeddings,
    encode_messages,
    load_embedding_model,
)
from src.config import (
    INDEX_EMBEDDINGS_CACHE_VERSION,
    INDEX_FORCE_REBUILD,
    INDEX_GROUPS,
    INDEX_SHARD_INDEX,
    INDEX_SHARD_TOTAL,
    MODELS_PATH,
    TIME_CHANNELS,
    TIME_CHANNELS_GROUPS,
    TIME_UPDATE_ID,
)
from src.logger import LogLevel, stdout_log
from src.s3 import s3_load_bytes, s3_load_json, s3_save_bytes, s3_save_faiss_index


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cache_key() -> str:
    return f"bi_encoder:{INDEX_EMBEDDINGS_CACHE_VERSION}"


def _cache_path(group: str) -> str:
    return f"{MODELS_PATH}/{group}/embeddings.npz"


def _load_message_records(group: str) -> list[dict]:
    path = f"{MODELS_PATH}/{group}/messages.json"
    data = s3_load_json(path)
    if not isinstance(data, list):
        return []
    return [d for d in data if d.get("id") and d.get("text")]


def _load_embeddings_cache(group: str, expected_key: str) -> dict[str, tuple[str, np.ndarray]]:
    if INDEX_FORCE_REBUILD:
        return {}

    try:
        raw = s3_load_bytes(_cache_path(group))
    except Exception as e:
        stdout_log(
            f"Кеш эмбеддингов для группы {group} не найден или недоступен: {e}",
            LogLevel.INFO,
        )
        return {}

    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            cache_key = str(data["cache_key"][0])
            if cache_key != expected_key:
                stdout_log(
                    f"Кеш эмбеддингов для группы {group} устарел: {cache_key} != {expected_key}",
                    LogLevel.INFO,
                )
                return {}

            ids = data["ids"].astype(str).tolist()
            hashes = data["hashes"].astype(str).tolist()
            embeddings = np.ascontiguousarray(data["embeddings"], dtype="float32")
    except Exception as e:
        stdout_log(f"Ошибка чтения кеша эмбеддингов группы {group}: {e}", LogLevel.WARN)
        return {}

    if embeddings.ndim != 2 or len(ids) != len(hashes) or len(ids) != embeddings.shape[0]:
        stdout_log(f"Некорректный кеш эмбеддингов группы {group}", LogLevel.WARN)
        return {}

    return {
        message_id: (message_hash, embeddings[i])
        for i, (message_id, message_hash) in enumerate(zip(ids, hashes))
    }


def _save_embeddings_cache(
    group: str,
    ids: list[str],
    hashes: list[str],
    embeddings: np.ndarray,
    cache_key: str,
) -> None:
    stream = io.BytesIO()
    np.savez(
        stream,
        cache_key=np.array([cache_key], dtype=np.str_),
        ids=np.array(ids, dtype=np.str_),
        hashes=np.array(hashes, dtype=np.str_),
        embeddings=np.ascontiguousarray(embeddings, dtype="float32"),
    )
    s3_save_bytes(_cache_path(group), stream.getvalue())


def _build_embeddings_for_group(group: str, records: list[dict], model) -> tuple[list[str], np.ndarray]:
    ids = [str(record["id"]) for record in records]
    texts = [str(record["text"]) for record in records]
    hashes = [_text_hash(text) for text in texts]
    cache_key = _cache_key()
    cached = _load_embeddings_cache(group, cache_key)

    embeddings_by_pos: list[np.ndarray | None] = []
    missing_positions: list[int] = []
    missing_texts: list[str] = []

    for pos, (message_id, message_hash, text) in enumerate(zip(ids, hashes, texts)):
        cached_item = cached.get(message_id)
        if cached_item is not None and cached_item[0] == message_hash:
            embeddings_by_pos.append(cached_item[1])
            continue
        embeddings_by_pos.append(None)
        missing_positions.append(pos)
        missing_texts.append(text)

    if missing_texts:
        stdout_log(
            (
                f"Группа {group}: найдено {len(ids) - len(missing_texts)} готовых "
                f"эмбеддингов, пересчитываю {len(missing_texts)}"
            ),
            LogLevel.INFO,
        )
        new_embeddings = encode_messages(missing_texts, model)
        for pos, embedding in zip(missing_positions, new_embeddings):
            embeddings_by_pos[pos] = embedding
    else:
        stdout_log(
            f"Группа {group}: все {len(ids)} эмбеддингов взяты из кеша",
            LogLevel.INFO,
        )

    embeddings = np.ascontiguousarray(embeddings_by_pos, dtype="float32")
    try:
        _save_embeddings_cache(group, ids, hashes, embeddings, cache_key)
    except Exception as e:
        stdout_log(
            f"Не удалось сохранить кеш эмбеддингов группы {group}: {e}",
            LogLevel.WARN,
        )
    return ids, embeddings


def _groups_to_process(specific_group: str = "") -> list[str]:
    if specific_group:
        groups = [specific_group] if specific_group in TIME_CHANNELS_GROUPS else []
    elif INDEX_GROUPS:
        groups = [group for group in INDEX_GROUPS if group in TIME_CHANNELS_GROUPS]
    else:
        groups = list(TIME_CHANNELS_GROUPS.keys())

    if INDEX_SHARD_TOTAL <= 1:
        return groups
    if INDEX_SHARD_INDEX < 0 or INDEX_SHARD_INDEX >= INDEX_SHARD_TOTAL:
        stdout_log(
            (
                f"Некорректный shard для update-indexes: "
                f"INDEX_SHARD_INDEX={INDEX_SHARD_INDEX}, INDEX_SHARD_TOTAL={INDEX_SHARD_TOTAL}"
            ),
            LogLevel.WARN,
        )
        return []
    return [
        group
        for pos, group in enumerate(groups)
        if pos % INDEX_SHARD_TOTAL == INDEX_SHARD_INDEX
    ]


def save_index_for_groups(specific_group: str = ""):
    groups = _groups_to_process(specific_group)
    if not groups:
        stdout_log("Нет групп для обновления индексов", LogLevel.WARN)
        return

    model = load_embedding_model()
    for group in groups:
        try:
            records = _load_message_records(group)
            if not records:
                stdout_log(f"В группе {group} нет сообщений для индекса", LogLevel.WARN)
                continue

            _, embeddings = _build_embeddings_for_group(group, records, model)
            index = build_embedding_index_from_embeddings(embeddings)
            s3_save_faiss_index(f"{MODELS_PATH}/{group}/index.faiss", index)
            stdout_log(
                f"Индекс для группы {group} сохранён, сообщений: {len(records)}",
                LogLevel.INFO,
            )
        except Exception as e:
            stdout_log(
                f"Ошибка сохранения индекса для группы {group}: {e}",
                LogLevel.WARN,
            )


def main():
    specific_channel = TIME_UPDATE_ID
    specific_group = TIME_CHANNELS.get(specific_channel, {}).get("group", "")
    save_index_for_groups(specific_group)


if __name__ == "__main__":
    main()
