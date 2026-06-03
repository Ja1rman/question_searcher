import io
import json
import os
import tarfile
import tempfile
from typing import Any

import faiss
import numpy as np
from minio import Minio

from src.config import (
    DEFAULT_DIR,
    S3_ACCESS_KEY,
    S3_BUCKET,
    S3_HOST,
    S3_SECRET_KEY,
)
from src.logger import LogLevel, stdout_log


# ================== базовое ================== #

def _get_minio_client() -> Minio:
    return Minio(
        endpoint=S3_HOST,
        access_key=S3_ACCESS_KEY,
        secret_key=S3_SECRET_KEY,
    )


def s3_save_bytes(
    object_path: str,
    payload: bytes,
    content_type: str = "application/octet-stream",
) -> None:
    mc = _get_minio_client()
    stream = io.BytesIO(payload)
    try:
        mc.put_object(
            bucket_name=S3_BUCKET,
            object_name=object_path,
            data=stream,
            length=len(payload),
            content_type=content_type,
        )
    except Exception as e:
        stdout_log(f"Error while uploading bytes to S3 ({object_path}): {e}")
        raise


def s3_load_bytes(object_path: str) -> bytes:
    mc = _get_minio_client()
    try:
        resp = mc.get_object(S3_BUCKET, object_path)
        raw = resp.read()
        resp.close()
        resp.release_conn()
    except Exception as e:
        stdout_log(f"Error while reading bytes from S3 ({object_path}): {e}")
        raise
    return raw


def s3_save_json(object_path: str, payload: Any) -> None:
    """
    Входной тип: Python-объект (dict/list/...)
    Выхода нет.
    В S3 лежит JSON в UTF-8.
    """
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    data = text.encode("utf-8")

    mc = _get_minio_client()
    stream = io.BytesIO(data)
    try:
        mc.put_object(
            bucket_name=S3_BUCKET,
            object_name=object_path,
            data=stream,
            length=len(data),
            content_type="application/json",
        )
    except Exception as e:
        stdout_log(f"Error while uploading JSON to S3 ({object_path}): {e}")
        raise


def s3_load_json(object_path: str) -> Any:
    """
    Выходной тип: Python-объект (как после json.load(...))
    """
    raw = s3_load_bytes(object_path)
    text = raw.decode("utf-8")
    return json.loads(text)


# Тут S3 хранит бинарник индекса.

def s3_save_faiss_index(object_path: str, index: faiss.IndexFlatIP) -> None:
    """
    Сохраняем faiss.Index в S3.
    Используем сериализацию в память, без временного файла.
    """
    mc = _get_minio_client()
    try:
        index_bytes = faiss.serialize_index(index)
    except Exception as e:
        stdout_log(f"Error while serializing FAISS index: {e}")
        raise

    stream = io.BytesIO(index_bytes)
    try:
        mc.put_object(
            bucket_name=S3_BUCKET,
            object_name=object_path,
            data=stream,
            length=len(index_bytes),
            content_type="application/octet-stream",
        )
    except Exception as e:
        stdout_log(f"Error while uploading FAISS index to S3 ({object_path}): {e}")
        raise


def s3_load_faiss_index(object_path: str) -> faiss.IndexFlatIP:
    """
    Загружаем faiss.Index из S3.
    """
    mc = _get_minio_client()
    try:
        resp = mc.get_object(S3_BUCKET, object_path)
        raw = resp.read()
        resp.close()
        resp.release_conn()
    except Exception as e:
        stdout_log(f"Error while reading FAISS index from S3 ({object_path}): {e}")
        raise

    try:
        buf = np.frombuffer(raw, dtype="uint8")
        index = faiss.deserialize_index(buf)
    except Exception as e:
        stdout_log(f"Error while deserializing FAISS index: {e}")
        raise

    return index


# SentenceTransformer и CrossEncoder — это директории.
# Стратегия:
# 1. локально упаковали dir -> .tar.gz
# 2. залили в S3
# 3. при загрузке: скачали .tar.gz -> распаковали -> load()

def _tar_dir(src_dir: str, tar_path: str) -> None:
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(src_dir, arcname=".")


def _untar_to_dir(tar_path: str, target_dir: str) -> None:
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(path=target_dir)


def s3_save_model_dir(object_path: str, model_dir: str) -> None:
    """
    Сохранить директорию модели в S3 одним архивом.
    object_path — путь в бакете, например "models/bi_encoder.tar.gz"
    model_dir — локальная директория с моделью.
    """
    model_dir = DEFAULT_DIR + model_dir
    mc = _get_minio_client()

    with tempfile.NamedTemporaryFile(suffix=".tar.gz") as tmp:
        _tar_dir(model_dir, tmp.name)
        tmp.seek(0)
        data = tmp.read()
    size_bytes = len(data)
    size_mb = size_bytes / (1024 * 1024)
    stdout_log(
        f"Uploading {object_path}: {size_bytes} bytes (~{size_mb:.2f} MB)",
        level=LogLevel.INFO,
    )

    stream = io.BytesIO(data)
    try:
        mc.put_object(
            bucket_name=S3_BUCKET,
            object_name=object_path,
            data=stream,
            length=size_bytes,
            content_type="application/gzip",
        )
    except Exception as e:
        stdout_log(f"Error while uploading model archive to S3 ({object_path}): {e}")
        raise


def s3_load_model_dir(object_path: str, target_dir: str) -> None:
    """
    Скачать архив модели из S3 и распаковать в target_dir.
    target_dir должен существовать или быть создан.
    """
    target_dir = DEFAULT_DIR + target_dir
    mc = _get_minio_client()
    try:
        resp = mc.get_object(S3_BUCKET, object_path)
        data = resp.read()
        resp.close()
        resp.release_conn()
    except Exception as e:
        stdout_log(f"Error while downloading model archive from S3 ({object_path}): {e}")
        raise

    os.makedirs(target_dir, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name

    try:
        _untar_to_dir(tmp_path, target_dir)
    finally:
        # можно удалить временный архив
        try:
            os.remove(tmp_path)
        except OSError:
            pass
