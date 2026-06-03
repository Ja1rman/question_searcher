import os

from sentence_transformers import CrossEncoder, SentenceTransformer

from src.config import DEFAULT_DIR
from src.s3 import s3_save_model_dir


os.environ["CURL_CA_BUNDLE"] = ""

model = SentenceTransformer(
    "DiTy/bi-encoder-russian-msmarco",
)
cross_encoder = CrossEncoder("DiTy/cross-encoder-russian-msmarco")
model.save(f"{DEFAULT_DIR}/models/bi_encoder")
cross_encoder.save(f"{DEFAULT_DIR}/models/cross_encoder")
s3_save_model_dir("models/bi_encoder.tar.gz", "/models/bi_encoder")
s3_save_model_dir("models/cross_encoder.tar.gz", "/models/cross_encoder")
