"""
Shared embeddings factory: Sentence Transformers running on ONNX Runtime with an INT8 quantized model.

The same embeddings must be used when creating and when querying the FAISS index.
"""

import os

from langchain_huggingface import HuggingFaceEmbeddings

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Pre-quantized INT8 ONNX weights published in the model repository (x86-64 with AVX2).
# Alternatives: "onnx/model_qint8_arm64.onnx", "onnx/model_qint8_avx512.onnx", "onnx/model_qint8_avx512_vnni.onnx".
DEFAULT_ONNX_FILE = "onnx/model_quint8_avx2.onnx"


def get_embeddings() -> HuggingFaceEmbeddings:
  model_name = os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL)
  onnx_file = os.getenv("EMBEDDING_ONNX_FILE", DEFAULT_ONNX_FILE)

  return HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs={
      "device": "cpu",
      "backend": "onnx",
      "model_kwargs": {
        "file_name": onnx_file,
        "provider": "CPUExecutionProvider",
      },
    },
    encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
  )
