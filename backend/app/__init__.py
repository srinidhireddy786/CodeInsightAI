"""CodeInsight AI backend package initialization."""

import os

# Prevent macOS dual-libomp abort when PyTorch and faiss-cpu coexist in one process
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
