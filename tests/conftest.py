"""Pytest configuration: ensure faiss is imported before torch on Windows to avoid OpenMP DLL conflicts."""

import contextlib
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

with contextlib.suppress(ImportError):
    import faiss  # noqa: F401
