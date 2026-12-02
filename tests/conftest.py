"""Load torch's OpenMP runtime before any test module imports DIPY.

DIPY and torch bundle separate OpenMP runtimes. If DIPY's is loaded first and has run
OpenMP work, torch later segfaults in its first multithreaded operation (KMP_DUPLICATE_LIB_OK
lets the second runtime load but does not prevent this); with torch loaded first the two
coexist. Test modules are imported in collection order, and test_align_semantics.py imports
DIPY at module level, so torch is imported here, before collection.
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: E402,F401

