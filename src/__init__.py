# Small 12x12 LPC solves do not benefit from large BLAS thread pools.
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
