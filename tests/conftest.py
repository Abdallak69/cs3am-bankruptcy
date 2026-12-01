"""Shared pytest setup.

torch and xgboost each ship their own OpenMP runtime (libomp). On macOS, once
torch has run multithreaded work, xgboost can hang or crash when it loads or
fits a model in the same process, which happens when the MLP and XGBoost tests
run in one pytest session. One OpenMP thread avoids the clash. It must be set
before either library is imported, so it lives here, which pytest loads before
the test modules.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
