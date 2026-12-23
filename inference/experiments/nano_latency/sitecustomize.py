"""Enable instrumentation only in this experiment's server subprocesses."""

import os

if os.environ.get("MEMT_LATENCY_PROFILE_DIR"):
    from latency_profile import install

    install()
