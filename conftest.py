"""Repository-wide pytest setup.

Hypothesis profile: in CI (the CI environment variable is set, as on GitHub Actions) property
tests run derandomized, so a failure reproduces from the same examples, and print the blob to
replay it. Locally they keep the default random search. HYPOTHESIS_PROFILE overrides both.
"""

from __future__ import annotations

import os

from hypothesis import settings

settings.register_profile("ci", derandomize=True, print_blob=True)
settings.register_profile("dev", print_blob=True)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci" if os.environ.get("CI") else "dev"))
