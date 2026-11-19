"""Run explicitly selected platform skips, so the same assertions execute here.

The suite document names the skip reasons to override under `run_platform_skips`;
the runner exports them through JITTOR_RUN_PLATFORM_SKIPS. Nothing else changes:
the official test code and assertions run unchanged.
"""

import os


def pytest_collection_modifyitems(config, items):
    patterns = [line for line in os.environ.get("JITTOR_RUN_PLATFORM_SKIPS", "").split("\n") if line]
    if not patterns:
        return
    for item in items:
        remaining = []
        for marker in item.own_markers:
            if marker.name == "skipif":
                reason = str(marker.kwargs.get("reason", ""))
                if any(pattern in reason for pattern in patterns):
                    continue
            remaining.append(marker)
        item.own_markers[:] = remaining
