from __future__ import annotations

import torch


def select_device() -> torch.device:
    """Prefer CUDA, then Apple Silicon MPS, and otherwise use the CPU."""
    # Keep one shared selection policy so every pipeline stage uses the same
    # accelerator preference without requiring platform-specific notebook edits.
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
