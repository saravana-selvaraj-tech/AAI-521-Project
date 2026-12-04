from __future__ import annotations

import os
from pathlib import Path


def resolve_project_root(project_root: str | Path | None = None) -> Path:
    """Resolve and validate the repository root.

    An explicit argument takes precedence over ``AAI521_PROJECT_ROOT``. If neither
    is supplied, search the usual Colab Drive location and then the working
    directory's parents. Requiring both the dataset and notebook folders avoids
    mistaking a similarly named directory for this project.
    """
    override = project_root or os.environ.get("AAI521_PROJECT_ROOT")
    if override:
        candidate = Path(override).expanduser().resolve()
        if not (candidate / "datasets" / "camvid").is_dir():
            raise FileNotFoundError(
                f"Project root does not contain datasets/camvid: {candidate}"
            )
        return candidate

    # Colab's conventional Drive path is not necessarily an ancestor of cwd.
    # Search it first, then walk upward from the current notebook location.
    candidates = [
        Path("/content/drive/MyDrive/AAI-521/project"),
        Path.cwd(),
        *Path.cwd().parents,
    ]
    for candidate in candidates:
        if (
            (candidate / "datasets" / "camvid").is_dir()
            and (candidate / "notebooks").is_dir()
        ):
            return candidate.resolve()
    raise FileNotFoundError(
        "Project root not found. Open the repository folder or set AAI521_PROJECT_ROOT."
    )


def resolve_camvid_root(
    project_root: str | Path | None = None,
) -> tuple[Path, Path]:
    """Return the validated project root and its conventional CamVid directory."""
    root = resolve_project_root(project_root)
    return root, root / "datasets" / "camvid"
