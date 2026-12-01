"""Looking a config up in the model zoo.

The zoo is the set of ``configs/<method>/metafile.yaml`` files. A model entry lists
weights of one of two kinds, distinguished by ``weights.source``:

``grasppanda``
    Retrained weights. They load into the config without conversion, and
    :func:`zoo_weights` downloads them (once, checked against their sha256). Retrained
    weights may be listed without a download link (``url: null`` and a ``note``);
    nothing is downloaded then, and the returned note states it.
``author``
    Released weights of the method, under their own license. They are in the format
    of the official implementation and are converted with
    ``tools/convert_checkpoint.py`` (the note gives the ``convert`` command of the
    entry); nothing is downloaded automatically.

Where the zoo lists retrained weights that are not released, the note also names the
released weights of the config (``author_weights``), if there are any.
"""

from __future__ import annotations

from pathlib import Path

from grasppanda.config import ConfigError, configs_root

from .metafile import Metafile, ModelEntry, Weights, load_metafile
from .weights import fetch

__all__ = ["find_model", "zoo_weights"]


def _authors(method: str, weights: Weights, readme: Path) -> str:
    """The link, the license and the conversion command of the released weights."""
    text = (
        f"The released weights of {method} are at {weights.url} (license: {weights.license}) "
        "and are not downloaded automatically."
    )
    if weights.convert:
        text += (
            f" Convert them from the root of the repository with `{weights.convert}` and "
            f"pass --weights {weights.converted_name} (see {readme})."
        )
    else:
        text += (
            f" Convert them with `python -m tools.convert_checkpoint` as described in {readme} "
            "and pass the result."
        )
    return text + (f" {weights.note}" if weights.note else "")


def find_model(
    config: str | Path, root: str | Path | None = None
) -> tuple[Metafile, ModelEntry] | None:
    """The zoo entry of a config file, or ``None`` when no metafile lists it.

    Args:
        config: Path of a config file.
        root: Directory searched for ``<method>/metafile.yaml``; default: the shipped
            configs. A metafile names its configs relative to the shipped configs.
    """
    base = Path(root) if root else configs_root()
    target = Path(config).resolve()
    for path in sorted(base.glob("*/metafile.yaml")):
        try:
            metafile = load_metafile(path)
        except ConfigError:
            continue  # a broken metafile is reported by the zoo checks, not by a lookup
        for model in metafile.models:
            if (configs_root() / model.config).resolve() == target:
                return metafile, model
    return None


def zoo_weights(
    config: str | Path, root: str | Path | None = None, cache_dir: str | Path | None = None
) -> tuple[Path | None, str]:
    """Weights of the zoo that load into ``config`` as they are, and a note for the user.

    Returns:
        ``(path, note)``. ``path`` is a verified local file when the zoo lists weights
        released by this project for the config, else ``None``; ``note`` then says what
        the zoo knows instead (that the retrained weights are not released, or where
        the released weights are and how to convert them).
    """
    found = find_model(config, root)
    if found is None:
        return None, "The model zoo does not list this config."
    metafile, model = found
    readme = metafile.path.parent / "README.md"
    weights = model.weights
    if weights is not None and weights.source == "grasppanda" and weights.url is None:
        note = (
            f"The retrained weights of '{model.name}' are not released and cannot be "
            f"downloaded (sha256 {weights.sha256}). Pass a checkpoint; {readme} lists the "
            "training command."
        )
        if model.author_weights is not None:
            note += " " + _authors(metafile.method, model.author_weights, readme)
        return None, note
    if weights is not None and weights.source == "grasppanda":
        return fetch(weights.url, weights.sha256, cache_dir=cache_dir), ""
    if weights is not None:
        return None, (
            f"The model zoo has no retrained weights for '{model.name}'. "
            + _authors(metafile.method, weights, readme)
        )
    return None, (
        f"The model zoo has no weights for '{model.name}'. {readme} lists the released "
        "weights and their conversion."
    )
