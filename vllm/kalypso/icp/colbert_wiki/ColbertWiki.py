# SPDX-License-Identifier: Apache-2.0
"""Thin ColBERT search wrapper.

vector_service.py's ColBERT backend imports this module by name
(``from ColbertWiki import ColbertWiki``) from the directory given by
``--colbert-wiki-path``. It wraps the ColBERT Searcher and exposes the
one call the hitting ICP client needs: ``search(query_text, topk)``
returning ``{"pid", "text", "score"}`` dicts.

Two index layouts are supported:

- ``experiment_root/<index_name>``, used by the bundled reduced archive.
- ``experiment_root/<experiment>/indexes/<index_name>``, produced by
  ``tools/build_colbert_index.py`` for the full corpus.
"""

from pathlib import Path

from colbert import Searcher
from colbert.infra import Run
from colbert.infra.config import ColBERTConfig, RunConfig


def resolve_index_root(experiment_root, experiment, index_name):
    """Return the directory that directly contains the index folder."""
    root = Path(experiment_root)
    nested = root / experiment / "indexes"
    if (nested / index_name).is_dir():
        return nested
    return root


class ColbertWiki:
    def __init__(
        self,
        index_name,
        experiment_root,
        experiment,
        collection,
        colbert_root=None,
        checkpoint=None,
    ):
        # colbert_root is accepted for signature compatibility with the
        # original wrapper layout; the repository form of ColBERT needs
        # no extra sys.path entry.
        index_root = resolve_index_root(experiment_root, experiment, index_name)
        with Run().context(
            RunConfig(experiment=experiment, root=experiment_root)
        ):
            self.searcher = Searcher(
                index=index_name,
                index_root=str(index_root),
                checkpoint=checkpoint or "colbert-ir/colbertv2.0",
                collection=collection,
                config=ColBERTConfig(root=experiment_root),
            )

    def search(self, query_text: str, topk: int = 5):
        pids, _, scores = self.searcher.search(query_text, k=topk)
        return [
            {
                "pid": int(pid),
                "text": self.searcher.collection[int(pid)],
                "score": float(score),
            }
            for pid, score in zip(pids, scores)
        ]
