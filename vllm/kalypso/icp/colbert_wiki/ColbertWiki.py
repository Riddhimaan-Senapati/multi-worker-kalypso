# SPDX-License-Identifier: Apache-2.0
"""ColBERT search wrapper that vector_service.py imports from --colbert-wiki-path.

The index sits at experiment_root/<index_name> (the bundled reduced archive) or
experiment_root/<experiment>/indexes/<index_name> (tools/build_colbert_index.py).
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
        # colbert_root is unused; vector_service.py still passes it.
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
