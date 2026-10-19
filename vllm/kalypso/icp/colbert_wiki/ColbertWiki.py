# SPDX-License-Identifier: Apache-2.0
"""Thin ColBERT search wrapper.

vector_service.py's ColBERT backend imports this module by name
(``from ColbertWiki import ColbertWiki``) from the directory given by
``--colbert-wiki-path``. It wraps the ColBERT Searcher and exposes the
one call the hitting ICP client needs: ``search(query_text, topk)``
returning ``{"pid", "text", "score"}`` dicts.

Verified against vector_service.py's call sites and ColBERT main
(cc4f3dc91c0b45d2d08c251d9d95178285c65f1c), where ``Searcher.search``
returns ``(pids, ranks, scores)`` and the collection supports ``len``
and ``[pid]``.
"""

from colbert import Searcher
from colbert.infra import Run
from colbert.infra.config import ColBERTConfig, RunConfig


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
        with Run().context(
            RunConfig(experiment=experiment, root=experiment_root)
        ):
            self.searcher = Searcher(
                index=index_name,
                checkpoint=checkpoint,
                collection=collection,
                config=ColBERTConfig(experiment_root=experiment_root),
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
