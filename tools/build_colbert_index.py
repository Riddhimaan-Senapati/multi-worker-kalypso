#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build one prebuilt ColBERT index for the FEVER ICP service (Linux/GPU)."""

import argparse

from colbert import Indexer
from colbert.infra import Run
from colbert.infra.config import ColBERTConfig, RunConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--index-name", default="fever_factool_wikipedia_colbert")
    parser.add_argument("--experiment", default="wikipedia")
    parser.add_argument("--root", required=True, type=str)
    parser.add_argument("--checkpoint", default="colbert-ir/colbertv2.0")
    args = parser.parse_args()

    with Run().context(
        RunConfig(
            experiment=args.experiment,
            root=args.root,
            # Run in-process. ColBERT's launcher blocks forever on its result
            # queue when a worker dies, which hides the worker's traceback.
            avoid_fork_if_possible=True,
        )
    ):
        indexer = Indexer(
            checkpoint=args.checkpoint,
            config=ColBERTConfig(avoid_fork_if_possible=True),
        )
        indexer.index(name=args.index_name, collection=args.collection)
    print(f"index built at {args.root}/{args.experiment}/indexes/{args.index_name}")


if __name__ == "__main__":
    main()
