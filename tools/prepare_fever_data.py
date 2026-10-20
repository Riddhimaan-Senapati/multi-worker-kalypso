#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert the FEVER wiki-pages corpus into a ColBERT collection TSV.

Input formats accepted:
  - a wiki-pages .zip (from https://fever.ai/download/fever/wiki-pages.zip)
  - a directory of wiki-*.jsonl shards
  - a single .jsonl file

Each article becomes one collection row, tab-separated as
"<pid>\t<title> | <abstract text>". ColBERT's collection loader asserts
that the pid equals the zero-based row index, so skipped rows never leave
a gap.

The output is the --colbert-collection that tools/serve_fever_icp.sh
passes to the ColBERT ICP service, and the collection that
tools/build_fever_icp.sh indexes.
"""

import argparse
import io
import json
import zipfile
from pathlib import Path


def iter_articles(source: Path):
    # FEVER shards contain a few stray non-UTF-8 bytes (Latin-1 degree signs
    # and the like), so decode leniently instead of aborting the whole corpus.
    if source.is_dir():
        for shard in sorted(source.glob("*.jsonl")):
            for line in shard.open(encoding="utf-8", errors="replace"):
                if line.strip():
                    yield line
    elif source.suffix == ".zip":
        with zipfile.ZipFile(source) as archive:
            for name in sorted(archive.namelist()):
                if name.endswith(".jsonl"):
                    with archive.open(name) as raw:
                        for line in io.TextIOWrapper(
                            raw, encoding="utf-8", errors="replace"
                        ):
                            if line.strip():
                                yield line
    else:
        for line in source.open(encoding="utf-8", errors="replace"):
            if line.strip():
                yield line


def article_text(row: dict) -> str:
    # FEVER wiki-pages rows carry "text" (the abstract) and are single-line
    # JSON already; nothing may contain a raw newline or a tab.
    text = " ".join((row.get("text") or "").split())
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wiki-pages", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("wikipedia.tsv"))
    parser.add_argument("--limit", type=int, default=0,
                        help="Stop after N articles; 0 keeps the whole corpus")
    parser.add_argument("--no-title", action="store_true",
                        help="Do not prepend the article title to each row")
    args = parser.parse_args()

    written = skipped = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out:
        for raw in iter_articles(args.wiki_pages):
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if not isinstance(row, dict):
                skipped += 1
                continue
            text = article_text(row)
            if not text:
                continue
            body = text if args.no_title else f"{row.get('id', '')} | {text}"
            body = body.replace("\n", " ").replace("\t", " ").rstrip()
            out.write(f"{written}\t{body}\n")
            written += 1
            if args.limit and written >= args.limit:
                break

    print(f"wrote {written} rows to {args.out}")
    if skipped:
        print(f"skipped {skipped} malformed lines")


if __name__ == "__main__":
    main()
