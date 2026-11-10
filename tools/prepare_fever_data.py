#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert the FEVER wiki-pages corpus into a ColBERT collection TSV.

Accepts the wiki-pages .zip (https://fever.ai/download/fever/wiki-pages.zip),
a directory of wiki-*.jsonl shards, or one .jsonl file. Each article becomes
"<pid>\t<title> | <text>"; ColBERT asserts the pid equals the row index, so
skipped rows leave no gap. tools/build_fever_icp.sh indexes the output.
"""

import argparse
import io
import json
import zipfile
from pathlib import Path


def iter_lines(source: Path):
    # A few FEVER shards carry stray Latin-1 bytes; decode leniently.
    if source.is_dir():
        shards = sorted(source.glob("*.jsonl"))
    elif source.suffix == ".zip":
        with zipfile.ZipFile(source) as archive:
            for name in sorted(archive.namelist()):
                if name.endswith(".jsonl"):
                    with archive.open(name) as raw:
                        yield from io.TextIOWrapper(
                            raw, encoding="utf-8", errors="replace"
                        )
        return
    else:
        shards = [source]
    for shard in shards:
        with shard.open(encoding="utf-8", errors="replace") as stream:
            yield from stream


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
        for raw in iter_lines(args.wiki_pages):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                row = None
            if not isinstance(row, dict):
                skipped += 1
                continue
            text = " ".join((row.get("text") or "").split())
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
