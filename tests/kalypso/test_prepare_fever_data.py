# SPDX-License-Identifier: Apache-2.0
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "tools" / "prepare_fever_data.py"

ARTICLES = [
    {"id": "Arthur's Magazine", "text": "It was a literary periodical.", "lines": "a"},
    {"id": "Dolphins", "text": "Not preferred prey.\nSecond line.\tTab.", "lines": "b"},
    {"id": "Blank", "text": "", "lines": ""},
]


def run(tmp: Path, wiki_pages: Path, *extra):
    out = tmp / "out.tsv"
    subprocess.run(
        [sys.executable, str(SCRIPT), "--wiki-pages", str(wiki_pages), "--out", str(out), *extra],
        check=True,
    )
    return out.read_text().splitlines()


class TestPrepareFeverData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        directory = Path(cls.tmp.name)
        shard = directory / "wiki-pages.jsonl"
        shard.write_text("\n".join(json.dumps(row) for row in ARTICLES) + "\n")
        with zipfile.ZipFile(directory / "wiki.zip", "w") as archive:
            archive.write(shard, "wiki-pages/wiki-00.jsonl")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_titles_prepend_and_newlines_and_tabs_flatten(self):
        got = run(Path(self.tmp.name), Path(self.tmp.name) / "wiki-pages.jsonl")
        self.assertEqual(
            got,
            [
                "0\tArthur's Magazine | It was a literary periodical.",
                "1\tDolphins | Not preferred prey. Second line. Tab.",
            ],
        )

    def test_pid_column_matches_line_index(self):
        # ColBERT's loader asserts int(pid) == line_idx.
        got = run(Path(self.tmp.name), Path(self.tmp.name) / "wiki-pages.jsonl")
        self.assertEqual([row.split("\t")[0] for row in got], ["0", "1"])

    def test_zip_shards_are_read_and_empty_articles_are_skipped(self):
        got = run(Path(self.tmp.name), Path(self.tmp.name) / "wiki.zip")
        self.assertNotIn("Blank |", got[0] if got else "")
        self.assertEqual([row for row in got if " | " in row], got)

    def test_no_title_and_limit(self):
        got = run(
            Path(self.tmp.name), Path(self.tmp.name) / "wiki-pages.jsonl",
            "--no-title", "--limit", "1",
        )
        self.assertEqual(got, ["0\tIt was a literary periodical."])

    def test_invalid_utf8_bytes_do_not_abort_the_shard(self):
        # Some FEVER shards carry Latin-1 bytes; they must not stop the run.
        row = b'{"id": "Degree", "text": "It is 45\xb0 north.", "lines": ""}\n'
        expected = ["0\tDegree | It is 45\ufffd north."]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "latin1.jsonl"
            source.write_bytes(row)
            self.assertEqual(run(Path(tmp), source), expected)
            archive_path = Path(tmp) / "latin1.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("wiki-pages/wiki-00.jsonl", row)
            self.assertEqual(run(Path(tmp), archive_path), expected)

    def test_malformed_lines_are_skipped_and_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "mixed.jsonl"
            source.write_bytes(
                b'{"id": "Good", "text": "Kept.", "lines": ""}\n'
                b"\xb0\n"
                b'["not", "an", "article"]\n'
                b'{"id": "Also good", "text": "Kept too.", "lines": ""}\n'
            )
            done = subprocess.run(
                [sys.executable, str(SCRIPT), "--wiki-pages", str(source),
                 "--out", str(Path(tmp) / "out.tsv")],
                check=True, capture_output=True, text=True,
            )
            self.assertEqual(
                (Path(tmp) / "out.tsv").read_text().splitlines(),
                ["0\tGood | Kept.", "1\tAlso good | Kept too."],
            )
            self.assertIn("skipped 2 malformed lines", done.stdout)


if __name__ == "__main__":
    unittest.main()
