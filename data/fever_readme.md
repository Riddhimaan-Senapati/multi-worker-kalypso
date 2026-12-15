# FEVER claims with indexes

`full/fever_with_indexes.zip` is an approximately 47.8 MiB archive prepared for the 1,000
claims in `full/fever/fever_claims_sample_1000_data.csv`. The extracted
`full/fever/` folder contains the claims, 7,298 selected Wikipedia pages, their
ColBERT index, the retrieval wrapper, and provenance files.

The [Kalypso paper, Table 2 and Section 7.2](https://arxiv.org/pdf/2607.23815#page=9)
searches **5,416,568 Wikipedia documents** for its 1,000 claims. This archive
contains **7,298 selected Wikipedia pages** for the supplied 1,000 claims.
The smaller search corpus makes the archive practical to store in the repository.
It can change which evidence is retrieved and the time spent searching.

## How the archive was generated

Preparation ran in a temporary folder, using a one-off Python script. Existing
compressed embeddings were reused on CPU; no new embeddings or centroids were
trained.

1. Downloaded the public
   [nielsgl/colbert-wiki2017](https://huggingface.co/datasets/nielsgl/colbert-wiki2017)
   collection and prebuilt ColBERTv2 index at revision
   `f117bce3f24b893e74b1c2ce615da2f8ee829a3b`. Source passage IDs were retained
   while selecting the subset, then remapped for the smaller index.
2. Built a temporary SQLite FTS5 index over Wikipedia titles, using
   `porter unicode61` tokenization. Underscores and the `-LRB-`/`-RRB-` title
   markers were replaced with spaces.
3. Converted each claim into an OR query of unique lowercase words longer than
   one character, removing scikit-learn's English stop words. Selected up to
   10 title matches per claim using FTS5's BM25 ranking. Only claim text was
   used: no labels, gold evidence, or benchmark answers were consulted.
4. Combined those matches into 7,298 unique pages. Copied their text from the
   original collection and assigned contiguous new passage IDs starting at zero.
5. Selected those documents' existing centroid codes and compressed residual
   embeddings from the original index. Kept the original residual quantization
   parameters, removed unused centroids, and remapped centroid IDs.
6. Rebuilt the centroid-to-passage postings and index metadata on CPU. The
   resulting single-chunk index has 499,921 token embeddings and 131,685
   retained centroids. Passage postings are stored as `int32`, as required by
   ColBERT's CPU kernels. Existing compressed document representations were reused.
7. Included the `ColbertWiki.py` wrapper from `origin/feat/fever-modal-upload`,
   adapted to use an explicit index directory and the cached
   `colbert-ir/colbertv2.0` checkpoint. Model weights and Python environments
   were excluded from the minimal ZIP. ColBERT downloads its checkpoint through
   the normal Hugging Face cache when needed.
8. Compressed the selected assets into `full/fever_with_indexes.zip`.

Validation checked ZIP integrity, tensor shapes and data types, document and
centroid ID ranges, collection/index alignment, and candidate coverage for all
1,000 claims. An ARM64 Linux CPU service test also installed the image's FEVER
requirements, compiled its CPU search extensions, started the actual ICP service,
checked health and automatic environment paths, and executed a five-result
ColBERT query. CUDA retrieval has not been executed locally.

## Files in the extracted folder

| Path under `full/fever/` | Purpose |
| --- | --- |
| `fever_claims_sample_1000_data.csv` | The original 1,000 input claims |
| `collections/wikipedia.tsv` | Text and titles for the selected pages |
| `indexes/fever_claims_1000_minimal/` | Reduced precomputed ColBERT index |
| `colbert_wiki/ColbertWiki.py` | Loader used by the FEVER retrieval service |
| `claim_candidates.json` | Original passage IDs selected for each claim |
| `passage_mapping.jsonl` | Mapping from new passage IDs to original IDs |
| `manifest.json` | Source revision, selection method, counts, and claims hash |

To extract the archive locally, run from the repository root:

```bash
python3 -m zipfile -e data/full/fever_with_indexes.zip data/full
```

## Corpus selection

The 7,298 pages are the union of up to 10 title-search results for each claim.
Some claims select the same pages, so there are fewer than 10,000 unique pages.
The selection uses the claim text only and does not guarantee that all evidence
needed by later LLM-generated search queries is present. Use the same archive
for all coordinator comparisons and report the 7,298-document search corpus.
