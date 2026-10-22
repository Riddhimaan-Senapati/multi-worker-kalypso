"""Build deterministic dataset subsets without changing the vendored archives."""

import csv
import io
import math
import zipfile


def dataset_archive(source, dataset_percentage):
    """Select the first fraction of input records, retaining reference tables."""
    if not 0 < dataset_percentage <= 1:
        raise ValueError("dataset_percentage must be greater than 0 and at most 1")
    output = io.BytesIO()
    with (
        zipfile.ZipFile(source) as original,
        zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as subset,
    ):
        if source.stem == "biodex":
            articles = sorted(
                (
                    name
                    for name in original.namelist()
                    if name.startswith("biodex/articles_500/") and name.endswith(".txt")
                ),
                key=lambda name: int(name.rsplit("/", 1)[1][:-4]),
            )
            total = len(articles)
            count = max(1, math.ceil(total * dataset_percentage))
            article_names = set(articles)
            selected = set(articles[:count])
            for entry in original.infolist():
                if entry.filename in article_names and entry.filename not in selected:
                    continue
                subset.writestr(entry, original.read(entry))
        elif source.stem == "medec":
            csv_name = "medec/MEDEC-TrainingSet-1000.csv"
            rows = list(
                csv.reader(io.StringIO(original.read(csv_name).decode("utf-8")))
            )
            total = len(rows) - 1
            count = max(1, math.ceil(total * dataset_percentage))
            text = io.StringIO(newline="")
            csv.writer(text).writerows(rows[: count + 1])
            for entry in original.infolist():
                content = (
                    text.getvalue().encode("utf-8")
                    if entry.filename == csv_name
                    else original.read(entry)
                )
                subset.writestr(entry, content)
        else:
            raise ValueError(f"Unsupported dataset: {source.stem}")
    print(
        f"Dataset {source.stem}: {count}/{total} input records "
        f"({dataset_percentage:.1%})",
        flush=True,
    )
    return output.getvalue()


def local_dataset_environment(root, output, benchmark, dataset_percentage):
    """Local runs use the same selection logic as the Modal source archive."""
    destination = output / "data/dataset"
    archive = dataset_archive(root / f"data/full/{benchmark}.zip", dataset_percentage)
    with zipfile.ZipFile(io.BytesIO(archive)) as subset:
        subset.extractall(destination)
    if benchmark == "biodex":
        return {
            "BIODEX_ARTICLE_DIR": str(destination / "biodex/articles_500"),
            "BIODEX_REACTION_DIR": str(destination / "biodex/reactions"),
        }
    return {"MEDEC_CSV": str(destination / "medec/MEDEC-TrainingSet-1000.csv")}
