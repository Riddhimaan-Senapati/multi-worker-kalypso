"""Display names for saved benchmark results."""


def benchmark_label(name):
    return {"biodex": "BioDEX", "medec": "MedEC"}.get(name, name)
