"""Client entry points, service requirements, and selected dataset paths."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Benchmark:
    client: str
    archive: str
    start_icp: bool = False


BENCHMARKS = {
    "biodex": Benchmark("client_biodex_map_icp.py", "biodex", start_icp=True),
    "medec": Benchmark("client_medec_filter_map_map.py", "medec"),
    "contract_nli": Benchmark("client_contract_nli_filter_join_map.py", "contract-nli"),
}


def client_environment(project, output, icp_port):
    return {
        "CUDA_VISIBLE_DEVICES": "",
        "KALYPSO_RESULT_PATH": str(output / "response.json"),
        "BIODEX_ICP_ADDRESS": "127.0.0.1",
        "BIODEX_ICP_PORT": str(icp_port),
        "BIODEX_ARTICLE_DIR": str(project / "data/full/biodex/articles_500"),
        "BIODEX_REACTION_DIR": str(project / "data/full/biodex/reactions"),
        "MEDEC_CSV": str(project / "data/full/medec/MEDEC-TrainingSet-1000.csv"),
        "CONTRACT_NLI_CONTRACT_DIR": str(project / "data/full/contract-nli/contracts"),
        "CONTRACT_NLI_HYPOTHESIS_DIR": str(
            project / "data/full/contract-nli/hypotheses"
        ),
    }
