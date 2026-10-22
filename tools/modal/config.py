"""Modal image, volume, and default resource configuration."""

BASE_IMAGE = "viniciuscsreis/kalypso-runpod:latest"
DEFAULT_GPU = "L40S:2"
RESULTS_VOLUME_NAME = "kalypso-benchmark-results"
CACHE_VOLUME_NAME = "kalypso-model-cache"
