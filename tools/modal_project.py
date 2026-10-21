"""Resolve the prebuilt HTTP upload image used by Modal."""

import os

BASE_IMAGE = "viniciuscsreis/kalypso-runpod:modal-base"


def image_reference(root):
    saved = root / ".cache/modal/image-ref.txt"
    return os.environ.get("KALYPSO_MODAL_IMAGE") or (
        saved.read_text().strip() if saved.exists() else BASE_IMAGE
    )
