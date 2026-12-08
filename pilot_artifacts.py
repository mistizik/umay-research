"""Durably copy a completed pilot archive without loading it into memory."""

import hashlib
import shutil
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def persist_archive(source, destination_dir):
    source, destination_dir = Path(source), Path(destination_dir)
    if not destination_dir.is_dir():
        raise FileNotFoundError(f"persistent destination is not mounted or does not exist: {destination_dir}")
    destination = destination_dir / source.name
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        shutil.copyfile(source, temporary)
        source_hash = sha256_file(source)
        copied_hash = sha256_file(temporary)
        if copied_hash != source_hash:
            raise IOError(f"persistent archive checksum mismatch: {temporary}")
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination, copied_hash
