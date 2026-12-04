"""Small, explicit application configuration and portable Bundle identities."""

import hashlib
import json
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = {"schema_version": 1, "bundle": "latest", "appearance": "default",
                  "no_show": False, "window_size": [1500, 1000]}


def validate_config(document):
    if not isinstance(document, dict) or set(document) - set(DEFAULT_CONFIG):
        raise ValueError("Unknown application configuration field; see configs/app.json.")
    result = dict(DEFAULT_CONFIG, **document)
    if type(result["schema_version"]) is not int or result["schema_version"] != 1:
        raise ValueError("Application configuration must use schema_version 1.")
    for field in ("bundle", "appearance"):
        if not isinstance(result[field], str) or not result[field].strip():
            raise ValueError(f"{field} must be a nonempty path or documented keyword.")
    if type(result["no_show"]) is not bool:
        raise ValueError("no_show must be true or false.")
    size = result["window_size"]
    if not isinstance(size, list) or len(size) != 2 or any(type(x) is not int for x in size):
        raise ValueError("window_size must contain two integer pixel dimensions.")
    if not 1200 <= size[0] <= 3840 or not 900 <= size[1] <= 2160:
        raise ValueError("window_size must be between 1200x900 and 3840x2160 pixels.")
    return result


def read_config(path):
    return validate_config(json.loads(Path(path).read_text(encoding="utf-8-sig")))


def resolve_input(value, keyword, base):
    if value == keyword:
        return None
    if value == "latest" and keyword == "default":
        return "latest"
    path = Path(value).expanduser()
    return str((base / path).resolve()) if not path.is_absolute() else str(path.resolve())


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bundle_identity(bundle):
    """Use content, not the machine-specific folder name, to match session evidence."""
    from patient_bundle_learning import artifact_path
    paths = bundle.manifest["artifacts"]
    directory = bundle.manifest_path.parent
    sidecar = yaml.safe_load(artifact_path(directory, paths["volume_metadata"]).read_text(encoding="utf-8"))
    parts = {"manifest_sha256": file_sha256(bundle.manifest_path),
             "anatomy_sha256": file_sha256(artifact_path(directory, paths["anatomy_usd"])),
             "volume_metadata_sha256": file_sha256(artifact_path(directory, paths["volume_metadata"])),
             "verified_ct_array_sha256": sidecar["output"]["sha256"]}
    # The CT hash was already verified over the actual array file by read_bundle.
    parts["signature"] = hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()
    return parts
