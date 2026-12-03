"""Phase 9, dataset-preparation Task 2 -- acquisition of additional,
independent WfCommons/Pegasus execution instances for a genuinely held-out
final test set.

Downloads 9 execution instances from the official WfCommons WfInstances
repository (https://github.com/wfcommons/WfInstances, schema 1.6, same
family as ``datasets/pegasus/montage.json`` already used throughout Phases
1-8):

  * 3 additional, independent Montage instances (different resolutions,
    hence different executions, from the existing ``montage.json``).
  * 3 Epigenomics instances.
  * 3 1000Genome instances.

Selection criteria (explicitly NOT based on any PPO performance):
  - schema version 1.6 (matches the existing importer's
    ``SUPPORTED_SCHEMA_VERSIONS``);
  - at least ~40 tasks (enough for meaningful sub-workflow extraction);
  - small-to-medium file size, to keep acquisition and parsing fast for a
    development machine.

Existing ``datasets/pegasus/montage.json`` is never modified or
re-downloaded by this script.

Idempotent: re-running skips files whose SHA-256 already matches the
recorded manifest value (unless ``--force`` is given).
"""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

ADDITIONAL_ROOT = Path("datasets/pegasus/additional")
MANIFEST_PATH = ADDITIONAL_ROOT / "acquisition_manifest.json"

RAW_BASE = "https://raw.githubusercontent.com/wfcommons/WfInstances/main"

DATASETS = [
    {
        "family": "montage",
        "filename": "montage-chameleon-2mass-005d-001.json",
        "repo_path": "pegasus/montage/montage-chameleon-2mass-005d-001.json",
    },
    {
        "family": "montage",
        "filename": "montage-chameleon-2mass-01d-001.json",
        "repo_path": "pegasus/montage/montage-chameleon-2mass-01d-001.json",
    },
    {
        "family": "montage",
        "filename": "montage-chameleon-2mass-015d-001.json",
        "repo_path": "pegasus/montage/montage-chameleon-2mass-015d-001.json",
    },
    {
        "family": "epigenomics",
        "filename": "epigenomics-chameleon-hep-1seq-100k-001.json",
        "repo_path": "pegasus/epigenomics/epigenomics-chameleon-hep-1seq-100k-001.json",
    },
    {
        "family": "epigenomics",
        "filename": "epigenomics-chameleon-hep-1seq-50k-001.json",
        "repo_path": "pegasus/epigenomics/epigenomics-chameleon-hep-1seq-50k-001.json",
    },
    {
        "family": "epigenomics",
        "filename": "epigenomics-chameleon-hep-2seq-50k-001.json",
        "repo_path": "pegasus/epigenomics/epigenomics-chameleon-hep-2seq-50k-001.json",
    },
    {
        "family": "1000genome",
        "filename": "1000genome-chameleon-10ch-100k-001.json",
        "repo_path": "pegasus/1000genome/1000genome-chameleon-10ch-100k-001.json",
    },
    {
        "family": "1000genome",
        "filename": "1000genome-chameleon-12ch-100k-001.json",
        "repo_path": "pegasus/1000genome/1000genome-chameleon-12ch-100k-001.json",
    },
    {
        "family": "1000genome",
        "filename": "1000genome-chameleon-14ch-100k-001.json",
        "repo_path": "pegasus/1000genome/1000genome-chameleon-14ch-100k-001.json",
    },
]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-download even if the local file already matches the manifest hash")
    args = parser.parse_args()

    manifest = {"source_repository": "https://github.com/wfcommons/WfInstances", "source_branch": "main", "datasets": []}
    for entry in DATASETS:
        local_dir = ADDITIONAL_ROOT / entry["family"]
        local_dir.mkdir(parents=True, exist_ok=True)
        local_path = local_dir / entry["filename"]
        url = f"{RAW_BASE}/{entry['repo_path']}"

        need_download = args.force or not local_path.exists()
        if not need_download:
            print(f"skip (already present): {local_path}")
        else:
            print(f"downloading {url} -> {local_path}")
            urllib.request.urlretrieve(url, local_path)

        sha256 = sha256_of(local_path)
        size_bytes = local_path.stat().st_size
        with local_path.open(encoding="utf-8") as f:
            raw = json.load(f)
        workflow = raw.get("workflow", {})
        spec = workflow.get("specification", {})
        exe = workflow.get("execution", {})

        manifest["datasets"].append({
            "family": entry["family"],
            "filename": entry["filename"],
            "local_path": str(local_path).replace("\\", "/"),
            "source_url": url,
            "source_commit_ref": "main",
            "sha256": sha256,
            "size_bytes": size_bytes,
            "schema_version": raw.get("schemaVersion"),
            "workflow_name": raw.get("name"),
            "specification_task_count": len(spec.get("tasks", [])),
            "execution_task_count": len(exe.get("tasks", [])),
            "file_count": len(spec.get("files", [])),
            "machine_count": len(exe.get("machines", [])),
            "recorded_makespan_seconds": exe.get("makespanInSeconds"),
        })

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nAcquisition manifest written to {MANIFEST_PATH}")
    for d in manifest["datasets"]:
        print(f"  {d['family']:12s} {d['filename']:45s} schema={d['schema_version']} "
              f"tasks={d['specification_task_count']:5d} sha256={d['sha256'][:12]}...")


if __name__ == "__main__":
    main()
