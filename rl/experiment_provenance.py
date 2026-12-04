"""Campaign-scoped Git verification with an exact, hashed output ledger."""

import hashlib
import json
import subprocess
import warnings
from datetime import datetime, timezone
from pathlib import Path


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CampaignGuard:
    def __init__(self, root, output_root, require_clean, selection):
        self.root = Path(root).resolve()
        self.output_root = Path(output_root).resolve()
        self.output_root.relative_to(self.root)
        if self.output_root.exists():
            raise FileExistsError(f"Campaign output already exists: {self.output_root}")
        self.outputs = {}
        self.initial = self.snapshot()
        if require_clean and not self.initial["working_tree_clean"]:
            raise RuntimeError("Strict clean-tree mode requires an initially clean Git working tree")
        if not self.initial["working_tree_clean"]:
            warnings.warn(
                "Campaign starts from a dirty working tree; its exact initial state is recorded.",
                RuntimeWarning,
            )
        self.initial_dirty_hashes = {
            entry["path"]: _digest(self.root / entry["path"])
            for entry in self.initial["changes"]
            if (self.root / entry["path"]).is_file()
        }
        self.output_root.mkdir(parents=True, exist_ok=False)
        self.write_json(self.output_root / "campaign_metadata.json", {
            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "require_clean": require_clean,
            "selection": selection,
            "pre_campaign": self.initial,
            "initial_dirty_file_sha256": self.initial_dirty_hashes,
            "output_policy": "Only exact files written by this campaign are authorized.",
        })

    def _git(self, *args):
        return subprocess.check_output(
            ["git", *args], cwd=self.root, stderr=subprocess.PIPE,
        )

    def snapshot(self):
        commit = self._git("rev-parse", "HEAD").decode("ascii").strip()
        raw_status = self._git(
            "status", "--porcelain", "--untracked-files=all"
        ).decode("utf-8")
        entries = self._git(
            "status", "--porcelain=v1", "--untracked-files=all", "-z"
        ).decode("utf-8").split("\0")
        changes = []
        index = 0
        while index < len(entries) and entries[index]:
            entry = entries[index]
            change = {"status": entry[:2], "path": entry[3:]}
            if "R" in entry[:2] or "C" in entry[:2]:
                index += 1
                change["original_path"] = entries[index]
            changes.append(change)
            index += 1
        paths = self._git(
            "ls-files", "--cached", "--others", "--exclude-standard", "-z"
        ).decode("utf-8").split("\0")
        source_hashes, configuration_hashes = {}, {}
        for name in sorted(set(paths) - {""}):
            path = self.root / name
            if not path.is_file():
                continue
            if path.suffix == ".py" and not name.startswith("results/"):
                source_hashes[name] = _digest(path)
            elif name.startswith("configs/") or name in {".gitignore", ".gitattributes"}:
                configuration_hashes[name] = _digest(path)
        return {
            "git_commit": commit,
            "git_status_porcelain": raw_status,
            "working_tree_clean": not bool(raw_status.strip()),
            "changes": changes,
            "source_sha256": source_hashes,
            "configuration_sha256": configuration_hashes,
        }

    def verify(self):
        current = self.snapshot()
        for field in ("git_commit", "source_sha256", "configuration_sha256"):
            if current[field] != self.initial[field]:
                raise RuntimeError(f"Campaign integrity violation: {field} changed")
        initial_changes = {
            entry["path"]: entry for entry in self.initial["changes"]
        }
        current_changes = {entry["path"]: entry for entry in current["changes"]}
        for name, entry in initial_changes.items():
            if current_changes.get(name) != entry:
                raise RuntimeError(f"Initial working-tree entry changed: {name}")
        for name, expected in self.initial_dirty_hashes.items():
            path = self.root / name
            if not path.is_file() or _digest(path) != expected:
                raise RuntimeError(f"Initial dirty file changed: {name}")
        for name, entry in current_changes.items():
            if name in initial_changes:
                continue
            if entry["status"] != "??" or name not in self.outputs:
                raise RuntimeError(f"Unexpected working-tree change: {entry}")
        for name, expected in self.outputs.items():
            path = self.root / name
            if not path.is_file() or _digest(path) != expected:
                raise RuntimeError(f"Campaign output changed outside its writer: {name}")
        return current

    def write(self, path, writer):
        path = Path(path).resolve()
        path.relative_to(self.output_root)
        name = path.relative_to(self.root).as_posix()
        if name in self.outputs:
            if not path.is_file() or _digest(path) != self.outputs[name]:
                raise RuntimeError(f"Refusing to overwrite modified campaign output: {name}")
        elif path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")
        writer(path)
        self.outputs[name] = _digest(path)

    def write_json(self, path, value):
        def writer(destination):
            destination.write_text(
                json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"
            )
        self.write(path, writer)

    def record_state(self, completed_runs, stage):
        current = self.verify()
        self.write_json(self.output_root / "campaign_state.json", {
            "stage": stage,
            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "pre_campaign": self.initial,
            "current_git_snapshot": current,
            "completed_runs": completed_runs,
            "output_sha256_before_state_write": dict(self.outputs),
        })
        return self.verify()
