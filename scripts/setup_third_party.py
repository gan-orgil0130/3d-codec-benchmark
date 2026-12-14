"""Bootstrap pinned third-party repositories, submodules, and local patches."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSIONS_FILE = ROOT / "patches" / "VERSIONS.txt"
PATCHES_DIR = ROOT / "patches"
THIRD_PARTY = ROOT / "third_party"


def run(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), f"(cwd={cwd})" if cwd else "")
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=check)


def parse_versions(path: Path) -> list[dict]:
    entries = []
    cur = None
    in_sub = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^\[(.+)\]$", line)
        if m:
            if cur:
                entries.append(cur)
            cur = {"name": m.group(1), "url": "", "commit": "", "submodules": []}
            in_sub = False
            continue
        if cur is None:
            continue
        if line.startswith("url ="):
            cur["url"] = line.split("=", 1)[1].strip()
            in_sub = False
        elif line.startswith("commit ="):
            cur["commit"] = line.split("=", 1)[1].strip()
            in_sub = False
        elif line.startswith("submodules ="):
            in_sub = True
        elif in_sub:
            parts = line.split()
            if len(parts) >= 2:
                cur["submodules"].append((parts[0], parts[1]))
    if cur:
        entries.append(cur)
    return entries


def main():
    THIRD_PARTY.mkdir(parents=True, exist_ok=True)
    repos = parse_versions(VERSIONS_FILE)

    # Redirect private MPEG GitLab v3c-cpp-coder URL to its public GitHub mirror
    run([
        "git", "config", "--global",
        "url.https://github.com/MPEGGroup/v3c-cpp-coder.git.insteadOf",
        "https://git.mpeg.expert/MPEG/3dgh/v3c/v3c-cpp-coder.git",
    ])

    for repo in repos:
        name = repo["name"]
        dest = THIRD_PARTY / name
        if not dest.exists():
            run(["git", "clone", repo["url"], str(dest)])
        run(["git", "fetch", "--all", "--tags"], cwd=dest)
        run(["git", "checkout", "--force", repo["commit"]], cwd=dest)

        if repo["submodules"]:
            run(["git", "submodule", "sync", "--recursive"], cwd=dest)
            if name == "mpeg-pcc-tmc2":
                run([
                    "git", "config", "submodule.v3c-cpp-coder.url",
                    "https://github.com/MPEGGroup/v3c-cpp-coder.git",
                ], cwd=dest)
            run(["git", "submodule", "update", "--init", "--recursive"], cwd=dest)
            for sub_sha, sub_path in repo["submodules"]:
                sub_dir = dest / sub_path
                if sub_dir.exists():
                    run(["git", "checkout", "--force", sub_sha], cwd=sub_dir)

        patch_file = PATCHES_DIR / f"{name}.patch"
        if patch_file.exists():
            chk = subprocess.run(
                ["git", "apply", "--check", str(patch_file)],
                cwd=str(dest),
                capture_output=True,
                text=True,
            )
            if chk.returncode == 0:
                run(["git", "apply", str(patch_file)], cwd=dest)
            else:
                print(f"[Info] Patch {patch_file.name} already applied or skipped.")

    print("\nThird-party checkout complete.")


if __name__ == "__main__":
    main()
