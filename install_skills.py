#!/usr/bin/env python3
"""List and install the rag-vault Claude skills.

Works from a local clone, or downloads the repository from GitHub. Python 3.8+
standard library only.

    python3 install_skills.py list
    python3 install_skills.py install all
    python3 install_skills.py install rag-chunking-engineering rag-retrieval-optimization
    python3 install_skills.py install all --project          # ./.claude/skills
    python3 install_skills.py install all --dest ~/my-skills
    python3 install_skills.py uninstall rag-graph-engineering

Without a local clone, run it straight from GitHub:

    curl -fsSL https://raw.githubusercontent.com/bhubesh757/rag-vault/main/install_skills.py -o install_skills.py
    python3 install_skills.py list --remote

Set GITHUB_TOKEN to download while the repository is private.
"""
import argparse
import io
import json
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_REPO = "bhubesh757/rag-vault"
DEFAULT_REF = "main"


def parse_frontmatter(path):
    text = path.read_text(encoding="utf-8")
    meta = {}
    if text.startswith("---"):
        end = text.find("\n---", 3)
        for line in text[3:end].splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip().strip('"')
    return meta


def find_skills(root):
    skills = {}
    for skill_md in sorted((root / "skills").glob("*/SKILL.md")):
        meta = parse_frontmatter(skill_md)
        name = meta.get("name") or skill_md.parent.name
        skills[name] = {"dir": skill_md.parent, "description": meta.get("description", "")}
    return skills


def safe_extract(zf, dest):
    dest = dest.resolve()
    for member in zf.infolist():
        target = (dest / member.filename).resolve()
        if dest != target and dest not in target.parents:
            sys.exit(f"refusing unsafe path in archive: {member.filename}")
    zf.extractall(dest)


def download_repo(repo, ref, workdir):
    url = f"https://api.github.com/repos/{repo}/zipball/{ref}"
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "rag-vault-installer"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        hint = " (private repo? set GITHUB_TOKEN)" if e.code in (401, 403, 404) else ""
        sys.exit(f"download failed: HTTP {e.code}{hint}")
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        safe_extract(zf, workdir)
    tops = [p for p in workdir.iterdir() if p.is_dir()]
    if len(tops) != 1:
        sys.exit("unexpected archive layout")
    return tops[0]


def resolve_source(args, workdir):
    if args.remote:
        return download_repo(args.repo, args.ref, workdir)
    if args.source:
        return Path(args.source).expanduser().resolve()
    here = Path(__file__).resolve().parent
    if (here / "skills").is_dir():
        return here
    print("No local skills/ folder found; downloading from GitHub.", file=sys.stderr)
    return download_repo(args.repo, args.ref, workdir)


def dest_dir(args):
    if args.dest:
        return Path(args.dest).expanduser()
    if args.project:
        return Path.cwd() / ".claude" / "skills"
    return Path.home() / ".claude" / "skills"


def cmd_list(skills, dest):
    width = max(len(n) for n in skills)
    for name, s in skills.items():
        mark = "*" if (dest / name).exists() else " "
        desc = s["description"]
        if len(desc) > 90:
            desc = desc[:87] + "..."
        print(f"{mark} {name:<{width}}  {desc}")
    print(f"\n{len(skills)} skills. * = already installed in {dest}")


def cmd_install(skills, names, dest, force):
    wanted = list(skills) if names == ["all"] else names
    unknown = [n for n in wanted if n not in skills]
    if unknown:
        sys.exit(f"unknown skill(s): {', '.join(unknown)}. Run 'list' to see names.")
    dest.mkdir(parents=True, exist_ok=True)
    for name in wanted:
        target = dest / name
        if target.exists():
            if not force:
                print(f"skip   {name} (exists; use --force to replace)")
                continue
            shutil.rmtree(target)
        shutil.copytree(skills[name]["dir"], target,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "runs"))
        vendored = vendor_shared(skills[name]["dir"], target)
        extra = f" (+ {', '.join(vendored)})" if vendored else ""
        print(f"ok     {name} -> {target}{extra}")
    print("\nRestart Claude Code (or start a new session) to load new skills.")


def vendor_shared(skill_dir, target):
    """Copy shared repo folders a skill needs into its installed copy.

    A skill lists them in vendor.json as {"<path inside skill>": "<path in repo>"},
    for example {"scripts/vendor/ragkit": "shared/ragkit"}. The installed skill
    then works on its own, outside the repository.
    """
    spec = skill_dir / "vendor.json"
    if not spec.exists():
        return []
    root = skill_dir.parent.parent
    done = []
    for inside, repo_path in json.loads(spec.read_text(encoding="utf-8")).items():
        src = (root / repo_path).resolve()
        dst = (target / inside).resolve()
        if root.resolve() not in src.parents or target.resolve() not in dst.parents:
            sys.exit(f"refusing unsafe vendor path in {spec}")
        if not src.exists():
            print(f"warn   {repo_path} not found; {target.name} may need the repository", file=sys.stderr)
            continue
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        done.append(repo_path)
    return done


def cmd_uninstall(names, dest):
    for name in names:
        target = dest / name
        if not (target / "SKILL.md").exists():
            print(f"skip   {name} (not installed in {dest})")
            continue
        shutil.rmtree(target)
        print(f"removed {name}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["list", "install", "uninstall"])
    p.add_argument("names", nargs="*", help="skill names, or 'all'")
    p.add_argument("--dest", help="install folder (default ~/.claude/skills)")
    p.add_argument("--project", action="store_true", help="install into ./.claude/skills")
    p.add_argument("--source", help="path to a local copy of the repository")
    p.add_argument("--remote", action="store_true", help="always download from GitHub")
    p.add_argument("--repo", default=DEFAULT_REPO, help="GitHub owner/name")
    p.add_argument("--ref", default=DEFAULT_REF, help="branch or tag")
    p.add_argument("--force", action="store_true", help="replace skills that are already installed")
    p.add_argument("--json", action="store_true", help="list as JSON")
    args = p.parse_args()

    dest = dest_dir(args)
    if args.command == "uninstall":
        if not args.names:
            sys.exit("name the skills to uninstall")
        return cmd_uninstall(args.names, dest)

    with tempfile.TemporaryDirectory() as tmp:
        root = resolve_source(args, Path(tmp))
        skills = find_skills(root)
        if not skills:
            sys.exit(f"no skills found under {root / 'skills'}")
        if args.command == "list":
            if args.json:
                print(json.dumps({n: s["description"] for n, s in skills.items()}, indent=2))
            else:
                cmd_list(skills, dest)
        else:
            if not args.names:
                sys.exit("name the skills to install, or 'all'")
            cmd_install(skills, args.names, dest, args.force)


if __name__ == "__main__":
    main()
