"""Repository-level checks: skill frontmatter, marketplace, prompts, CLI conventions, installer."""
import ast
import json
import os
import re
import subprocess
import sys
import unittest

from tests.unit._helpers import PROMPTS, ROOT, SKILLS, TempDirTestCase, strings_in

PY = sys.executable
SKILL_DIRS = sorted(p for p in SKILLS.glob("*") if p.is_dir()) if SKILLS.exists() else []
EXPECTED_SKILLS = 12


def frontmatter(path):
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    meta = {}
    for line in text[3:end].splitlines():
        if ":" in line and not line.startswith(" "):
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta, text[end + 4:]


def cli_scripts():
    out = []
    for d in SKILL_DIRS:
        for p in sorted((d / "scripts").glob("*.py")):
            if p.name.startswith("_") or "__main__" not in p.read_text(encoding="utf-8"):
                continue  # helpers and libraries are not CLIs
            out.append(p)
    return out


def clean_env():
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "RAG_VAULT_HOME")}
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "RAGKIT_LOG_LEVEL": "ERROR"})
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AZURE_OPENAI_API_KEY"):
        env.pop(k, None)
    return env


class SkillFrontmatter(unittest.TestCase):
    def test_skill_count(self):
        self.assertEqual(len(SKILL_DIRS), EXPECTED_SKILLS, [d.name for d in SKILL_DIRS])

    def test_every_skill_has_valid_frontmatter(self):
        for d in SKILL_DIRS:
            with self.subTest(skill=d.name):
                md = d / "SKILL.md"
                self.assertTrue(md.exists(), "SKILL.md missing")
                meta, body = frontmatter(md)
                self.assertEqual(meta.get("name"), d.name)
                self.assertRegex(d.name, r"^rag-[a-z0-9-]+$")
                desc = meta.get("description", "")
                self.assertGreater(len(desc), 40, "description too short")
                self.assertLessEqual(len(desc), 1024, "description over 1024 chars")
                self.assertTrue(body.strip())

    def test_scripts_referenced_in_skill_md_exist(self):
        for d in SKILL_DIRS:
            text = (d / "SKILL.md").read_text(encoding="utf-8")
            for ref in set(re.findall(r"scripts/([A-Za-z0-9_]+\.py)", text)):
                with self.subTest(skill=d.name, script=ref):
                    self.assertTrue((d / "scripts" / ref).exists(), f"{d.name}/SKILL.md mentions missing scripts/{ref}")

    def test_vendor_json(self):
        for d in SKILL_DIRS:
            if not (d / "scripts").exists():
                continue
            with self.subTest(skill=d.name):
                uses_ragkit = any(re.search(r"^\s*(from|import) ragkit", p.read_text(encoding="utf-8"), re.M)
                                  for p in (d / "scripts").glob("*.py"))
                if not uses_ragkit:
                    continue
                self.assertTrue((d / "scripts" / "_bootstrap.py").exists(), "scripts/_bootstrap.py missing")
                spec = json.loads((d / "vendor.json").read_text())
                self.assertEqual(spec.get("scripts/vendor/ragkit"), "shared/ragkit")
                for inside, repo_path in spec.items():
                    self.assertTrue((ROOT / repo_path).exists(), repo_path)


class Marketplace(unittest.TestCase):
    def test_lists_every_skill(self):
        mp = ROOT / ".claude-plugin" / "marketplace.json"
        if not mp.exists():
            self.skipTest("no .claude-plugin/marketplace.json")
        data = json.loads(mp.read_text())
        listed = " ".join(strings_in(data))
        for d in SKILL_DIRS:
            self.assertIn(d.name, listed, f"{d.name} not listed in marketplace.json")
        for s in strings_in(data):  # every listed skills/ path exists
            m = re.match(r"^\./(skills/[a-z0-9-]+)$", s)
            if m:
                self.assertTrue((ROOT / m.group(1)).is_dir(), s)


class Prompts(unittest.TestCase):
    SECTIONS = ["ROLE", "OBJECTIVE", "CONTEXT", "INPUTS", "CONSTRAINTS", "EXPECTED OUTPUT",
                "VALIDATION CRITERIA", "EXAMPLE USAGE"]

    def prompt_files(self):
        return sorted(PROMPTS.glob("*/*.md"))

    def test_area_count(self):
        if not PROMPTS.exists():
            self.skipTest("prompts/ missing")
        areas = [p for p in PROMPTS.iterdir() if p.is_dir()]
        self.assertEqual(len(areas), 14, sorted(a.name for a in areas))

    def test_format(self):
        files = self.prompt_files()
        if not files:
            self.skipTest("no prompts yet")
        ids = set()
        for f in files:
            with self.subTest(prompt=str(f.relative_to(ROOT))):
                meta, body = frontmatter(f)
                pid = meta.get("id", "")
                self.assertTrue(pid.startswith(f.parent.name + "."), pid)
                self.assertNotIn(pid, ids, "duplicate id")
                ids.add(pid)
                self.assertTrue(meta.get("title"))
                self.assertEqual(meta.get("area"), f.parent.name)
                for s in self.SECTIONS:
                    self.assertRegex(body, rf"(?m)^## {s}\s*$", f"missing ## {s}")
                declared = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", meta.get("variables", "")))
                used = set(re.findall(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}", body))
                self.assertEqual(used - declared, set(), "undeclared variables")
                self.assertEqual(declared - used, set(), "declared but unused variables")

    def test_prompt_render_check_cli(self):
        tool = SKILLS / "rag-prompt-engineering" / "scripts" / "prompt_render.py"
        if not tool.exists():
            self.skipTest("prompt_render.py missing")
        r = subprocess.run([PY, str(tool), "check"], capture_output=True, text=True, timeout=120,
                           env=clean_env(), cwd=str(ROOT))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class PromptIdsInHelp(unittest.TestCase):
    def test_prompt_ids_in_prompt_render_help_exist(self):
        """Examples in prompt_render.py's --help must name real prompt ids."""
        tool = SKILLS / "rag-prompt-engineering" / "scripts" / "prompt_render.py"
        if not tool.exists() or not PROMPTS.exists():
            self.skipTest("prompt tool or prompts/ missing")
        ids = set()
        for md in PROMPTS.rglob("*.md"):
            m = re.search(r"^id:\s*(\S+)", md.read_text(encoding="utf-8"), re.M)
            if m:
                ids.add(m.group(1))
        areas = {i.split(".")[0] for i in ids}
        used = set(re.findall(r"\b([a-z][a-z-]*\.[a-z][a-z0-9-]+)\b", tool.read_text(encoding="utf-8")))
        used = {u for u in used if u.split(".")[0] in areas}
        self.assertTrue(used, "no prompt ids found in prompt_render.py")
        self.assertFalse(used - ids, f"unknown prompt ids in prompt_render.py: {sorted(used - ids)}")


class CliConventions(unittest.TestCase):
    def test_scripts_exist(self):
        self.assertTrue(cli_scripts(), "no CLI scripts found")

    def test_header_and_bootstrap_import(self):
        for p in cli_scripts():
            with self.subTest(script=str(p.relative_to(ROOT))):
                src = p.read_text(encoding="utf-8")
                self.assertTrue(src.startswith("#!/usr/bin/env python3"), "missing shebang")
                tree = ast.parse(src)
                doc = ast.get_docstring(tree)
                self.assertTrue(doc and doc.strip().splitlines()[0].strip(), "missing module docstring")
                if p.name.startswith("prompt_"):  # prompt tools may be stdlib-only
                    continue
                imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
                self.assertTrue(imports, "no imports")
                ragkit_lines = [n.lineno for n in imports if isinstance(n, ast.ImportFrom) and
                                (n.module or "").startswith("ragkit") or isinstance(n, ast.Import) and
                                any(a.name.startswith("ragkit") for a in n.names)]
                boot = [n.lineno for n in imports if isinstance(n, ast.Import) and
                        any(a.name == "_bootstrap" for a in n.names)]
                if ragkit_lines:
                    self.assertTrue(boot, "imports ragkit without `import _bootstrap`")
                    self.assertLess(min(boot), min(ragkit_lines), "_bootstrap must be imported before ragkit")

    def test_shared_helpers_are_identical_copies(self):
        """_cli.py and _bootstrap.py are copied into every skill; copies must not drift apart."""
        for name in ("_cli.py", "_bootstrap.py"):
            copies = {p.read_text(encoding="utf-8") for p in SKILLS.glob(f"*/scripts/{name}")}
            with self.subTest(helper=name):
                self.assertLessEqual(len(copies), 1, f"skills/*/scripts/{name} copies differ")

    def test_mock_flag_sets_offline_before_ragkit_loads(self):
        """--mock must set RAGKIT_OFFLINE=1 (no tiktoken download) when _cli is imported."""
        helper = next(iter(sorted(SKILLS.glob("*/scripts/_cli.py"))), None)
        if helper is None:
            self.skipTest("no _cli.py")
        code = ("import os, sys; sys.argv = ['x', '--mock']; sys.path.insert(0, %r); import _cli; "
                "print(os.environ.get('RAGKIT_OFFLINE'))" % str(helper.parent))
        env = {k: v for k, v in clean_env().items() if k != "RAGKIT_OFFLINE"}
        r = subprocess.run([PY, "-c", code], capture_output=True, text=True, timeout=60, env=env)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        self.assertEqual(r.stdout.strip(), "1")

    def test_help_runs(self):
        for p in cli_scripts():
            with self.subTest(script=str(p.relative_to(ROOT))):
                r = subprocess.run([PY, str(p), "--help"], capture_output=True, text=True, timeout=120,
                                   env=clean_env(), cwd=str(p.parent))
                self.assertEqual(r.returncode, 0, r.stderr[-800:])
                self.assertIn("usage", r.stdout.lower())


class Installer(TempDirTestCase):
    def test_install_all_vendors_and_runs_outside_repo(self):
        if not SKILL_DIRS:
            self.skipTest("no skills yet")
        dest = self.tmp / "installed"
        r = subprocess.run([PY, str(ROOT / "install_skills.py"), "install", "all", "--dest", str(dest)],
                           capture_output=True, text=True, timeout=300, env=clean_env(), cwd=str(self.tmp))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("warn", r.stderr)
        for d in SKILL_DIRS:
            inst = dest / d.name
            with self.subTest(skill=d.name):
                self.assertTrue((inst / "SKILL.md").exists())
                spec = d / "vendor.json"
                if spec.exists():
                    for inside in json.loads(spec.read_text()):
                        self.assertTrue((inst / inside).exists(), f"{inside} not vendored")
                    if "scripts/vendor/ragkit" in json.loads(spec.read_text()):
                        self.assertTrue((inst / "scripts" / "vendor" / "ragkit" / "__init__.py").exists())
                self.assertFalse(list(inst.rglob("__pycache__")))
        # an installed CLI must run with no access to the repository
        tool = dest / "rag-chunking-engineering" / "scripts" / "chunking_engine.py"
        self.assertTrue(tool.exists())
        env = clean_env()
        for args in (["--help"], ["--list"]):
            r = subprocess.run([PY, str(tool), *args], capture_output=True, text=True, timeout=120,
                               env=env, cwd=str(self.tmp))
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
        r = subprocess.run([PY, "-c", "import sys; sys.path.insert(0, %r); import _bootstrap, ragkit; print(ragkit.__file__)"
                            % str(tool.parent)], capture_output=True, text=True, env=env, cwd=str(self.tmp))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(str(dest), r.stdout, "installed skill imported ragkit from outside its vendor/ copy")
        # the prompt tool must find the prompt library after install too
        pt = dest / "rag-prompt-engineering" / "scripts" / "prompt_render.py"
        if pt.exists():
            r = subprocess.run([PY, str(pt), "list"], capture_output=True, text=True, timeout=120, env=env,
                               cwd=str(self.tmp))
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            self.assertIn("architecture.", r.stdout)

    def test_list_json(self):
        if not SKILL_DIRS:
            self.skipTest("no skills yet")
        r = subprocess.run([PY, str(ROOT / "install_skills.py"), "list", "--json"], capture_output=True,
                           text=True, timeout=60, env=clean_env())
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(set(json.loads(r.stdout)), {d.name for d in SKILL_DIRS})


if __name__ == "__main__":
    unittest.main()
