"""Keep the runtime free of an unused CSS selector dependency chain."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class RuntimeDependencyBoundaryTests(unittest.TestCase):
    def test_default_requirements_do_not_install_unused_css_parsers(self):
        requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        names = {
            re.split(r"[<>=!~;\[\s]", line.strip(), maxsplit=1)[0].lower().replace("_", "-")
            for line in requirements.splitlines()
            if line.strip() and not line.lstrip().startswith(("#", "-"))
        }
        self.assertTrue(names.isdisjoint({"beautifulsoup4", "soupsieve"}), names)

    def test_real_app_import_does_not_need_either_css_parser_package(self):
        # A fresh process prevents an already-imported package hiding a runtime
        # dependency. Raise a non-ImportError so optional-import fallbacks cannot
        # silently conceal use of either package.
        program = """
import importlib.abc
import sys

class NoUnusedParser(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'bs4', 'soupsieve'}:
            raise RuntimeError('Unexpected CSS parser dependency: ' + fullname)

sys.meta_path.insert(0, NoUnusedParser())
from web.main import app
assert app.title
assert not {'bs4', 'soupsieve'}.intersection(sys.modules)
print('APP_IMPORT_WITHOUT_CSS_PARSERS_OK')
"""
        env = {
            **os.environ,
            "PYTHONPATH": "", "PYTHONDONTWRITEBYTECODE": "1",
            "AUDIT_DISABLE_LLM": "1", "RAG_DISABLE_LLM": "1",
            "RAG_DISABLE_EMBEDDINGS": "1", "SEARCH_PROVIDER": "disabled",
            "DEEPSEEK_API_KEY": "", "OPENAI_API_KEY": "", "QWEN_API_KEY": "",
            "AUDITPILOT_API_TOKENS_JSON": "", "AUDIT_LOG_SIGNING_KEY": "",
            "MYSQL_HOST": "127.0.0.1", "MYSQL_PORT": "1", "MYSQL_PASSWORD": "",
            "NEO4J_URI": "bolt://127.0.0.1:1", "NEO4J_PASSWORD": "",
        }
        result = subprocess.run(
            [sys.executable, "-B", "-c", program], cwd=ROOT, env=env,
            capture_output=True, text=True, timeout=60, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("APP_IMPORT_WITHOUT_CSS_PARSERS_OK", result.stdout)


if __name__ == "__main__":
    unittest.main()
