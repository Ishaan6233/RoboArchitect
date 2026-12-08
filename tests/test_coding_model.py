import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from roboarchitect.coding_model import CodingModel


class CodingModelTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.harness = self.root / "harness"
        self.harness.mkdir()
        self.agent = self.root / "agent"
        lookup = patch("roboarchitect.coding_model.shutil.which", return_value=str(self.agent))
        self.which = lookup.start()
        self.addCleanup(lookup.stop)

    def prepare(self, body, model="gpt-6.2-astra"):
        (self.harness / "harness.py").write_text("ANSWER = 0\n")
        self.agent.write_text(f"#!{sys.executable}\n{body}\n")
        self.agent.chmod(0o700)
        return CodingModel(model)

    def test_claude_command_is_unchanged(self):
        model = CodingModel("claude-opus-5")
        self.which.assert_called_once_with("claude")
        self.assertEqual(model.command(), [
            str(self.agent), "-p", "--model", "claude-opus-5",
            "--permission-mode", "acceptEdits",
            "--allowedTools", "Read,Edit,Write,Bash,Grep,Glob",
            "--output-format", "stream-json", "--verbose",
            "--setting-sources", "", "--strict-mcp-config",
            "--mcp-config", '{"mcpServers":{}}',
            "--disable-slash-commands", "--no-session-persistence", "--effort", "max",
        ])
        self.assertEqual(model.timeout_s, 6 * 3600)

    def test_codex_selection_and_isolation(self):
        model = CodingModel("gpt-6.2-astra")
        self.which.assert_called_once_with("codex")
        command = model.command()
        self.assertEqual(command[:4], [str(self.agent), "exec", "--model", "gpt-6.2-astra"])
        for flag in ("--ignore-user-config", "--ignore-rules", "--strict-config", "--ephemeral", "--json"):
            self.assertIn(flag, command)
        for setting in (
            'model_reasoning_effort="max"', "features.apps=false", "features.plugins=false",
            "features.remote_plugin=false", "features.hooks=false", "features.memories=false",
            "features.multi_agent=false", "features.multi_agent_v2=false",
            "features.skill_search=false", "features.skill_mcp_dependency_install=false",
            "features.skip_host_skill_discovery=true", "skills.bundled.enabled=false",
            "skills.include_instructions=false", "memories.use_memories=false",
            "memories.generate_memories=false", "project_doc_max_bytes=0",
            "mcp_servers={}", 'web_search="disabled"',
        ):
            with self.subTest(setting=setting):
                self.assertIn(setting, command)
                self.assertEqual(command[command.index(setting) - 1], "-c")
        self.assertEqual(model.timeout_s, 6 * 3600)

    def test_missing_executable(self):
        self.which.return_value = None
        for model, executable in (("gpt-6.2-astra", "codex"), ("claude-opus-5", "claude")):
            with self.subTest(model=model), self.assertRaisesRegex(FileNotFoundError, executable):
                CodingModel(model)

    def test_success_and_prompt_delivery_for_both_agents(self):
        body = (
            "from pathlib import Path\nimport sys\n"
            "assert sys.stdin.read() == 'REVISION_PROMPT'\n"
            "Path('harness.py').write_text('ANSWER = 1\\n')\nprint('event')"
        )
        for name in ("gpt-6.2-astra", "claude-opus-5"):
            with self.subTest(model=name):
                model = self.prepare(body, name)
                model.revise("REVISION_PROMPT", self.harness, self.root / "logs")
                self.assertEqual((self.harness / "harness.py").read_text(), "ANSWER = 1\n")

    def test_failed_revisions_are_rejected_for_both_agents(self):
        change = "from pathlib import Path\nPath('harness.py').write_text('ANSWER = 1\\n')\n"
        cases = (
            (change + "import sys\nprint('event')\nprint('failure', file=sys.stderr)\nsys.exit(7)", RuntimeError, "exit code 7"),
            (change, RuntimeError, "transcript 0 bytes"),
            ("print('event')", RuntimeError, "did not change"),
            ("from pathlib import Path\nPath('harness.py').write_text('def broken(')\nprint('event')", SyntaxError, ""),
            ("from pathlib import Path\nPath('harness.py').unlink()\nprint('event')", FileNotFoundError, ""),
        )
        for name in ("gpt-6.2-astra", "claude-opus-5"):
            for body, error, message in cases:
                with self.subTest(model=name, failure=message or error.__name__):
                    model = self.prepare(body, name)
                    with self.assertRaisesRegex(error, message):
                        model.revise("REVISION_PROMPT", self.harness, self.root / "logs")
                    if message == "exit code 7":
                        self.assertIn("failure", (self.root / "logs/stderr.txt").read_text())

    def test_timeout_is_reported_for_both_agents(self):
        for name in ("gpt-6.2-astra", "claude-opus-5"):
            with self.subTest(model=name):
                model = self.prepare("import time\ntime.sleep(30)", name)
                model.timeout_s = 0.1
                with self.assertRaisesRegex(RuntimeError, "timed out"):
                    model.revise("REVISION_PROMPT", self.harness, self.root / "logs")
                self.assertIn("TIMEOUT", (self.root / "logs/stderr.txt").read_text())

    def test_model_name_is_not_executed_as_shell_code(self):
        marker = self.root / "injected"
        model = self.prepare(
            "from pathlib import Path\nPath('harness.py').write_text('ANSWER = 1\\n')\nprint('event')",
            f"gpt-6.2-astra; touch {marker}",
        )
        model.revise("REVISION_PROMPT", self.harness, self.root / "logs")
        self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
