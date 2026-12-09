from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path


HARNESS_FILE = "harness.py"
EFFORT = "max"
MAX_HOURS_PER_REVISION = 6


class CodingModel:
    def __init__(self, model: str) -> None:
        command = "codex" if model.startswith("gpt-") else "claude"
        executable = shutil.which(command)
        if executable is None:
            raise FileNotFoundError(f"the {command} command is not on PATH")
        self.executable = Path(executable).resolve()
        self.model = model
        self.timeout_s = MAX_HOURS_PER_REVISION * 3600.0

    def command(self) -> list[str]:
        if self.model.startswith("gpt-"):
            return [
                str(self.executable), "exec", "--model", self.model,
                "--ignore-user-config", "--ignore-rules", "--strict-config", "--skip-git-repo-check",
                "--ephemeral", "--json", "--sandbox", "danger-full-access",
                "-c", 'approval_policy="never"',
                "-c", f'model_reasoning_effort="{EFFORT}"',
                "-c", "features.apps=false",
                "-c", "features.plugins=false",
                "-c", "features.remote_plugin=false",
                "-c", "features.hooks=false",
                "-c", "features.memories=false",
                "-c", "features.image_generation=false",
                "-c", "features.multi_agent=false",
                "-c", "features.multi_agent_v2=false",
                "-c", "features.skill_search=false",
                "-c", "features.skill_mcp_dependency_install=false",
                "-c", "features.skip_host_skill_discovery=true",
                "-c", "skills.bundled.enabled=false",
                "-c", "skills.include_instructions=false",
                "-c", "memories.use_memories=false",
                "-c", "memories.generate_memories=false",
                "-c", "project_doc_max_bytes=0",
                "-c", "mcp_servers={}",
                "-c", 'web_search="disabled"',
            ]
        return [
            str(self.executable),
            "-p",
            "--model",
            self.model,
            "--permission-mode",
            "acceptEdits",
            "--allowedTools",
            "Read,Edit,Write,Bash,Grep,Glob",
            "--output-format",
            "stream-json",
            "--verbose",
            "--setting-sources",
            "",
            "--strict-mcp-config",
            "--mcp-config",
            '{"mcpServers":{}}',
            "--disable-slash-commands",
            "--no-session-persistence",
            "--effort",
            EFFORT,
        ]

    def revise(self, prompt: str, harness_dir: Path, log_dir: Path, extra_environment: dict[str, str] | None = None) -> None:
        harness_dir = Path(harness_dir).resolve()
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        harness = harness_dir / HARNESS_FILE
        before = harness.read_text(encoding="utf-8")
        environment = dict(os.environ)
        environment["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
        environment.update(extra_environment or {})
        transcript = log_dir / "transcript.jsonl"
        started = time.time()
        with open(transcript, "w") as handle:
            try:
                completed = subprocess.run(
                    self.command(),
                    cwd=str(harness_dir),
                    input=prompt,
                    stdout=handle,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=self.timeout_s,
                    env=environment,
                )
            except subprocess.TimeoutExpired as exc:
                (log_dir / "stderr.txt").write_text(f"TIMEOUT after {time.time() - started:.0f}s\n{exc}", encoding="utf-8")
                raise RuntimeError(f"the coding model timed out after {self.timeout_s:.0f}s") from exc
        stderr = completed.stderr or ""
        if stderr:
            (log_dir / "stderr.txt").write_text(stderr, encoding="utf-8")
        transcript_bytes = transcript.stat().st_size if transcript.is_file() else 0
        after = harness.read_text(encoding="utf-8")
        if completed.returncode != 0 or transcript_bytes == 0:
            head = stderr.strip().splitlines()
            raise RuntimeError(f"the coding model failed: exit code {completed.returncode}, transcript {transcript_bytes} bytes, stderr {(head[0] if head else '(none)')[:300]}")
        if after == before:
            raise RuntimeError("the coding model did not change harness.py")
        compile(after, str(harness), "exec")
