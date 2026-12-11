"""Prefix-cache law for cron prompts (Hearth/Avalon slot affinity).

A cron tick repeats the same stable text on every run, so the assembled prompt
must keep its beginning byte-identical across ticks. Anything that changes per
run — script stdout, referenced-job output — has to live at the END of the
message; prepending it makes the whole prefix miss and forces the engine to
re-prefill the prompt cold on every tick.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


@pytest.fixture
def cron_env(tmp_path, monkeypatch):
    """Isolated cron environment with temp HERMES_HOME."""
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "cron").mkdir()
    (hermes_home / "cron" / "output").mkdir()
    (hermes_home / "scripts").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    import cron.jobs as jobs_mod
    monkeypatch.setattr(jobs_mod, "HERMES_DIR", hermes_home)
    monkeypatch.setattr(jobs_mod, "CRON_DIR", hermes_home / "cron")
    monkeypatch.setattr(jobs_mod, "JOBS_FILE", hermes_home / "cron" / "jobs.json")
    monkeypatch.setattr(jobs_mod, "OUTPUT_DIR", hermes_home / "cron" / "output")

    return hermes_home


def _write_script(cron_env, name, code):
    script = cron_env / "scripts" / name
    script.write_text(code, encoding="utf-8")
    return str(script)


class TestVolatileBlocksGoLast:
    """Per-run content must not sit in front of the stable prompt."""

    def test_script_output_is_appended_after_the_prompt(self, cron_env):
        from cron.scheduler import _build_job_prompt

        script = _write_script(cron_env, "data.py", 'print("new PR: #123")\n')
        job = {"prompt": "Report any notable changes.", "script": script}
        prompt = _build_job_prompt(job)

        assert "Report any notable changes." in prompt
        assert "## Script Output" in prompt
        assert prompt.find("Report any notable changes.") < prompt.find("## Script Output")

    def test_prefix_is_identical_across_two_ticks(self, cron_env):
        """Two ticks with different script output share the same stable prefix."""
        from cron.scheduler import _build_job_prompt

        job = {"prompt": "Summarise the feed.", "script": _write_script(cron_env, "feed.py", "print('tick A')\n")}
        tick_a = _build_job_prompt(job)

        job["script"] = _write_script(cron_env, "feed.py", "print('tick B, totally different')\n")
        tick_b = _build_job_prompt(job)

        assert "tick A" in tick_a
        assert "tick B" in tick_b
        marker = "## Script Output"
        assert marker in tick_a and marker in tick_b
        # Everything before the volatile block is byte-identical.
        assert tick_a.split(marker)[0] == tick_b.split(marker)[0]
        # And it is the bulk of the message, not a stub.
        stable_len = len(tick_a.split(marker)[0])
        assert stable_len > 0.6 * len(tick_a), (stable_len, len(tick_a))

    def test_referenced_job_output_is_appended_after_the_prompt(self, cron_env):
        from cron.jobs import create_job, OUTPUT_DIR
        from cron.scheduler import _build_job_prompt

        job_a = create_job(prompt="Find data", schedule="every 1h")
        out_dir = OUTPUT_DIR / job_a["id"]
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "2026-04-22_10-00-00.md").write_text("volatile context", encoding="utf-8")

        job_b = create_job(prompt="Process the data above", schedule="every 2h", context_from=job_a["id"])
        prompt = _build_job_prompt(job_b)

        assert prompt.find("Process the data above") < prompt.find("volatile context")

    def test_no_volatile_content_leaves_prompt_untouched(self, cron_env):
        from cron.scheduler import _build_job_prompt

        job = {"prompt": "Simple job."}
        prompt = _build_job_prompt(job)
        assert "## Script Output" not in prompt
        assert prompt.rstrip().endswith("Simple job.")