"""WS-1.2 prompt diet — env-gated short skills index + fetch-on-use loader.

Spec: arapuka/.specs/features/1.2-prompt-diet/{plan,checks}.md

Frozen test names (the verifier runs them by name):
  - test_diet_off_bytes_identical            (C1)
  - test_diet_index_shape_and_byte_stability (C2)
  - test_fetch_on_use_full_content           (C3)

Fixture: a synthetic skills dir under a tmp ``HERMES_HOME`` with three
SKILL.md files — one without a ``description:`` (deterministic placeholder
exercise), one with an embedded-newline long description (single-line
collapse + truncation), and one plain skill whose full body must only ever
travel via the fetch-on-use path, never inside the default prefix.
"""

import hashlib
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import run_agent
from run_agent import AIAgent
from agent.prompt_builder import build_skills_system_prompt

ALPHA_BODY_MARKER = "ALPHA-FULL-BODY-MARKER-9f2c"
NODESC_BODY_MARKER = "NODESC-FULL-BODY-MARKER-4b71"
ZED_BODY_MARKER = "ZED-FULL-BODY-MARKER-c58d"

ALPHA_DESC = "Search GIFs and return the best animated match"  # <= 60 chars

ZED_DESC_COLLAPSED = (
    "Keeps long-form research notes and annotates PDF highlights across many sessions."
)

DIET_HEADER_SNIPPET = "full skill content is fetched on use"


def _write_skill(skills_dir: Path, dirname: str, frontmatter: str, body: str) -> Path:
    skill_dir = skills_dir / dirname
    skill_dir.mkdir(parents=True)
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(f"---\n{frontmatter}---\n\n{body}\n", encoding="utf-8")
    return skill_md


@pytest.fixture()
def diet_env(monkeypatch, tmp_path):
    """Isolated HERMES_HOME with a synthetic 3-skill skills dir."""
    hermes_home = tmp_path / "hermes-home"
    skills_dir = hermes_home / "skills"
    skills_dir.mkdir(parents=True)

    _write_skill(
        skills_dir,
        "alpha-skill",
        f"name: alpha-skill\ndescription: {ALPHA_DESC}\n",
        (
            "# Alpha skill\n\n"
            f"{ALPHA_BODY_MARKER}\n\n"
            "Step one: do the alpha thing.\n"
            "Step two: verify the alpha result.\n"
        ),
    )
    _write_skill(
        skills_dir,
        "no-desc-skill",
        "name: no-desc-skill\n",  # no description -> placeholder line
        (
            "# No-desc skill\n\n"
            f"{NODESC_BODY_MARKER}\n\n"
            "Body without a frontmatter description.\n"
        ),
    )
    _write_skill(
        skills_dir,
        "zed-notes",
        # Embedded newline inside the description exercises the
        # single-line collapse in the diet index renderer.
        'name: zed-notes\ndescription: "Keeps long-form research notes '
        'and annotates PDF\\nhighlights across many sessions."\n',
        (
            "# Zed notes\n\n"
            f"{ZED_BODY_MARKER}\n\n"
            "Long-form note-taking procedure lives here.\n"
        ),
    )

    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    for var in ("ARAPUKA_PROMPT_DIET", "ARAPUKA_CAPTURE_DIR", "HERMES_PLATFORM"):
        monkeypatch.delenv(var, raising=False)

    # Reset the slash-command cache so scans resolve against the fixture dir.
    import agent.skill_commands as skill_commands

    monkeypatch.setattr(skill_commands, "_skill_commands", {})
    monkeypatch.setattr(skill_commands, "_skill_commands_platform", None)

    return {"hermes_home": hermes_home, "skills_dir": skills_dir}


@pytest.fixture()
def skills_agent(diet_env):
    """AIAgent with skills tools loaded; OpenAI client and tool loading mocked."""
    tool_defs = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": f"{name} tool",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for name in ("skill_view", "skills_list")
    ]
    with (
        patch("run_agent.get_tool_definitions", return_value=tool_defs),
        patch("run_agent.check_toolset_requirements", return_value={}),
        patch("run_agent.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-not-a-real-secret",
            base_url="https://example.invalid/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        agent.client = MagicMock()
        return agent


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# C1 — toggle unset: byte-identical passthrough of the pre-change builder
# ---------------------------------------------------------------------------


def test_diet_off_bytes_identical(diet_env, skills_agent, monkeypatch):
    avail_toolsets = {
        ts
        for ts in (
            run_agent.get_toolset_for_tool(t) for t in skills_agent.valid_tool_names
        )
        if ts
    }
    full_block = build_skills_system_prompt(
        available_tools=skills_agent.valid_tool_names,
        available_toolsets=avail_toolsets,
    )
    assert full_block, "fixture skills dir must produce a full skills index"
    assert "## Skills (mandatory)" in full_block

    prompt_unset = skills_agent._build_system_prompt()
    unset_sha = _sha256(prompt_unset)

    # The pre-change full index is embedded verbatim when the toggle is unset.
    assert full_block in prompt_unset
    assert DIET_HEADER_SNIPPET not in prompt_unset

    # The diet loader is not part of the unset path at all: rebuilding with
    # the loader rigged to explode reproduces the same bytes.
    with patch.object(
        run_agent,
        "_build_diet_skills_index",
        side_effect=AssertionError("diet loader must not run when toggle unset"),
    ):
        prompt_again = skills_agent._build_system_prompt()
    assert _sha256(prompt_again) == unset_sha

    # An invalid toggle value behaves as unset (revert contract).
    monkeypatch.setenv("ARAPUKA_PROMPT_DIET", "banana")
    prompt_invalid = skills_agent._build_system_prompt()
    assert _sha256(prompt_invalid) == unset_sha


# ---------------------------------------------------------------------------
# C2 — toggle set: short index only (shape, sort, no bodies, byte-stable)
# ---------------------------------------------------------------------------


def test_diet_index_shape_and_byte_stability(diet_env, skills_agent, monkeypatch):
    monkeypatch.setenv("ARAPUKA_PROMPT_DIET", "1")

    prompt1 = skills_agent._build_system_prompt()
    prompt2 = skills_agent._build_system_prompt()
    # Two consecutive builds are byte-identical (WS-1.1 interplay).
    assert _sha256(prompt1) == _sha256(prompt2)

    # The diet path is active: short header present, full-index header gone.
    assert DIET_HEADER_SNIPPET in prompt1
    assert "## Skills (mandatory)" not in prompt1

    match = re.search(
        r"<available_skills>\n(.*?)\n</available_skills>", prompt1, re.DOTALL
    )
    assert match, "diet prompt must carry the <available_skills> index block"
    lines = match.group(1).split("\n")

    # One line per skill, `name: one-line description`, sorted by name.
    expected_lines = [
        f"alpha-skill: {ALPHA_DESC}",
        "no-desc-skill: (no description)",  # deterministic placeholder
        # Frozen truncation rule for >60-char descriptions: desc[:57] + "..."
        (
            f"zed-notes: {ZED_DESC_COLLAPSED[:57]}..."
            if len(ZED_DESC_COLLAPSED) > 60
            else f"zed-notes: {ZED_DESC_COLLAPSED}"
        ),
    ]
    assert lines == expected_lines
    assert [line.split(":", 1)[0] for line in lines] == sorted(
        line.split(":", 1)[0] for line in lines
    )

    # Strict line shape: exactly one `name: description` per line.
    for line in lines:
        name, sep, desc = line.partition(": ")
        assert sep, f"line missing ': ' separator: {line!r}"
        assert name and desc, f"empty name or description: {line!r}"
        assert "\n" not in desc, f"description not single-line: {line!r}"

    # No full skill bodies anywhere in the default prefix.
    for marker in (ALPHA_BODY_MARKER, NODESC_BODY_MARKER, ZED_BODY_MARKER):
        assert marker not in prompt1


# ---------------------------------------------------------------------------
# C3 — fetch-on-use: full skill content ships at use, not in the prefix
# ---------------------------------------------------------------------------


def test_fetch_on_use_full_content(diet_env, skills_agent, monkeypatch):
    monkeypatch.setenv("ARAPUKA_PROMPT_DIET", "1")

    prompt = skills_agent._build_system_prompt()
    # The diet prefix carries no skill bodies...
    assert ALPHA_BODY_MARKER not in prompt

    import agent.skill_commands as skill_commands
    import tools.skills_tool as skills_tool
    from agent.skill_utils import parse_frontmatter

    # The skill-command path resolves skills from disk by name (it never
    # needed the prompt index) — point it at the fixture dir.
    monkeypatch.setattr(skills_tool, "SKILLS_DIR", Path(diet_env["skills_dir"]))

    msg = skill_commands.build_skill_invocation_message("/alpha-skill")
    assert msg, "skill-command invocation must resolve the fixture skill"
    assert '[IMPORTANT: The user has invoked the "alpha-skill" skill' in msg

    # ...and the injected user message carries the FULL body: every content
    # line of SKILL.md's body travels with the invocation.
    skill_md = Path(diet_env["skills_dir"]) / "alpha-skill" / "SKILL.md"
    _frontmatter, body = parse_frontmatter(skill_md.read_text(encoding="utf-8"))
    body_lines = [line for line in (ln.strip() for ln in body.splitlines()) if line]
    assert body_lines, "fixture skill body must not be empty"
    for line in body_lines:
        assert line in msg
    assert ALPHA_BODY_MARKER in msg
