"""Tests for Stage-4 token accounting."""

from graphrl.sdk.tokens import (
    estimate_tokens,
    skill_tier_tokens,
    source_tokens,
    split_frontmatter,
)


def test_estimate_tokens():
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("a" * 8) == 2


def test_split_frontmatter_present():
    front, body = split_frontmatter("---\nname: x\n---\nbody here")
    assert "name: x" in front
    assert "body here" in body


def test_split_frontmatter_absent():
    front, body = split_frontmatter("no frontmatter")
    assert front == "" and body == "no frontmatter"


def test_source_tokens(tmp_path):
    f = tmp_path / "a.py"
    f.write_text("x" * 16, encoding="utf-8")
    out = source_tokens([f])
    assert out == {"files": 1, "chars": 16, "tokens": 4}


def test_skill_tier_tokens(tmp_path):
    skill = tmp_path / "data" / "weather"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: w\n---\nbody text here", encoding="utf-8")
    (skill / "weather.py").write_text("print('hi there')", encoding="utf-8")
    out = skill_tier_tokens(tmp_path)
    assert out["skills"] == 1
    assert out["l1_metadata"] > 0 and out["l3_resources"] > 0
    assert out["full_load"] == out["l1_metadata"] + out["l2_instructions"] + out["l3_resources"]
    assert 0 <= out["progressive_saving_pct"] <= 100
