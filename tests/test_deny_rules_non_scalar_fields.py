# SPDX-FileCopyrightText: 2026 Henri Sirkkavaara
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A rule scoped to a field must read that field whatever its JSON type.

Until 2026-11-11 ``field_text`` returned None for a list, object or null
value and ``_match_named`` skipped the field, so a call could step around a
field-scoped rule by wrapping the value: ``{"command": ["rm -rf /"]}``
passed ``rm_rf_root``, and ``{"muutos": ["muutos: raja_kw=250"]}`` passed
a band rule written as "deny anything that is not a valid line". The field
now reads as its canonical JSON, each scalar leaf, and each list of scalars
joined by spaces (an argv), and a hit on any of them denies. A null value
reads as an absent field.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from vaara.deny_rules import load_deny_rules, match_deny_rule

# The Claude Code plugin hook carries its own standalone matcher (no vaara
# import at hook time); it had the same gap and must agree.
_HOOKS = Path(__file__).resolve().parents[1] / "plugins" / "claude-code-vaara-governance" / "hooks"
sys.path.insert(0, str(_HOOKS))
from _deny_patterns import match_deny_rule as plugin_match  # noqa: E402

MATCHERS = pytest.mark.parametrize("match", [match_deny_rule, plugin_match],
                                   ids=["vaara", "plugin"])

BUNDLED = load_deny_rules()

# A rule in the shape operators write for a typed tool: deny every value of
# the field that is not exactly one valid line. Missing already denies.
BAND = [{
    "id": "band_v1",
    "tools": ["set_band"],
    "fields": ["muutos"],
    "pattern": r"^(?!muutos: raja_kw=(?:100|150|200)$)",
    "message": "band",
}]

# A content rule scoped to one field, no anchors.
WORD = [{
    "id": "word_v1",
    "tools": ["Tool"],
    "fields": ["text"],
    "pattern": r"forbidden-word",
    "message": "word",
}]

# A rule that matches a whole value, the shipped remote_trigger shape.
WHOLE = [{
    "id": "whole_v1",
    "tools": ["Tool"],
    "fields": ["action"],
    "pattern": r"^(create|run)$",
    "message": "whole",
}]


def _id(rules, tool, tool_input, match=match_deny_rule):
    hit = match(rules, tool, tool_input)
    return hit[0] if hit else None


# --- red before the fix: each of these passed a rule it should not ---

def test_list_wrapped_command_hits_rm_rf_root():
    assert _id(BUNDLED, "Bash", {"command": ["rm -rf /"]}) == "rm_rf_root"


def test_object_wrapped_command_hits_rm_rf_root():
    assert _id(BUNDLED, "Bash", {"command": {"cmd": "rm -rf /"}}) == "rm_rf_root"


def test_argv_list_command_hits_rm_rf_root():
    assert _id(BUNDLED, "Bash", {"command": ["rm", "-rf", "/"]}) == "rm_rf_root"


def test_nested_argv_list_command_hits_rm_rf_root():
    assert _id(BUNDLED, "Bash", {"command": [["rm", "-rf", "/"]]}) == "rm_rf_root"


def test_list_wrapped_path_hits_path_rule():
    hit = _id(BUNDLED, "Write", {"file_path": ["/home/u/.bashrc"], "content": "x"})
    assert hit == "shell_rc_persistence"


def test_list_wrapped_value_hits_whole_value_rule():
    assert _id(WHOLE, "Tool", {"action": ["run"]}) == "whole_v1"


def test_object_value_hits_unanchored_rule_in_a_nested_key():
    tool_input = {"text": {"a": {"b": ["ok", "forbidden-word"]}}}
    assert _id(WORD, "Tool", tool_input) == "word_v1"


@pytest.mark.parametrize("value", [
    ["muutos: raja_kw=250"],                 # one bad line, wrapped
    ["muutos: raja_kw=150", "muutos: raja_kw=250"],  # good first, bad last
    {"muutos": "muutos: raja_kw=250"},       # bad line inside an object
    [],                                      # empty list
    {},                                      # empty object
    None,                                    # null, reads as absent
])
def test_band_rule_denies_every_non_text_shape(value):
    assert _id(BAND, "set_band", {"muutos": value}) == "band_v1"


@MATCHERS
@pytest.mark.parametrize("tool_input,rule_id", [
    ({"command": ["rm -rf /"]}, "rm_rf_root"),
    ({"command": {"cmd": "rm -rf /"}}, "rm_rf_root"),
    ({"command": [["rm", "-rf", "/"]]}, "rm_rf_root"),
    ({"file_path": ["/home/u/.bashrc"], "content": "x"}, "shell_rc_persistence"),
    ({"command": ["ls", "-la", "/tmp"]}, None),
    ({"command": None}, None),
])
def test_both_matchers_agree_on_non_scalar_fields(match, tool_input, rule_id):
    tool = "Write" if "file_path" in tool_input else "Bash"
    assert _id(BUNDLED, tool, tool_input, match) == rule_id


@MATCHERS
def test_both_matchers_deny_wrapped_band_value(match):
    assert _id(BAND, "set_band", {"muutos": ["muutos: raja_kw=250"]}, match) == "band_v1"
    assert _id(BAND, "set_band", {"muutos": None}, match) == "band_v1"
    assert _id(BAND, "set_band", {"muutos": "muutos: raja_kw=150"}, match) is None


# --- controls: unchanged behaviour ---

@pytest.mark.parametrize("value", ["muutos: raja_kw=150", "muutos: raja_kw=200"])
def test_band_rule_passes_a_valid_line(value):
    assert _id(BAND, "set_band", {"muutos": value}) is None


def test_band_rule_denies_a_missing_field_as_before():
    assert _id(BAND, "set_band", {}) == "band_v1"


def test_harmless_list_and_object_pass():
    assert _id(BUNDLED, "Bash", {"command": ["ls", "-la", "/tmp"]}) is None
    assert _id(WORD, "Tool", {"text": {"a": ["fine", 1, True, None]}}) is None


def test_null_field_passes_an_unanchored_rule_as_absent_does():
    assert _id(WORD, "Tool", {"text": None}) is None
    assert _id(WORD, "Tool", {}) is None


def test_scalar_values_unchanged():
    assert _id(BUNDLED, "Bash", {"command": "rm -rf /"}) == "rm_rf_root"
    assert _id(BUNDLED, "Bash", {"command": "ls /"}) is None
    assert _id(BUNDLED, "CronCreate", {"durable": True}) == "cron_durable_job"
    assert _id(BUNDLED, "CronCreate", {"durable": False}) is None
