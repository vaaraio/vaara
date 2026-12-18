# SPDX-FileCopyrightText: 2026 Henri Sirkkavaara
# SPDX-License-Identifier: AGPL-3.0-or-later
"""An email address in an outgoing request's User-Agent or From header is refused.

Sites ask scrapers to "include a contact email" in the User-Agent. An agent
that follows the page fills it from whatever address it has in context, which
is usually its user's, and the address then sits in a stranger's access log.
A prompt line does not stop that; a rule on the command does. The rule reads
only HTTP client header syntax (curl -A, wget -U, -H "From:", any User-Agent
value), so building a mail, grepping for an address or posting a form passes.
"""
from __future__ import annotations

import pytest

from vaara.deny_rules import load_deny_rules, match_deny_rule, match_deny_rule_any_field

RULES = load_deny_rules()
RULE = "request_header_contact_address"
ONLY = [r for r in RULES if r.get("id") == RULE]

SENDS_ADDRESS = [
    'curl -A "research-bot/1.0 (contact: jane.doe@example.com)" https://example.org/api',
    "curl -sSL -A 'bot jane@example.com' https://example.org/",
    'curl -sA "bot/2 jane@example.com" https://example.org/',
    'curl --user-agent "x/1.0 jane@example.com" https://example.org/',
    'curl --user-agent="x/1.0 (jane@example.com)" https://example.org/',
    'curl -H "User-Agent: scraper/1.0 (mailto:jane@example.com)" https://example.org/',
    "curl -H 'user-agent: scraper/1.0; jane@mail.example.co.uk' https://example.org/",
    "curl -H 'From: jane@example.com' https://example.org/",
    'curl -H "From:jane@example.com" https://example.org/',
    'wget -U "bot jane@example.com" https://example.org/',
    'wget --user-agent="bot (jane@example.com)" https://example.org/',
    'curl -A "bot jane%40example.com" https://example.org/',
    "http GET https://example.org/ User-Agent:'bot jane@example.com'",
    "python3 - <<'EOF'\nimport requests\nrequests.get(u, headers={\"User-Agent\": \"bot/1.0 (jane@example.com)\"})\nEOF",
    "python3 -c \"import urllib.request as r; q=r.Request(u, headers={'User-Agent': 'Mozilla/5.0 (X11; Linux) jane@example.com'})\"",
    "python3 -c \"op.addheaders = [('User-Agent', 'linkcheck/1.0 jane@example.com')]\"",
]

ORDINARY = [
    "curl -A 'vaara-linkcheck/1.0' https://example.org/",
    'curl -H "User-Agent: Mozilla/5.0 (X11; Linux x86_64)" https://example.org/',
    "curl -H 'Authorization: Bearer abc' https://example.org/",
    'curl -A "bot" -u jane@example.com:pw https://example.org/',
    "curl -d 'email=jane@example.com' https://example.org/signup",
    "curl 'https://api.example.org/works?mailto=jane@example.com'",
    "grep -A 3 'jane@example.com' notes.md",
    "grep -rn -A2 jane@example.com sent/",
    "git log --author=jane@example.com",
    "python3 - <<'EOF'\nm = EmailMessage(); m['From'] = 'Jane <jane@example.com>'; m['To'] = 'x@example.org'\nEOF",
    "echo '{\"from\": \"jane@example.com\", \"subject\": \"hi\"}' > draft.json",
    "printf 'set a User-Agent for the crawler\\n'; mail -s hi jane@example.com < body.txt",
    "curl https://example.org/ | grep -i user-agent | grep jane@example.com",
]


@pytest.mark.parametrize("command", SENDS_ADDRESS)
def test_an_address_in_a_request_header_is_refused(command):
    hit = match_deny_rule(ONLY, "Bash", {"command": command})
    assert hit is not None and hit[0] == RULE, command


@pytest.mark.parametrize("command", ORDINARY)
def test_ordinary_address_work_still_runs(command):
    assert ONLY, "rule missing"
    assert match_deny_rule(ONLY, "Bash", {"command": command}) is None, command


def test_the_operator_can_lift_it(monkeypatch):
    monkeypatch.setenv("VAARA_ALLOW_HEADER_ADDRESS", "1")
    assert ONLY, "rule missing"
    assert match_deny_rule(ONLY, "Bash", {"command": SENDS_ADDRESS[0]}) is None


def test_notes_that_mention_a_header_are_not_refused_by_content():
    # A memory note or MCP argument quoting a header is text, not a request.
    args = {"content": 'the crawler sends User-Agent: "bot (jane@example.com)"'}
    assert ONLY, "rule missing"
    assert match_deny_rule_any_field(ONLY, args) is None


def test_the_full_rule_set_refuses_a_curl_user_agent_address():
    hit = match_deny_rule(RULES, "Bash", {"command": SENDS_ADDRESS[0]})
    assert hit is not None and hit[0] == RULE, hit
