#!/usr/bin/env bash
# Run against a server with the tiny plugin fixture loaded under clef2.
set -euo pipefail
python3 - "${CLEF_HTTP_URL:-http://127.0.0.1:8080}" <<'PY'
import json
import os
import sys
import urllib.error
import urllib.request

def ask(state, questions, **extra):
    data = dict(model=os.getenv("CLEF_FIXTURE_ID", "clef2"), state=state, questions=questions, **extra)
    req = urllib.request.Request(sys.argv[1] + "/v1/decisions", json.dumps(data).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.load(response)

questions = {"refund": {"type": "noul", "instructions": "refund"}}
first = ask("broken order", questions)
assert first["usage"]["input_tokens"] > 0 and set(first["answers"]) == {"refund"}
second = ask({"customer": "Bob"}, {
    "route": {"type": "choice", "criteria": {"sales": "", "service": ""}},
    "priority": {"type": "score", "criteria": ["normal", "urgent"]},
})
assert set(second["answers"]) == {"route", "priority"}
for instruction in (None, "", "refund"):
    questions["refund"]["instructions"] = instruction
    assert ask("broken order", questions) == first
try:
    ask("broken order", questions, truncate=1)
except urllib.error.HTTPError as e:
    assert e.code == 400 and b"truncate must be a boolean" in e.read()
else:
    raise AssertionError("invalid truncate was accepted")
print("PASS repeated requests, field id fallback and named refusal")
PY
