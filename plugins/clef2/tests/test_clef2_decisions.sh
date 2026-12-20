#!/usr/bin/env bash
# Use an isolated server for the whole run. Any decision can cold-load the pack.
# CLEF_MANAGE_MODEL=1 also permits explicit load and unload.
set -euo pipefail
if [[ "${CLEF_DEDICATED_SERVER:-}" != 1 || -z "${CLEF_HTTP_URL:-}" ]]; then
    echo "Set CLEF_DEDICATED_SERVER=1 and CLEF_HTTP_URL to a dedicated test server" >&2
    exit 2
fi
cd "$(dirname "$0")"
python3 - "$CLEF_HTTP_URL" <<'PY'
import base64
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

model = os.getenv('CLEF_TEST_MODEL', 'Cloudflare/clef-2')
fixtures = Path('fixtures/clef')
headers = {'Content-Type': 'application/json'}
if os.getenv('CLEF_API_KEY'):
    headers['Authorization'] = 'Bearer ' + os.environ['CLEF_API_KEY']

def request(path, body=None):
    raw = json.dumps(dict(body, model=model)).encode() if body is not None else None
    r = urllib.request.Request(sys.argv[1].rstrip('/') + '/v1/' + path, raw, headers)
    with urllib.request.urlopen(r, timeout=300) as response:
        return json.load(response)

def refuse(body, reason):
    try:
        request('decisions', body)
    except urllib.error.HTTPError as error:
        detail = error.read()
        assert error.code == 400 and reason in detail, (error.code, detail)
    else:
        raise AssertionError(reason)
    print('PASS 400', reason.decode())

def label(answer):
    if answer['type'] == 'noul':
        return answer['noul'] >= 0.5
    if answer['type'] == 'choice':
        return answer['choice']
    return max(answer['probabilities'], key=answer['probabilities'].get)

def compare(actual, expected):
    assert actual['model'] == model and actual['usage'] == expected['usage'], actual
    assert actual['answers'].keys() == expected['answers'].keys()
    for field, ref in expected['answers'].items():
        got = actual['answers'][field]
        assert got['type'] == ref['type'] and label(got) == label(ref), (field, got, ref)
        assert got.get('legend') == ref.get('legend')
        assert got.get('probabilities', {}).keys() == ref.get('probabilities', {}).keys()
        for key in ('noul', 'confidence', 'score'):
            if key in ref:
                assert abs(got[key] - ref[key]) <= 0.075, (field, got, ref)
        for option, value in ref.get('probabilities', {}).items():
            assert abs(got['probabilities'][option] - value) <= 0.075, (field, got, ref)

entry = next((i for i in request('models')['data'] if i['id'] == model), None)
if entry is None:
    if os.getenv('CLEF_TEST_MODEL'):
        sys.exit(f'{model} is not registered')
    print('SKIP', model, 'is not registered')
    sys.exit(0)
assert 'decisions' in entry['capabilities'] and 'chat' not in entry['capabilities']
expected = json.loads((fixtures / 'expected.json').read_text())['clef-2']
manage = os.getenv('CLEF_MANAGE_MODEL') == '1' and entry.get('state') == 'unloaded' and entry.get('loaded') is False
if manage:
    entry = request('load-model', {})['model']
if entry.get('id') != model or entry.get('state') != 'ready' or entry.get('loaded') is not True:
    sys.exit(f"{model} must already be loaded and ready (state={entry.get('state')})")
try:
    for key, file in [('text', 'request'), ('negative', 'negative-request'), ('image', 'image-request')]:
        body = json.loads((fixtures / (file + '.json')).read_text())
        if key == 'image':
            body['images'] = [base64.b64encode(Path('fixtures/robot.png').read_bytes()).decode()]
        response = request('decisions', body)
        compare(response, expected[key])
        print('PASS', key, response['usage'])
    refuse(dict(body, state='<|image_pad|>'), b'reserved vision tokens')
    refuse(dict(body, questions={'<|vision_start|>': {'type': 'noul'}}), b'reserved vision tokens')
    # A GIF header alone declares the oversized canvas.
    header = b'GIF89a' + (20000).to_bytes(2, 'little') * 2 + bytes(3)
    refuse(dict(body, images=[base64.b64encode(header).decode()]), b'source pixel limit')
finally:
    if manage:
        request('unload-model', {'if_idle': True})
PY
