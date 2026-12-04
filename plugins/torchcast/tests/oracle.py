"""Hold a running mlx-serve serving a Torchcast Decision pack to the reference (fixtures/cases.json).

    python3 tests/oracle.py http://127.0.0.1:8002 <model id> [fixtures/cases.json]

Per case: the same answer keys and types, the same chosen option (unless the reference's top two are within 0.01),
every probability (and noul, score, none_probability) within 0.01, each confidence within 0.025 (it is derived from
the probabilities and doubles their difference on two options), and usage.input_tokens equal (the prompts tokenize
alike).
"""
import json
import sys
import urllib.request

TOL = 0.01
TOL_CONFIDENCE = 0.025


def post(url, body):
    req = urllib.request.Request(url + "/v1/decisions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def flat(answer):
    out = {}
    for k in ("noul", "score", "confidence", "none_probability"):
        if k in answer:
            out[k] = answer[k]
    for k, v in (answer.get("probabilities") or {}).items():
        out["p:" + k] = v
    return out


def main():
    url, model = sys.argv[1], sys.argv[2]
    path = sys.argv[3] if len(sys.argv) > 3 else "fixtures/cases.json"
    cases = json.load(open(path))["cases"]
    fails, worst = 0, 0.0
    for c in cases:
        got = post(url, dict(c["body"], model=model))
        if got.get("usage", {}).get("input_tokens") != c["usage"]["input_tokens"]:
            print(f"FAIL {c['name']}: input_tokens {got.get('usage')} vs {c['usage']}")
            fails += 1
        for key, want in c["answers"].items():
            have = got["answers"].get(key)
            if have is None or have["type"] != want["type"]:
                print(f"FAIL {c['name']}.{key}: {have} vs {want}")
                fails += 1
                continue
            fw, fh = flat(want), flat(have)
            if set(fw) != set(fh):
                print(f"FAIL {c['name']}.{key}: fields {sorted(fh)} vs {sorted(fw)}")
                fails += 1
                continue
            d = max((abs(fw[k] - fh[k]) for k in fw if k != "confidence"), default=0.0)
            worst = max(worst, d)
            if d > TOL:
                print(f"FAIL {c['name']}.{key}: max diff {d:.4f}")
                fails += 1
            if "confidence" in fw and abs(fw["confidence"] - fh["confidence"]) > TOL_CONFIDENCE:
                print(f"FAIL {c['name']}.{key}: confidence {fh['confidence']:.4f} vs {fw['confidence']:.4f}")
                fails += 1
            if "choice" in want and want["choice"] != have["choice"]:
                probs = sorted(want["probabilities"].values(), reverse=True)
                if len(probs) < 2 or probs[0] - probs[1] > TOL:
                    print(f"FAIL {c['name']}.{key}: choice {have['choice']!r} vs {want['choice']!r}")
                    fails += 1
    print(f"{'PASS' if not fails else 'FAIL'}: {len(cases)} cases, worst probability diff {worst:.5f}, {fails} failures")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
