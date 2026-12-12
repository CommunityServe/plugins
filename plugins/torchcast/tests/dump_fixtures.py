"""Write fixtures/cases.json: Torchcast Decision's own prompts and answers over letter logits from a
bidirectional MLX forward.

Torchcast's prompts (render.py) and answers (model.py: _sort, _many_options, _answer) run as shipped in the pack. Its
torch forward needs CUDA kernels, so the letter logits come from the StartLux-Decision reference's MLX engine, which
runs the same architecture the same way (full-attention layers bidirectional, the letters' head rows in f32); the
softmax is taken in f64. Every read-out is recorded with its prompt, token ids and logits, beside the answers.

    python3 tests/dump_torchcast_fixtures.py <torchcast-decision-4b dir> fixtures/cases.json

Needs `pip install startlux-decide mlx-vlm transformers` (StartLux-Decision at commit f081ff14); torch is not used.
"""
import asyncio
import json
import math
import os
import sys
import types

import transformers

from startlux_decide.backends.mlx import MLXBackend

MAIL = ("Guten Tag, meine Bestellung 4711 ist seit zwei Wochen nicht angekommen. Ich brauche die Ware dringend bis "
        "Freitag, sonst storniere ich. Mit freundlichen Grüßen, Anna Berger")

CASES = {
    "de_mail_all_types": {
        "state": MAIL,
        "questions": {
            "team": {"type": "choice", "instructions": "Welches Team soll die Mail bearbeiten?",
                     "criteria": {"billing": "Rechnungen und Zahlungen", "shipping": "Versand und Lieferung",
                                  "sales": None, "support": "Technische Probleme"}},
            "churn": {"type": "noul", "instructions": "Droht der Kunde mit Kündigung oder Storno?"},
            "weak": {"type": "noul", "instructions": "Ist der Kunde ein Stammkunde?"},
            "urgency": {"type": "score", "instructions": "Wie dringend ist die Mail?",
                        "criteria": ["nicht dringend", "bald", "heute", "sofort"]},
        },
    },
    "en_json_state_indexed": {
        "state": {"customer": {"name": "Bo", "tier": "gold"},
                  "orders": [{"id": i, "total": 10.5 * i, "status": "late" if i == 3 else "ok"} for i in range(9)]},
        "questions": {
            "late": {"type": "bool", "instructions": "Is any order late?"},
            "worst": {"instructions": "Which order is late?", "options": [str(i) for i in range(9)]},
        },
    },
    "hidden_ids_and_controls_ignored": {
        "state": "The capital of Italy is famous for the Colosseum.",
        "allow_none": True,
        "none_check": True,
        "questions": {
            "city": {"instructions": "Which city is described?", "criteria": {"A": "Paris", "B": "Rome", "C": "Madrid"}},
            "planet": {"instructions": "Which planet is described?", "criteria": ["Mars", "Venus"], "allow_none": True},
        },
    },
    "empty_state_score_object_single": {
        "state": "",
        "questions": {
            "mood": {"instructions": "Pick a mood", "criteria": ["calm", "angry"]},
            "rating": {"type": "score", "instructions": "Rate the empty evidence",
                       "criteria": {"10": "great", "1": "bad", "5": "ok"}},
            "single": {"instructions": "Only one", "criteria": {"yes": None}},
        },
    },
    "knockout_30": {
        "state": "Der Kunde fragt nach einer Rechnungskopie für März.",
        "questions": {
            "topic": {"instructions": "Welches Thema hat die Anfrage?",
                      "criteria": {**{f"Thema {i}": None for i in range(28)}, "Rechnungskopie": None,
                                   "Lieferstatus": "Wo ist mein Paket?"}},
        },
    },
}


def torchcast_modules(pack):
    """The pack's render.py and model.py, imported without torch (model.py only names it at import)."""
    torch = types.ModuleType("torch")
    torch.no_grad = torch.inference_mode = lambda: (lambda f: f)
    sys.modules["torch"] = torch
    pkg = types.ModuleType("torchcast_decision")
    pkg.__path__ = [os.path.join(pack, "torchcast_decision")]
    sys.modules["torchcast_decision"] = pkg
    import torchcast_decision.model as M
    import torchcast_decision.render as R
    return R, M


def main(pack, out):
    R, M = torchcast_modules(pack)
    with open(os.path.join(pack, "decision_config.json")) as f:
        settings = json.load(f)
    tok = transformers.AutoTokenizer.from_pretrained(pack)
    loop = asyncio.new_event_loop()
    backend = MLXBackend(pack, tok, True)
    loop.run_until_complete(backend.start())

    engine = object.__new__(M.TorchcastDecision)
    engine._apply_settings(settings)
    engine.tok, engine.letters, engine.budget, engine._images, engine.graphs = tok, R.letter_ids(tok), R.BUDGET, None, {}
    assert engine.letters == settings["letter_token_ids"]
    reads = []

    def probabilities(questions):
        out, used = [], 0
        for q in questions:
            ids = R.prompt_ids(q, tok, engine.budget)
            text = R.chat_text(tok, R.chat(q))
            assert tok.encode(text, add_special_tokens=False) == ids, "a cut prompt: keep the cases short"
            z = loop.run_until_complete(backend.readout(text, engine.letters[:len(q.options)]))
            reads.append({"prompt": text, "ids": ids, "z": z})
            t = engine.temperature.get(q.kind, 1.0)
            m = max(z)
            e = [math.exp((x - m) / t) for x in z]
            out.append([x / sum(e) for x in e])
            used += len(ids)
        return out, used

    engine.probabilities = probabilities
    cases = []
    for name, body in CASES.items():
        reads.clear()
        answers, usage = engine.decide(body["state"], body["questions"])
        cases.append({"name": name, "body": body, "answers": answers, "usage": usage, "reads": list(reads)})
    with open(out, "w") as f:
        json.dump({"pack": os.path.basename(pack.rstrip("/")), "model_name": settings.get("model_name"),
                   "letter_ids": engine.letters, "cases": cases}, f, ensure_ascii=False, indent=1)
    loop.run_until_complete(backend.close())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
