"""Write fixtures/cases.json from the StartLux-Decision reference package on its own MLX engine.

Every read-out the reference makes is recorded with its prompt, token ids and letter logits, beside the request's
answers, so the plugin can be held to the same prompts (exactly), tokens (exactly) and probabilities (within 0.01).

    python3 tests/dump_fixtures.py <Instant pack dir> fixtures/cases.json

Needs `pip install startlux-decide mlx-vlm transformers` (the reference at commit f081ff14).
"""
import asyncio
import json
import sys

from startlux_decide.backends.mlx import MLXBackend
from startlux_decide.modelcfg import load_model_folder, load_tokenizer
from startlux_decide.pipeline import Decider, default_controls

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
    "hidden_ids_allow_none": {
        "state": "The capital of Italy is famous for the Colosseum.",
        "allow_none": True,
        "questions": {
            "city": {"instructions": "Which city is described?", "criteria": {"A": "Paris", "B": "Rome", "C": "Madrid"}},
            "planet": {"instructions": "Which planet is described?", "criteria": ["Mars", "Venus"]},
        },
    },
    "no_none_check_score_object": {
        "state": "",
        "none_check": False,
        "questions": {
            "mood": {"instructions": "Pick a mood", "criteria": ["calm", "angry"]},
            "rating": {"type": "score", "instructions": "Rate the empty evidence",
                       "criteria": {"10": "great", "1": "bad", "5": "ok"}},
            "single": {"instructions": "Only one", "criteria": ["yes"]},
        },
    },
    "knockout_30": {
        "state": "Der Kunde fragt nach einer Rechnungskopie für März.",
        "questions": {
            "topic": {"instructions": "Welches Thema hat die Anfrage?",
                      "criteria": [f"Thema {i}" for i in range(28)] + ["Rechnungskopie", "Lieferstatus"]},
        },
    },
}


async def main(pack: str, out: str) -> None:
    folder = load_model_folder(pack)
    tok = load_tokenizer(pack)
    backend = MLXBackend(pack, tok, folder.bidirectional)
    await backend.start()
    reads = []
    inner = backend.readout

    async def recording(prompt, letter_ids, media=None):
        z = await inner(prompt, letter_ids, media)
        reads.append({"prompt": prompt, "ids": tok.encode(prompt, add_special_tokens=False), "z": z})
        return z

    backend.readout = recording
    decider = Decider(folder, backend, defaults=default_controls(folder, none_check=True))
    cases = []
    for name, body in CASES.items():
        reads.clear()
        ctl = decider.controls(body)
        d = await decider.decide(body["state"], body["questions"], ctl)
        cases.append({"name": name, "body": body, "answers": d.answers, "usage": d.usage, "reads": list(reads)})
    with open(out, "w") as f:
        json.dump({"pack": pack.rstrip("/").split("/")[-1], "letter_ids": decider.letter_ids, "cases": cases}, f,
                  ensure_ascii=False, indent=1)
    await backend.close()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2]))
