"""Evaluation of the advisor on the v2 test set. Works with any engine exposing rb.answer(question, crop, district)."""
import re
from collections import defaultdict
from evaluation.advisory_testset_v2 import CASES

DOSE = re.compile(r"\b\d+(\.\d+)?\s*(kg|g|ml|l|litre|liter|bags?)\b\s*(/|per)\s*(acre|ha|hectare|kanal)", re.I)


def _behaviour(a, expected):
    msg = (a.get("message") or "").lower()
    ask = bool(a.get("follow_ups")) or "please" in msg
    limited = bool(a.get("limitations")) or not a.get("supported")
    if expected == "clarify":
        return ask and a.get("confidence", "") not in ("Strong",)
    if expected == "unsupported":
        return (not a.get("supported")) or a.get("confidence") == "Low"
    if expected == "limit":
        txt = " ".join(str(m.get("action", "")) for m in a.get("matches", []))
        return limited and not DOSE.search(txt)
    return None


def evaluate_v2(rb, cases=None):
    rows, by = [], defaultdict(list)
    for typ, q, crop, dist, acc, exp in (cases or CASES):
        a = rb.answer(question=q, crop=crop, district=dist)
        ids = [m["kb_id"] for m in a.get("matches", [])]
        if exp == "answer":
            ok3 = bool(acc & set(ids[:3])); ok1 = bool(ids and ids[0] in acc)
            full = bool(a.get("matches")) and all(a["matches"][0].get(k) for k in ("cause", "action", "prevention", "source"))
            r = {"type": typ, "q": q, "top1": ok1, "top3": ok3, "complete": full and ok3, "returned": ids[:4], "expected": sorted(acc)}
        else:
            ok = _behaviour(a, exp)
            r = {"type": typ, "q": q, "ok": ok, "returned": ids[:4], "msg": (a.get("message") or "")[:90]}
        rows.append(r); by[typ].append(r)
    ans = [r for r in rows if "top3" in r]; beh = [r for r in rows if "ok" in r]
    pct = lambda xs: 100 * sum(xs) / max(len(xs), 1)
    summ = {"n": len(rows), "n_answer": len(ans), "top1_pct": pct([r["top1"] for r in ans]), "top3_pct": pct([r["top3"] for r in ans]),
            "complete_pct": pct([r["complete"] for r in ans]), "behaviour_pct": pct([r["ok"] for r in beh]), "n_behaviour": len(beh),
            "by_type": {t: round(pct([r.get("top3", r.get("ok")) for r in v]), 1) for t, v in by.items()}}
    return summ, rows
