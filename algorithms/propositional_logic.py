"""Propositional-logic advisory engine built from the Agricultural Knowledge Base (v2).

PIPELINE  question -> (1) intent detection -> (2) crop / term extraction incl. synonyms and spelling repair
          -> (3) facts (propositions) -> (4) forward chaining over Horn clauses compiled from ALL KB fields
          -> (5) relevance ranking of the derived conclusions -> (6) structured answer, limits, follow-up questions.

PROPOSITIONS   CROP:Wheat  SYM:stripe (a query term)  CAT:Disease  STAGE:tiller  DIST:Attock  MODE:BROWSE
               ENV:LOW_WATER / ENV:HIGH_PH / ENV:SANDY_SOIL (facts derived from the soil/climate file)
HORN CLAUSES   R1  CROP:c_i                         => CROP_OK:i          (axiom for "All crops" rows)
               R2  CROP_OK:i AND SYM:k              => HIT:i              (one clause per term k of EVERY field of row i)
               R3  CROP_OK:i AND CAT:c AND MODE:BROWSE => HIT:i
               R4  HIT:i AND CAT_OK:i AND STAGE_OK:i => CAUSE:i           R5  CAUSE:i => ACTION:i, PREVENT:i, SOURCE:i
               R6  DIST:d => REGION_MATCH:i                               R7/R8  ENV:... AND CROP_OK:i => ENVHIT:i
All answer text is copied from KB rows. Synonyms are only term aliases (worm = larva), not agronomic facts.
"""
import difflib
import math
import re
from dataclasses import dataclass

STOPWORDS = set("""a an the and or of in on at to for from with without by is are was were be been it its this that these those as into onto
than then there their they them what which who whom how when where why can could should would may might will do does did not no yes any some
most more less very also about after before during between over under up down out off per each other such many much often usually common
commonly cause causes causing caused problem problems crop crops plant plants farmer farmers please tell me my our we you your i have has had
get gets getting having see seen affect affecting affected relevant practices practice consider precautions precaution take doing well kind
happening happen today now like look looks looking know need want help good best way ways thing things really just still keep keeps going
goes go field farm farms agricultural agriculture tree trees""".split())
IRREGULAR = {"leaves": "leaf", "drying": "dry", "dried": "dry", "dries": "dry", "lodging": "lodge", "shedding": "shed", "flies": "fly",
             "mites": "mite", "larvae": "larva", "worms": "worm", "boll": "boll", "bolls": "boll"}
CATEGORY_WORDS = {"disease": "Disease", "diseases": "Disease", "pest": "Pest", "pests": "Pest", "insect": "Pest", "weed": "Weed", "weeds": "Weed",
                  "fertilizer": "Nutrient Deficiency", "fertiliser": "Nutrient Deficiency", "nutrient": "Nutrient Deficiency",
                  "deficiency": "Nutrient Deficiency", "stress": "Abiotic Stress", "drought": "Abiotic Stress", "soil": "Soil Problem",
                  "management": "Management", "disorder": "Physiological Disorder"}
# Farmer-language aliases (term -> KB terms). Aliases only; they add no agronomic facts.
SYNONYMS = {
    "worm": ["larva", "caterpillar", "borer", "armyworm"], "grub": ["larva"], "maggot": ["maggot", "larva"], "caterpillar": ["larva", "caterpillar"],
    "bug": ["insect", "nymph", "aphid", "hopper"], "insect": ["insect", "aphid", "nymph"], "sucking": ["aphid", "whitefly", "hopper"],
    "short": ["stunted"], "dwarf": ["stunted"], "thin": ["thin", "stunted"], "small": ["small", "stunted"],
    "dry": ["dry", "wilt", "dead"], "dying": ["dead", "dry", "wilt"], "wilt": ["wilt", "droop", "dry"], "droop": ["wilt", "droop"],
    "rotten": ["rot", "rotting"], "rotting": ["rot"], "decay": ["rot"], "fall": ["shed", "drop"], "drop": ["shed", "drop"],
    "twist": ["curl"], "roll": ["curl"], "sticky": ["honeydew", "sooty", "sticky"], "powder": ["powdery", "mildew"], "dust": ["powdery", "spore", "black"],
    "blotch": ["spot", "lesion"], "patch": ["patch", "spot"], "yellow": ["yellow", "chlorosis", "pale"], "pale": ["pale", "yellow"],
    "hole": ["hole", "ragged"], "eaten": ["hole", "larva", "caterpillar"], "chew": ["hole", "larva"], "bite": ["hole"],
    "sour": ["sour", "smell"], "smell": ["smell", "fishy", "sour"], "sow": ["sow", "germination"], "germinate": ["germination", "sow"],
}
PHRASES = [(r"\b(rotten|rotting|black|dark|sunken)\b.{0,14}\b(bottom|bottoms|base|tip)\b", ["blossom", "end", "rot", "sunken", "leathery"]),
           (r"\bnot growing\b|\bslow growth\b|\bvery short\b", ["stunted"]), (r"\bwhite (powder|dust|coating)\b", ["powdery", "mildew"])]
INTENT_RX = {
    "prevention": r"\b(prevent\w*|avoid\w*|protect\w*|stop\w* from|keep\w* away)\b",
    "treatment": r"\b(treat\w*|control\w*|cure\w*|manage\w*|remed\w*|fix\w*|get rid|what (should|can|do) i do|how to deal)\b",
    "cause": r"\b(why|cause\w*|reason\w*|due to|because)\b",
    "info": r"\b(practice\w*|cultivat\w*|grow\w*|care of|tips|guide\w*|precaution\w*|consider\w*|tell me about|information)\b",
    "environment": r"\b(soil|ph|salin\w*|sodic\w*|sandy|irrigat\w*|rainfed|temperature|heatwave|flood\w*)\b",
    "dose": r"\b(how much|dose|dosage|per acre|per hectare|per kanal|how many kg)\b",
}
UNSUPPORTED_RX = re.compile(r"\b(price|prices|market rate|rate of|sell|buy|profit|loan|subsid\w*|insurance|tractor|weather|forecast|rain tomorrow|will it rain|tomorrow|joke)\b", re.I)
FIELD_W = {  # weight of each KB field per intent (S symptoms, C cause, R conditions, A action, P prevention, G growth stage)
    "diagnosis": dict(S=1.0, C=0.8, R=0.4, A=0.15, P=0.15, G=0.2), "cause": dict(S=0.9, C=1.0, R=0.5, A=0.15, P=0.15, G=0.2),
    "prevention": dict(S=0.5, C=0.6, R=0.3, A=0.2, P=1.0, G=0.2), "treatment": dict(S=0.6, C=0.6, R=0.3, A=1.0, P=0.3, G=0.2),
    "info": dict(S=0.4, C=0.3, R=0.4, A=0.4, P=0.4, G=0.3), "environment": dict(S=0.7, C=0.7, R=0.9, A=0.3, P=0.3, G=0.3),
    "dose": dict(S=0.6, C=0.6, R=0.3, A=1.0, P=0.3, G=0.2)}
FIELDS = dict(S="Symptoms", C="Possible_Cause", R="Relevant_Conditions", A="Recommended_Action", P="Prevention", G="Growth_Stage")
FIELD_NAMES = dict(S="symptoms", C="cause", R="conditions", A="action", P="prevention", G="growth stage")
MIN_TOTAL_IDF, MIN_STRONG_IDF = 2.0, 3.0      # "Strong" evidence thresholds (fixed before the v2 evaluation)
WATER_RX = re.compile(r"drought|water stress|water use", re.I)


def stem(tok: str) -> str:
    tok = IRREGULAR.get(tok, tok)
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("sses"):
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith(("ss", "us", "is")) and len(tok) > 3:
        tok = tok[:-1]
    for suf in ("ing", "ish", "ed"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 4:
            return tok[:-len(suf)]
    return tok


def tokens(text, drop=frozenset()):
    out = []
    for w in re.findall(r"[a-z]+", str(text).lower()):
        if len(w) >= 3 and w not in STOPWORDS:
            s = stem(w)
            if s not in drop and s not in STOPWORDS:
                out.append(s)
    return out


@dataclass(frozen=True)
class Rule:
    rid: str
    premises: tuple
    conclusion: str
    kind: str
    kb_id: int
    key: str = ""

    def __str__(self):
        return f"{self.rid}: {' AND '.join(self.premises) if self.premises else 'TRUE'}  =>  {self.conclusion}"


class KnowledgeRuleBase:
    """Compiles KB rows to rules and answers queries by forward chaining."""

    def __init__(self, kb, extra_crops=()):
        self.kb = kb.reset_index(drop=True)
        self.rows = {int(r.KB_ID): r for r in self.kb.itertuples()}
        self.crops = sorted(set(self.kb["Crop"]) - {"All crops"} | set(extra_crops))
        self.kb_crops = set(self.kb["Crop"]) - {"All crops"}
        self.crop_tokens = {t for c in self.crops if " " not in c for t in tokens(c)}   # multi-word names must not hide words like "water"
        self.categories = sorted(self.kb["Category"].unique())
        self.rules, self.ftok, self.idf = [], {}, {}
        self._compile()
        self.syn = {stem(k): [stem(v) for v in vs if stem(v) in self.vocab] for k, vs in SYNONYMS.items()}

    # ------------------------------------------------------------------ compile
    def _compile(self):
        n = len(self.rows)
        df = {f: {} for f in FIELDS}
        for i, r in self.rows.items():
            self.ftok[i] = {}
            for f, col in FIELDS.items():
                toks = set(tokens(getattr(r, col), self.crop_tokens))
                self.ftok[i][f] = toks
                for t in toks:
                    df[f][t] = df[f].get(t, 0) + 1
        self.idf = {f: {t: math.log(n / c) for t, c in d.items()} for f, d in df.items()}
        self.vocab = set().union(*[set(d) for d in df.values()])
        add = self.rules.append
        stage_vocab = set()
        for i, r in self.rows.items():
            add(Rule(f"R1.{i}", () if r.Crop == "All crops" else (f"CROP:{r.Crop}",), f"CROP_OK:{i}", "crop", i))
            if r.Crop != "All crops":
                add(Rule(f"R1b.{i}", ("CROP:ANY",), f"CROP_OK:{i}", "crop", i))
            for f in "SCRAPG":
                for k in sorted(self.ftok[i][f]):
                    add(Rule(f"R2.{i}.{f}.{k}", (f"CROP_OK:{i}", f"SYM:{k}"), f"HIT:{i}", "symptom", i, f"{f}:{k}"))
            add(Rule(f"R3.{i}", (f"CROP_OK:{i}", f"CAT:{r.Category}", "MODE:BROWSE"), f"HIT:{i}", "browse", i))
            add(Rule(f"R4cat.{i}a", (f"CAT:{r.Category}",), f"CAT_OK:{i}", "filter", i))
            add(Rule(f"R4cat.{i}b", ("CAT:ANY",), f"CAT_OK:{i}", "filter", i))
            stage_tokens = {t for t in tokens(r.Growth_Stage) if t not in ("whole", "season", "year")}
            stage_vocab |= stage_tokens
            if not stage_tokens:
                add(Rule(f"R4st.{i}", (), f"STAGE_OK:{i}", "filter", i))
            add(Rule(f"R4st.{i}b", ("STAGE:ANY",), f"STAGE_OK:{i}", "filter", i))
            for s in sorted(stage_tokens):
                add(Rule(f"R4st.{i}.{s}", (f"STAGE:{s}",), f"STAGE_OK:{i}", "filter", i, s))
            add(Rule(f"R4.{i}", (f"HIT:{i}", f"CAT_OK:{i}", f"STAGE_OK:{i}"), f"CAUSE:{i}", "cause", i))
            for out in ("ACTION", "PREVENT", "SOURCE"):
                add(Rule(f"R5.{out}.{i}", (f"CAUSE:{i}",), f"{out}:{i}", "output", i))
            if r.Region_Kind == "all":
                add(Rule(f"R6.{i}", (), f"REGION_MATCH:{i}", "region", i))
            for d in r.Region_Districts:
                add(Rule(f"R6.{i}.{d}", (f"DIST:{d}",), f"REGION_MATCH:{i}", "region", i, d))
            cause = f"{r.Possible_Cause} {r.Symptoms}".lower()               # environment rules (facts from the soil/climate file)
            if r.Crop == "All crops" and "sodicity" in cause:
                add(Rule(f"R7.{i}", ("ENV:HIGH_PH",), f"ENVHIT:{i}", "environment", i))
            if r.Crop == "All crops" and "sandy" in cause:
                add(Rule(f"R7.{i}", ("ENV:SANDY_SOIL",), f"ENVHIT:{i}", "environment", i))
            if r.Category in ("Management", "Abiotic Stress", "Physiological Disorder") and WATER_RX.search(f"{r.Possible_Cause} {r.Symptoms}"):
                add(Rule(f"R8.{i}", (f"CROP_OK:{i}", "ENV:LOW_WATER"), f"ENVHIT:{i}", "environment", i))
        self.stage_options = sorted(stage_vocab)

    # ------------------------------------------------------------------ inference
    def forward_chain(self, facts):
        """Fixpoint of modus ponens. Returns (derived facts, fired rules)."""
        known = set(facts)
        changed = True
        while changed:
            changed = False
            for r in self.rules:
                if r.conclusion not in known and all(p in known for p in r.premises):
                    known.add(r.conclusion)
                    changed = True
        return known, [r for r in self.rules if all(p in known for p in r.premises)]

    # ------------------------------------------------------------------ understanding
    def detect_crops(self, text):
        low, found = text.lower(), []
        for c in self.crops:
            cl = c.lower()
            if cl in ("orange", "dates") and not re.search(r"\b(orange|dates?) (tree|orchard|palm|crop)", low):
                continue
            if re.search(r"\b" + re.escape(cl) + r"(e?s)?\b", low):
                found.append(c)
        if not found:                                                        # spelling repair for longer crop names only
            names = {c.lower(): c for c in self.crops if " " not in c and len(c) >= 6}
            for w in set(re.findall(r"[a-z]{6,}", low)):
                if w in STOPWORDS:
                    continue
                m = difflib.get_close_matches(w, list(names), n=1, cutoff=0.85)
                if m:
                    found.append(names[m[0]])
        return found

    def detect_categories(self, text):
        words = re.findall(r"[a-z]+", text.lower())
        return sorted({CATEGORY_WORDS[w] for w in words if w in CATEGORY_WORDS} | {CATEGORY_WORDS[stem(w)] for w in words if stem(w) in CATEGORY_WORDS})

    def detect_intents(self, text):
        low = text.lower()
        found = [k for k, rx in INTENT_RX.items() if re.search(rx, low)]
        return found

    def expand(self, text, base):
        """Query weights: direct terms 1.0, synonyms/phrases 0.75, spelling repairs 0.6."""
        qw = {t: 1.0 for t in base if t in self.vocab}
        for t in base:
            for s in self.syn.get(t, []):
                qw.setdefault(s, 0.75)
            if t not in self.vocab and len(t) >= 4:
                m = difflib.get_close_matches(t, list(self.vocab), n=1, cutoff=0.74)
                if m:
                    close = difflib.SequenceMatcher(None, t, m[0]).ratio() >= 0.85   # only close repairs count as real search terms
                    qw.setdefault(m[0], 0.8 if close else 0.6)
                    for s in self.syn.get(m[0], []):
                        qw.setdefault(s, 0.6 if close else 0.45)
        for rx, adds in PHRASES:
            if re.search(rx, text.lower()):
                for s in adds:
                    if stem(s) in self.vocab:
                        qw.setdefault(stem(s), 0.75)
        return qw

    def build_facts(self, question="", crop=None, categories=(), stage=None, symptoms="", district=None, env=None):
        text = f"{question} {symptoms}"
        crops = [crop] if crop else self.detect_crops(text)
        text_cats = self.detect_categories(text)
        intents = self.detect_intents(text)
        base = tokens(text, self.crop_tokens | set(CATEGORY_WORDS))
        low, intent_words = text.lower(), set()                  # words that state the INTENT (prevent, cultivation...) are not symptoms
        for k in ("prevention", "treatment", "cause", "info", "dose"):
            for m in re.finditer(INTENT_RX[k], low):
                intent_words |= {stem(w) for w in re.findall(r"[a-z]+", m.group(0))}
        base = [t for t in base if t not in intent_words]
        qw = self.expand(text, base)
        browse = not any(w >= 0.75 for w in qw.values())      # weak guesses alone never drive retrieval
        if browse:
            qw = {}
        facts = {f"CROP:{c}" for c in crops}
        cats = list(categories)
        if browse:
            if not cats:
                cats = text_cats or (["Management"] if ("info" in intents or "treatment" in intents or crops) else [])
        facts |= {f"CAT:{c}" for c in cats} or {"CAT:ANY"}
        facts.add(f"STAGE:{stem(stage.lower())}" if stage else "STAGE:ANY")
        facts |= {f"SYM:{t}" for t in qw}
        if browse and cats and crops:
            facts.add("MODE:BROWSE")
        elif qw and not crops:
            facts.add("CROP:ANY")
        if district:
            facts.add(f"DIST:{district}")
        for k, v in (env or {}).items():
            if v:
                facts.add(f"ENV:{k}")
        parsed = {"crops": crops, "categories": text_cats, "ui_categories": list(categories), "symptom_words": sorted(base),
                  "expanded_terms": sorted(t for t, w in qw.items() if w < 1.0), "intents": intents, "qw": qw, "browse": browse, "browse_cats": cats}
        return facts, parsed

    # ------------------------------------------------------------------ environment-only conclusions (used by the planner)
    def env_conclusions(self, crop, env):
        facts = {f"CROP:{crop}", "CROP:ANY"} if False else {f"CROP:{crop}"}
        facts |= {f"ENV:{k}" for k, v in (env or {}).items() if v}
        known, fired = self.forward_chain(facts)
        out = []
        for i in sorted({r.kb_id for r in fired if r.kind == "environment"}):
            if f"ENVHIT:{i}" in known:
                row = self.rows[i]
                out.append({"kb_id": i, "crop": row.Crop, "cause": row.Possible_Cause, "action": row.Recommended_Action, "source": row.Source,
                            "rule": next(str(r) for r in fired if r.kb_id == i and r.kind == "environment")})
        return out

    # ------------------------------------------------------------------ answer
    def answer(self, question="", crop=None, categories=(), stage=None, symptoms="", district=None, env=None, top_k=5):
        text = f"{question} {symptoms}".strip()
        facts, P = self.build_facts(question, crop, categories, stage, symptoms, district, env)
        out = {"supported": False, "confidence": "Low", "message": "", "matches": [], "env_notes": [], "parsed": P, "facts": sorted(facts),
               "n_rules": len(self.rules), "intents": P["intents"] or (["diagnosis"] if P["symptom_words"] else []), "limitations": [], "follow_ups": [],
               "direct_answer": "", "context_used": {}, "context_missing": [], "diagnosis_status": ""}
        crops = P["crops"]
        out["context_used"] = {"crop": crops or None, "district": district, "growth stage": stage,
                               "environment facts": sorted(k for k, v in (env or {}).items() if v) or None}
        out["context_missing"] = [k for k, v in (("crop", crops), ("growth stage", stage)) if not v]
        if UNSUPPORTED_RX.search(text):
            out["message"] = ("This question is about prices, weather, finance or equipment, which the knowledge base does not cover. No answer is generated; "
                              "please ask a local agriculture extension officer.")
            out["limitations"].append("Outside the scope of the agricultural knowledge base.")
            return out
        if "dose" in P["intents"]:
            out["limitations"].append("The knowledge base gives no per-acre dose rates; only the general guidance below is available. Confirm quantities with an extension officer or the product label.")
        if crops and not any(c in self.kb_crops for c in crops):
            out["message"] = (f"The knowledge base has no entries specific to {', '.join(crops)}, so it does not contain enough information to answer reliably. "
                              f"It covers: {', '.join(sorted(self.kb_crops))}.")
            out["follow_ups"] = ["Is one of the crops covered by the knowledge base affected? Please name it."]
            return out
        intent = P["intents"] or ["diagnosis" if P["symptom_words"] else "info"]
        weights = {f: max(FIELD_W[k][f] for k in intent if k in FIELD_W) for f in FIELDS}
        if not P["intents"] and P["symptom_words"]:
            weights = FIELD_W["diagnosis"]
        known, fired = self.forward_chain(facts)
        by_row = {}
        for r in fired:
            by_row.setdefault(r.kb_id, []).append(r)
        qw, text_cats = P["qw"], set(P["categories"]) - set(P["ui_categories"])
        cands = []
        for i, rules_i in by_row.items():
            if f"CAUSE:{i}" not in known:
                continue
            row = self.rows[i]
            sym = [r for r in rules_i if r.kind == "symptom"]
            browse = any(r.kind == "browse" for r in rules_i)
            matched = {}
            score = 0.0
            for r in sym:
                f, t = r.key.split(":", 1)
                score += weights[f] * qw.get(t, 0) * self.idf[f].get(t, 0)
                matched.setdefault(t, set()).add(FIELD_NAMES[f])
            if browse:
                score += 1.0 + (0.5 if row.Category == "Management" else 0)
            if crops and row.Crop != "All crops":
                score *= 1.15
            elif crops:
                score *= 0.6
            if row.Category in text_cats:
                score *= 1.3
            region_ok = f"REGION_MATCH:{i}" in known
            if district and region_ok:
                score += 0.25
            if score <= 0:
                continue
            direct = [t for t in matched if qw.get(t, 0) >= 0.75]
            ev = sum(max(self.idf[f].get(t, 0) for f in FIELDS) for t in direct)
            strong = (len(direct) >= 2 and ev >= MIN_TOTAL_IDF) or any(max(self.idf[f].get(t, 0) for f in FIELDS) >= MIN_STRONG_IDF for t in direct)
            cands.append((score, i, matched, browse, strong, region_ok))
        cands.sort(key=lambda c: (-c[0], c[1]))
        if cands:
            top = cands[0][0]
            cands = [c for c in cands if c[0] >= max(0.3 * top, 0.5)][:top_k]
        for score, i, matched, browse, strong, region_ok in cands:
            row = self.rows[i]
            out["matches"].append({
                "kb_id": i, "crop": row.Crop, "category": row.Category, "stage": row.Growth_Stage, "symptoms": row.Symptoms, "cause": row.Possible_Cause,
                "conditions": row.Relevant_Conditions, "action": row.Recommended_Action, "prevention": row.Prevention, "source": row.Source,
                "region": row.Applicable_District_Region, "score": round(score, 2), "strong": strong,
                "matched_words": sorted(f"{t} ({'/'.join(sorted(fs))})" for t, fs in matched.items()),
                "mode": "general guidance (category browse)" if browse else ("strong match" if strong else "partial match"),
                "region_note": ("" if not district or region_ok else f"Note: this KB entry is listed mainly for other districts ({row.Applicable_District_Region}), not {district}."),
                "trace": [str(r) for r in by_row[i] if (r.kind in ("symptom", "browse", "cause", "output") or (r.kind == "crop" and (r.premises == () or r.premises[0] in facts)))
                          and (r.kind != "symptom" or r.key.split(":", 1)[1] in matched)]})
        for i in sorted(by_row):
            if f"ENVHIT:{i}" in known:
                row = self.rows[i]
                out["env_notes"].append({"kb_id": i, "cause": row.Possible_Cause, "action": row.Recommended_Action, "source": row.Source,
                                         "rule": next(str(r) for r in by_row[i] if r.kind == "environment")})
        m = out["matches"]
        if m:
            span = {x["crop"] for x in m[:3] if x["crop"] != "All crops"}
            out["supported"] = True
            if m[0]["mode"].startswith("general"):
                out["confidence"] = "General"
            elif m[0]["strong"] and not (not crops and len(span) > 1):
                out["confidence"] = "Strong"
            else:
                out["confidence"] = "Partial"
            if not crops:
                out["follow_ups"].append("Which crop is affected? (for example wheat, rice, cotton, maize, sugarcane) - naming the crop makes the answer much more precise.")
            if out["confidence"] == "Partial":
                out["limitations"].append("Partial match: this is a possible explanation, not a confirmed diagnosis. Check the other symptoms listed in each entry.")
            out["message"] = f"{len(m)} knowledge-base result(s), confidence: {out['confidence']}."
            out["direct_answer"] = self._direct(m[0], out["intents"])
            out["diagnosis_status"] = "possible (not confirmed)" if "diagnosis" in out["intents"] or "cause" in out["intents"] else ""
            return out
        # nothing retrieved: ask for details instead of simply refusing
        if crops:
            out["message"] = (f"No knowledge-base entry matches those words for {', '.join(crops)}. Please describe what you see (leaf colour, spots or powder, "
                              "insects, plant height, growth stage) so the right entry can be found.")
            out["follow_ups"] = ["What exactly do you see on the plant, and at which growth stage?"]
        else:
            out["message"] = ("Please tell me which crop it is and describe the problem (for example: 'wheat leaves have orange powder' or 'how to prevent rust in wheat').")
            out["follow_ups"] = ["Which crop is affected?", "What do you see on the plant (colour, spots, insects, size)?"]
        out["limitations"].append("The available knowledge base does not contain enough information to answer this question as asked.")
        return out

    @staticmethod
    def _direct(m, intents):
        cause = m["cause"]
        if "prevention" in intents:
            return f"Prevention ({m['crop']}, {cause}): {m['prevention']}"
        if "treatment" in intents or "dose" in intents:
            return f"Recommended action ({m['crop']}, {cause}): {m['action']}"
        if "cause" in intents:
            return f"Possible cause: {cause}. Relevant conditions: {m['conditions'] or 'not stated'}."
        if "info" in intents or m["mode"].startswith("general"):
            return f"{m['category']} guidance for {m['crop']}: {m['action']} Prevention: {m['prevention']}"
        return f"Possible cause (not a confirmed diagnosis): {cause}. Recommended action: {m['action']}"
