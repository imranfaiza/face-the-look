"""
Face the Look: makeup recommender, version 1
Run:  pip install numpy   then   python face_the_look.py

1. Load 48 looks      2. Clean the text       3. Score: BM25, TF-IDF, word vectors
4. Personalize        5. Evaluate with Precision@3
"""
import base64, csv, json, math, re
from collections import Counter
import numpy as np

# ---------- 1. data ----------
looks = list(csv.DictReader(open("looks.csv", encoding="utf8")))
FIELDS = ("title", "aesthetic", "intensity", "difficulty", "emphasis", "techniques", "description", "shown_on")

# ---------- 2. preprocessing ----------
STOP = set("a an and are as at be but by for from i in into is it its my of on or so that the them to with without me makeup look looks tutorial".split())
FIX = {"smokey": "smoky", "grungy": "grunge", "gothic": "goth", "guys": "men", "guy": "men", "glowy": "glow", "glowing": "glow"}
def tokens(text):
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        w = FIX.get(w, w)
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"): w = w[:-1]   # eyes -> eye
        if w not in STOP: out.append(w)
    return out
docs = [tokens(" ".join(l[f] for f in FIELDS)) for l in looks]
N, avg = len(docs), sum(map(len, docs)) / len(docs)
df = Counter(w for d in docs for w in set(d))
idf = {w: math.log(1 + (N - n + .5) / (n + .5)) for w, n in df.items()}

# ---------- 3. scoring ----------
def bm25(q, k=1.5, b=.75):
    out = []
    for d in docs:
        tf = Counter(d)
        out.append(sum(idf[w] * tf[w] * (k + 1) / (tf[w] + k * (1 - b + b * len(d) / avg)) for w in q if w in tf))
    return np.array(out)

def tfidf(q):
    vec = lambda d: {w: n * idf.get(w, 0) for w, n in Counter(d).items()}
    size = lambda v: math.sqrt(sum(x * x for x in v.values())) or 1
    a = vec(q)
    return np.array([sum(a[w] * v.get(w, 0) for w in a) / size(a) / size(v) for v in map(vec, docs)])

_v = json.load(open("vectors.json"))
_m = np.frombuffer(base64.b64decode(_v["b64"]), np.int8).reshape(-1, _v["dim"]).astype(float)
VEC = {}
for w, row in zip(_v["words"], _m): VEC.setdefault((tokens(w) or [w])[0], row)
def embed(d):                                  # rare words count more
    s = np.zeros(_v["dim"])
    for w in d:
        if w in VEC: s += VEC[w] * idf.get(w, 2.0)
    return s / (np.linalg.norm(s) or 1)
D = np.array([embed(d) for d in docs])
def semantic(q): return D @ embed(q)

def norm(x): return (x - x.min()) / ((x.max() - x.min()) or 1)
def blend(q): return .5 * norm(bm25(q)) + .5 * norm(semantic(q))

# ---------- 4. personalize ----------
# Features are a scale from -1 to 1, not labels. Near 0 = no effect.
# (feature, side, techniques that suit it, techniques that fight it)
RULES = [
    ("hooded",  +1, {"thin liner", "lifted wing", "above crease shadow", "light shadow"}, {"dark lid", "heavy liner"}),
    ("monolid", +1, {"floating liner", "winged liner", "smoky gradient", "shimmer lid"}, {"above crease shadow"}),
    ("tilt",    -1, {"lifted wing", "winged liner"}, set()),               # downturned
    ("spacing", -1, {"thin liner", "lifted wing"}, {"heavy liner"}),       # close-set
    ("lips",    -1, {"overlined lip", "ombre lip", "gloss"}, set()),       # thinner
    ("face",    -1, {"lifted blush", "soft contour"}, set()),              # rounder
]
def fit(look, me):
    t, s = set(look["techniques"].split(", ")), 0
    for name, side, good, bad in RULES:
        strength = max(0, me.get(name, 0) * side)
        s += strength * (bool(t & good) - bool(t & bad))
    return max(-1, min(1, s))
def personalized(q, me, weight=.2):
    return (1 - weight) * blend(q) + weight * np.array([fit(l, me) for l in looks])

# ---------- 5. evaluate ----------
# (search, features, styles that count, emphasis that counts). Written before running.
TESTS = [
    ("grungy smudged liner for a concert", {"hooded": 1},  {"grunge", "goth"},     "eyes"),
    ("subtle makeup for guys",             {},             {"natural"},            "skin"),
    ("glowy dewy skin for summer",         {},             {"natural"},            "skin"),
    ("bold red lips for date night",       {"lips": -.7},  {"classic", "smoky"},   "lips"),
    ("winged liner that lifts my eyes",    {"tilt": -.8},  {"classic"},            "eyes"),
    ("colorful graphic liner festival",    {"monolid": 1}, {"graphic"},            "eyes"),
    ("fuller looking lips",                {"lips": -.8},  {"nineties"},           "lips"),
    ("party glam for deep skin",           {},             {"glam", "soft glam"},  None),
    ("quick everyday natural look",        {},             {"natural"},            "skin"),
    ("sultry smokey eye",                  {"spacing": -.8}, {"smoky"},            "eyes"),
]
def top3(s): return list(np.argsort(-s, kind="stable")[:3])
if __name__ == "__main__":
    P, F, log = {}, {}, []
    for text, me, styles, emph in TESTS:
        q = tokens(text); print(f"\n{text}   {me or ''}")
        for name, s in [("TF-IDF", tfidf(q)), ("BM25", bm25(q)), ("Semantic", semantic(q)), ("Blend", blend(q)), ("Personalized", personalized(q, me))]:
            t = top3(s)
            p = np.mean([looks[i]["aesthetic"] in styles and emph in (None, looks[i]["emphasis"]) for i in t])
            P.setdefault(name, []).append(p)
            if me: F.setdefault(name, []).append(np.mean([fit(looks[i], me) > 0 for i in t]))
            log.append(dict(query=text, method=name, p3=round(float(p), 2), top3=[int(i) for i in t]))
            print(f"  {name:13}{p:.2f}  " + " | ".join(looks[i]["title"] for i in t))
    print(f"\n{'':15}Precision@3   Technique fit@3")
    for n in P: print(f"  {n:13}{np.mean(P[n]):.2f}          {np.mean(F[n]):.2f}")
    json.dump(log, open("results.json", "w"), indent=1)
    print(N, "looks,", len(df), "unique words,", round(avg, 1), "words per look", Counter(l["aesthetic"] for l in looks), Counter(x for l in looks for x in l["shown_on"].split(", ") if x))
