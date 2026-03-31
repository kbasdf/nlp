#!/usr/bin/env python3
"""
pretty.py

Normalized pipeline with improved company extraction from long noisy text.

- Reads input JSON (update INPUT_PATH if needed)
- Extracts linkedin_link, name, designation, company, location, followers, skills
- Uses spaCy NER and heuristics to pick a company keyword from long text
- Filters out recruiter records and invalid company tokens
- Rejects sentence-like candidates such as "working from home"
- Writes cleaned_fixed.json and cleaned_pretty.json
"""

import json
import re
import html
from urllib.parse import urlparse, unquote
from pathlib import Path
from difflib import SequenceMatcher

import spacy

# ---------- Paths (update INPUT_PATH to your actual file) ----------
INPUT_PATH = Path(r"C:\Users\HP\Desktop\c programs\nlp\output.json")
OUTPUT_PATH = Path(r"C:\Users\HP\Desktop\c programs\nlp\cleaned_fixed.json")
OUTPUT_PRETTY = Path(r"C:\Users\HP\Desktop\c programs\nlp\cleaned_pretty.json")

# ---------- Gazetteer (extend as needed) ----------
COMPANY_GAZETTEER = [
    "Teleperformance", "Concentrix", "Paytm", "Paytm", "Amazon", "Spinny",
    "Accenture", "TCS", "Infosys", "Wipro", "HCL", "Capgemini", "American Express","amex","tp"
]
LOCATION_GAZETTEER = [
    "Noida", "Gurgaon", "Gurugram", "Delhi", "New Delhi", "NCR", "Haryana", "India"
]

# ---------- Recruiter keywords (case-insensitive) ----------
RECRUITER_KEYWORDS = [
    "hr", "human resources", "talent acquisition", "talent partner", "recruiter",
    "recruitment", "people operations", "people ops", "sourcer", "staffing", "hiring",
    "volume hiring", "talent acquisition lead"
]

# ---------- Invalid company tokens (common non-company words / names) ----------
INVALID_COMPANY_TOKENS = {
    "working", "worked", "work", "workforce", "vikas", "vivek", "trader", "employee", "staff",
    "experience", "education", "university", "area", "wfh", "work from home", "working from home"
}

# ---------- Regex and helpers ----------
URL_RE = re.compile(r"https?://[^\s\"']+")
LINKEDIN_DOMAIN_RE = re.compile(r"(linkedin\.com)", re.I)
FOLLOWERS_RE = re.compile(r"([\d,\.]+)\+?\s*followers?", re.I)
DASH_SPLIT_RE = re.compile(r"\s*-\s*|\s*–\s*|\s*\|\s*")
TITLE_CLEAN_RE = re.compile(r"[^A-Za-z0-9 &/.,'-]")
ROLE_WORDS_RE = re.compile(
    r"\b(manager|executive|analyst|engineer|developer|director|lead|associate|specialist|consultant|vp|vice|intern|trainer|recruiter|sourcer|support|quality|customer service|business development|product manager|project manager)\b",
    re.I
)

def clean_text(t):
    if t is None:
        return None
    s = html.unescape(str(t)).strip()
    s = re.sub(r"\s+", " ", s)
    s = TITLE_CLEAN_RE.sub("", s)
    return s.strip()

def normalize_url(url: str) -> str:
    if not url:
        return None
    url = html.unescape(url.strip())
    url = re.sub(r"#\:~\:text=.*$", "", url)
    url = unquote(url).rstrip(".,;")
    try:
        p = urlparse(url)
        if p.netloc:
            path = p.path.rstrip("/")
            return f"{p.netloc}{path}".lstrip("/")
    except Exception:
        pass
    return url

def extract_followers(text: str):
    if not text:
        return None
    m = FOLLOWERS_RE.search(text)
    if m:
        return m.group(1).replace(",", "")
    m2 = re.search(r"([\d\.]+[KMk]?)\+?\s*followers?", text, re.I)
    if m2:
        return m2.group(1)
    return None

def fuzzy_match_gazetteer(token: str, gazetteer: list, threshold: float = 0.78):
    if not token:
        return None
    token_l = token.lower()
    best = None
    best_score = 0.0
    for g in gazetteer:
        score = SequenceMatcher(None, token_l, g.lower()).ratio()
        if score > best_score:
            best_score = score
            best = g
    if best_score >= threshold:
        return best
    return None

def contains_recruiter_keyword(record) -> bool:
    combined = " ".join([str(v) for v in record.values() if v])
    combined = combined.lower()
    for kw in RECRUITER_KEYWORDS:
        if kw in combined:
            return True
    return False

# ---------- spaCy setup ----------
try:
    nlp = spacy.load("en_core_web_sm")
except Exception as e:
    raise RuntimeError("Install spaCy and model: python -m spacy download en_core_web_sm") from e

# Add EntityRuler patterns for gazetteer (spaCy v3+)
patterns = []
for comp in COMPANY_GAZETTEER:
    patterns.append({"label": "ORG", "pattern": comp})
for loc in LOCATION_GAZETTEER:
    patterns.append({"label": "GPE", "pattern": loc})
ruler = nlp.add_pipe("entity_ruler", config={"overwrite_ents": False}, before="ner")
ruler.add_patterns(patterns)

# ---------- Helpers ----------
def looks_like_person_name(text: str) -> bool:
    if not text or not isinstance(text, str):
        return False
    parts = [p for p in re.split(r"\s+", text.strip()) if p]
    if not (1 <= len(parts) <= 4):
        return False
    cap_count = 0
    for p in parts:
        if len(p) == 1 and p.isupper():
            cap_count += 1
        elif re.match(r"^[A-Z]\.$", p):
            cap_count += 1
        elif p[0].isupper():
            cap_count += 1
    if any(g.lower() in text.lower() for g in COMPANY_GAZETTEER):
        return False
    return cap_count == len(parts)

def is_sentence_like(text: str) -> bool:
    """
    Heuristic to detect ordinary sentences or phrases that are unlikely to be company names.
    Returns True if text looks like a sentence/phrase (contains verbs, stopwords, prepositions,
    or a high stopword ratio), else False.
    """
    if not text:
        return False
    s = clean_text(text)
    # quick blacklist exact matches
    if s.lower() in INVALID_COMPANY_TOKENS:
        return True
    # tokenization and POS
    doc = nlp(s)
    # count verbs and stopwords
    verb_count = sum(1 for t in doc if t.pos_ == "VERB")
    stopword_count = sum(1 for t in doc if t.is_stop)
    token_count = max(1, len([t for t in doc if not t.is_punct and t.text.strip()]))
    # if there are verbs present, it's likely a sentence
    if verb_count >= 1:
        return True
    # if stopword ratio is high (e.g., > 0.5) and length > 2, treat as sentence
    if token_count > 2 and (stopword_count / token_count) > 0.5:
        return True
    # if contains common sentence connectors or prepositions that indicate phrase not name
    sentence_indicators = {"where", "have", "effectively", "resolved", "from", "home", "with", "about", "during", "since"}
    words = {t.text.lower() for t in doc if t.is_alpha}
    if words & sentence_indicators:
        # but allow if the phrase contains a clear ORG or gazetteer match (handled elsewhere)
        return True
    return False

def is_valid_company(candidate: str, record: dict = None) -> bool:
    """
    Return True if candidate looks like a valid company name.
    Reject:
      - None/empty
      - tokens in INVALID_COMPANY_TOKENS
      - sentence-like phrases (using is_sentence_like)
      - single-token verbs (POS == VERB)
      - obvious person names (looks_like_person_name)
    Accept:
      - exact or fuzzy gazetteer matches
      - short uppercase abbreviations (e.g., TP)
      - multi-word titlecase spans that pass validation
    """
    if not candidate:
        return False
    cand = clean_text(candidate)
    if not cand:
        return False
    cand_lower = cand.lower()
    if cand_lower in INVALID_COMPANY_TOKENS:
        return False
    # reject if candidate equals the person's name
    if record and "name" in record and record["name"]:
        if cand_lower == str(record["name"]).strip().lower():
            return False
    # reject sentence-like phrases
    if is_sentence_like(cand):
        return False
    # allow short uppercase abbreviations like 'TP' or 'TL'
    if len(cand) <= 4 and cand.isupper():
        return True
    # fuzzy match to gazetteer -> accept
    if fuzzy_match_gazetteer(cand, COMPANY_GAZETTEER, threshold=0.7):
        return True
    # if looks like a person name, reject
    if looks_like_person_name(cand):
        return False
    # use spaCy to check POS for single-token candidates
    tokens = nlp(cand)
    if len(tokens) == 1:
        tok = tokens[0]
        if tok.pos_ == "VERB":
            return False
    # reject if candidate is mostly common English words
    common_words = {"where", "have", "effectively", "resolved", "experience", "education", "university", "customer", "service", "area", "from", "home", "working"}
    token_words = [w.lower() for w in re.split(r"\W+", cand) if w]
    if len(token_words) > 0 and all(w in common_words for w in token_words):
        return False
    return True

def choose_best_company(candidates):
    if not candidates:
        return None
    cleaned = []
    for c in candidates:
        if not c:
            continue
        s = clean_text(c)
        s = re.sub(r"\b(Experience|Experience\.|Graphic|Read more|...)\b.*$", "", s, flags=re.I).strip()
        s = re.sub(r"\s{2,}", " ", s)
        if s:
            cleaned.append(s)
    for s in cleaned:
        for g in COMPANY_GAZETTEER:
            if g.lower() == s.lower() or g.lower() in s.lower():
                if is_valid_company(g, None):
                    return g
    for s in cleaned:
        fm = fuzzy_match_gazetteer(s, COMPANY_GAZETTEER, threshold=0.7)
        if fm and is_valid_company(fm, None):
            return fm
    short_candidates = [s for s in cleaned if 1 <= len(s.split()) <= 3 and is_valid_company(s, None)]
    if short_candidates:
        short_candidates.sort(key=lambda x: len(x))
        return short_candidates[0]
    for s in cleaned:
        if is_valid_company(s, None):
            return s
    return None

# ---------- New: extract company from long noisy text ----------
def extract_company_from_long_text(text, record=None):
    """
    Given a long noisy string, attempt to find a company keyword:
      1) Use spaCy NER to find ORG entities (prefer gazetteer matches).
      2) If none, look for titlecase sequences (capitalized multiword spans).
      3) Filter candidates with is_valid_company; return first best match or None.
    """
    if not text:
        return None
    s = clean_text(text)
    doc = nlp(s)

    # 1) ORG entities (prefer gazetteer)
    orgs = [ent.text for ent in doc.ents if ent.label_ == "ORG"]
    if orgs:
        for o in orgs:
            fm = fuzzy_match_gazetteer(o, COMPANY_GAZETTEER, threshold=0.6)
            if fm and is_valid_company(fm, record):
                return fm
        for o in orgs:
            if is_valid_company(o, record):
                return o

    # 2) Titlecase multiword spans (e.g., "American Express")
    tokens = [t.text for t in doc]
    title_spans = []
    i = 0
    while i < len(tokens):
        if tokens[i] and tokens[i][0].isupper():
            j = i
            span = [tokens[j]]
            j += 1
            while j < len(tokens) and tokens[j] and tokens[j][0].isupper():
                span.append(tokens[j])
                j += 1
            if len(span) >= 1:
                candidate = " ".join(span)
                title_spans.append(candidate)
            i = j
        else:
            i += 1

    multi_spans = [s for s in title_spans if len(s.split()) >= 2]
    for cand in multi_spans:
        if is_valid_company(cand, record):
            fm = fuzzy_match_gazetteer(cand, COMPANY_GAZETTEER, threshold=0.6)
            if fm:
                return fm
            return cand

    single_spans = [s for s in title_spans if len(s.split()) == 1]
    for cand in single_spans:
        if is_valid_company(cand, record):
            fm = fuzzy_match_gazetteer(cand, COMPANY_GAZETTEER, threshold=0.6)
            if fm:
                return fm
            return cand

    # 3) As a last resort, search for known company substrings in the text
    for g in COMPANY_GAZETTEER:
        if g.lower() in s.lower() and is_valid_company(g, record):
            return g

    return None

# ---------- Extraction functions ----------
def extract_name(record):
    for k in ("LC20lb", "VuuXrf", "name", "title"):
        if k in record and record[k]:
            val = clean_text(record[k])
            val = re.sub(r"^LinkedIn\s*·\s*", "", val, flags=re.I)
            parts = DASH_SPLIT_RE.split(val)
            if parts:
                candidate = parts[0].strip()
                if len(candidate.split()) <= 4 and not any(g.lower() in candidate.lower() for g in COMPANY_GAZETTEER):
                    return " ".join([p.capitalize() for p in candidate.split()])
            if "·" in val:
                parts2 = [p.strip() for p in val.split("·") if p.strip()]
                if len(parts2) >= 2:
                    return " ".join([p.capitalize() for p in parts2[-1].split()])
            words = val.split()
            if len(words) >= 2 and words[0][0].isupper():
                return " ".join([p.capitalize() for p in val.split()])
    if "LC20lb" in record and record["LC20lb"]:
        txt = clean_text(record["LC20lb"])
        parts = DASH_SPLIT_RE.split(txt)
        if parts:
            cand = parts[0].strip()
            if len(cand.split()) <= 4:
                return " ".join([p.capitalize() for p in cand.split()])
    return None

def extract_location(record, doc=None):
    for k in ("YrbPuc", "YrbPuc 4", "YrbPuc 3"):
        if k in record and record[k]:
            val = clean_text(record[k])
            if "," in val:
                return val.split(",")[0].strip()
            for loc in LOCATION_GAZETTEER:
                if loc.lower() in val.lower():
                    return loc
            return val
    for k in ("vzmbzf href", "vzmbzf"):
        if k in record and record[k]:
            v = str(record[k])
            for loc in LOCATION_GAZETTEER:
                if loc.lower() in v.lower():
                    return loc
    if doc is None:
        text_candidates = []
        for k in ("VwiC3b", "VwiC3b 2", "VwiC3b 3", "LC20lb"):
            if k in record and record[k]:
                text_candidates.append(str(record[k]))
        doc = nlp(" . ".join(text_candidates))
    gpes = [ent.text for ent in doc.ents if ent.label_ in ("GPE", "LOC")]
    if gpes:
        for g in gpes:
            for loc in LOCATION_GAZETTEER:
                if loc.lower() in g.lower():
                    return loc
        return gpes[0]
    return None

def extract_short_designation_from_text(text, doc=None):
    if not text:
        return None
    s = clean_text(text)
    m = re.search(r"\b(quality analyst|quality assurance analyst|quality analyst|senior quality analyst|senior quality|quality engineer|quality)\b", s, re.I)
    if m:
        return m.group(0).title()
    tokens = s.split()
    for i, tok in enumerate(tokens):
        if ROLE_WORDS_RE.search(tok):
            left = tokens[i-1] if i-1 >= 0 else ""
            right = tokens[i+1] if i+1 < len(tokens) else ""
            candidates = []
            if left:
                candidates.append(f"{left} {tok}")
            candidates.append(tok)
            if right:
                candidates.append(f"{tok} {right}")
            for cand in candidates:
                if len(cand.split()) <= 4 and ROLE_WORDS_RE.search(cand):
                    return cand.title()
    if doc is None:
        doc = nlp(s)
    for chunk in doc.noun_chunks:
        if ROLE_WORDS_RE.search(chunk.text):
            short = re.split(r"\b(with|who|that|having|with a)\b", chunk.text, flags=re.I)[0].strip()
            short = " ".join(short.split()[:4])
            return short.title()
    parts = [p.strip() for p in DASH_SPLIT_RE.split(s) if p.strip()]
    for p in parts:
        if ROLE_WORDS_RE.search(p):
            return " ".join(p.split()[:4]).title()
    return None

def extract_designation_and_company(record, doc=None):
    text_candidates = []
    for k in ("LC20lb", "VwiC3b", "VwiC3b 2", "VwiC3b 3", "YrbPuc 3", "YrbPuc 5"):
        if k in record and record[k]:
            text_candidates.append(str(record[k]))
    text = " . ".join(text_candidates).strip()
    if not text:
        return (None, None, None)
    text_clean = clean_text(text)
    if doc is None:
        doc = nlp(text_clean)
    explicit_candidates = []
    for k in ("VwiC3b 3", "VwiC3b 4", "YrbPuc 3", "YrbPuc 5"):
        if k in record and record[k]:
            explicit_candidates.append(str(record[k]))
    if "LC20lb" in record and record["LC20lb"]:
        parts = DASH_SPLIT_RE.split(clean_text(record["LC20lb"]))
        if len(parts) >= 2:
            explicit_candidates.append(parts[-1].strip())
    best_explicit = choose_best_company(explicit_candidates)
    for token in doc:
        if token.lower_ in ("at", "@", "in"):
            left = " ".join([t.text for t in doc[:token.i]]).strip()
            right = " ".join([t.text for t in doc[token.i+1:]]).strip()
            company = None
            location_hint = None
            if right:
                if "," in right:
                    parts = [p.strip() for p in right.split(",") if p.strip()]
                    company = parts[0]
                    if len(parts) > 1:
                        location_hint = parts[1]
                else:
                    company = right
            designation_short = extract_short_designation_from_text(left, doc=nlp(left))
            if company:
                comp_match = fuzzy_match_gazetteer(company, COMPANY_GAZETTEER)
                if comp_match:
                    company = comp_match
            final_company = best_explicit or company
            if final_company and not is_valid_company(final_company, record):
                final_company = extract_company_from_long_text(right, record) or None
            return (designation_short, final_company, location_hint)
    orgs = [ent.text for ent in doc.ents if ent.label_ == "ORG"]
    candidates = []
    if best_explicit:
        candidates.append(best_explicit)
    candidates.extend(orgs)
    parts = [p.strip() for p in DASH_SPLIT_RE.split(text_clean) if p.strip()]
    if len(parts) >= 2:
        candidates.append(parts[-1])
    long_text_company = extract_company_from_long_text(text_clean, record)
    if long_text_company:
        candidates.insert(0, long_text_company)
    valid_candidates = [c for c in candidates if is_valid_company(c, record)]
    chosen_company = choose_best_company(valid_candidates) if valid_candidates else None
    designation_short = extract_short_designation_from_text(text_clean, doc=doc)
    gpes = [ent.text for ent in doc.ents if ent.label_ in ("GPE", "LOC")]
    location_hint = None
    if gpes:
        for g in gpes:
            for loc in LOCATION_GAZETTEER:
                if loc.lower() in g.lower():
                    location_hint = loc
                    break
            if location_hint:
                break
        if not location_hint:
            location_hint = gpes[0]
    return (designation_short, chosen_company, location_hint)

def extract_skills(record):
    skills = set()
    for k in ("VwiC3b 2", "VwiC3b", "VwiC3b 4", "VwiC3b 3"):
        if k in record and record[k]:
            txt = clean_text(record[k])
            for part in re.split(r"[·,;/\|]", txt):
                p = part.strip()
                if not p:
                    continue
                if re.search(r"\b(development|business|analysis|engineer|support|manager|quality|sales|marketing|ux|ui|data|analyst|consultant)\b", p, re.I):
                    skills.add(p)
    return sorted(skills) if skills else None

# ---------- Process a single record ----------
def process_record(record):
    if contains_recruiter_keyword(record):
        return None
    out = {
        "linkedin_link": None,
        "name": None,
        "designation": None,
        "company": None,
        "location": None,
        "followers": None,
        "skills": None,
        "raw": record
    }
    for k, v in record.items():
        if v and isinstance(v, str):
            if "href" in k.lower() and "linkedin" in v.lower():
                out["linkedin_link"] = normalize_url(v)
                break
            if URL_RE.search(v) and LINKEDIN_DOMAIN_RE.search(v):
                out["linkedin_link"] = normalize_url(URL_RE.search(v).group(0))
                break
    out["name"] = extract_name(record)
    for k in ("qLRx3b", "followers", "qLRx3b 0"):
        if k in record and record[k]:
            f = extract_followers(str(record[k]))
            if f:
                out["followers"] = f
                break
    text_for_doc = " . ".join([str(record.get(k, "")) for k in ("LC20lb", "VwiC3b", "VwiC3b 2", "VwiC3b 3", "YrbPuc", "YrbPuc 3") if record.get(k)])
    doc = nlp(clean_text(text_for_doc)) if text_for_doc.strip() else None
    designation, company, location_hint = extract_designation_and_company(record, doc=doc)
    location = extract_location(record, doc=doc) or location_hint
    skills = extract_skills(record)
    if designation and out["name"] and out["name"].lower() in designation.lower():
        designation = re.sub(re.escape(out["name"]), "", designation, flags=re.I).strip(" -,.")
    if company and designation and company.lower() == designation.lower():
        for k in ("VwiC3b 3", "VwiC3b 4", "YrbPuc 3", "LC20lb"):
            if k in record and record[k]:
                cand = clean_text(record[k])
                if cand and not looks_like_person_name(cand) and is_valid_company(cand, record):
                    company = cand
                    break
    if company:
        fm = fuzzy_match_gazetteer(company, COMPANY_GAZETTEER, threshold=0.7)
        if fm:
            company = fm
    if company and not is_valid_company(company, record):
        company = None
    out["designation"] = clean_text(designation) if designation else None
    out["company"] = clean_text(company) if company else None
    out["location"] = clean_text(location) if location else None
    out["skills"] = skills
    return out

# ---------- Main ----------
def main():
    print("Input path:", INPUT_PATH.resolve())
    if not INPUT_PATH.exists():
        print(f"Input file {INPUT_PATH} not found.")
        return
    with INPUT_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    print("Loaded records:", len(data))
    cleaned = []
    skipped = 0
    for rec in data:
        processed = process_record(rec)
        if processed is None:
            skipped += 1
            continue
        cleaned.append(processed)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False)
    with OUTPUT_PRETTY.open("w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False, indent=2)
    print(f"Wrote {len(cleaned)} records to {OUTPUT_PATH} and {OUTPUT_PRETTY} (skipped {skipped} recruiter records)")

if __name__ == "__main__":
    main()
