#!/usr/bin/env python3
"""
nlp_pipeline.py

Single-file pipeline that:
 - Reads an Excel file (FILE_PATH).
 - Splits mixed cells (e.g., "Name - Company") into segments.
 - Uses spaCy NER + rule heuristics + verb+noun detection to classify segments into:
     company, location, person, linkedin_url, university_college, skill_jobrole, discarded
 - Computes a confidence score per candidate using an ensemble of signals.
 - Writes deduplicated outputs to CSV files and writes a low-confidence review CSV.
 - Prints progress and a short debug sample while running.

Configuration options are at the top of the file. Adjust FILE_PATH, thresholds, and
other lists to tune behavior for your dataset.

Run:
    python nlp_pipeline.py
"""

import re
import os
import csv
from collections import defaultdict
from datetime import datetime
import spacy
import pandas as pd

# ---------- Configuration ----------
FILE_PATH = r"C:\Users\HP\Desktop\c programs\nlp\file.xlsx"  # path to your Excel file
OUTPUT_DIR = os.path.dirname(FILE_PATH) or "."               # where CSV outputs will be written

# Progress / debug
STATUS_EVERY = 100            # print status every N rows
DEBUG_PRINTS = 5              # print up to N examples per category while running
MAX_ROWS = None               # set to an int for quick tests, or None to process all

# Confidence thresholds
CONF_ACCEPT = 0.60            # >= accept automatically as company
CONF_REVIEW = 0.40            # >= review queue (verify online / human) if < CONF_ACCEPT

# Heuristics and keyword lists (tune these for your domain)
COMPANY_KEYWORDS = [
    "ltd", "limited", "inc", "llc", "corporation", "corp", "technologies", "systems",
    "solutions", "consultancy", "consulting", "services", "group", "enterprises",
    "holdings", "partners", "industries", "global", "co.", "co", "plc", "gmbh", "pvt",
    "labs", "studios", "associates", "ventures", "capital", "bank", "centre", "center","info","infoservices","bpo"
]
UNIVERSITY_KEYWORDS = ["university", "college", "institute", "school", "academy", "faculty", "polytechnic"]
URL_PATTERN = re.compile(r"http[s]?://|www\.|linkedin\.com", flags=re.I)
EMAIL_PATTERN = re.compile(r"\S+@\S+\.\S+")

JOBROLE_KEYWORDS = [
    "customer support", "customer service", "business development", "business analyst",
    "data analyst", "data scientist", "software engineer", "software developer",
    "project manager", "product manager", "human resources", "hr manager",
    "sales manager", "account manager", "marketing manager", "technical support",
    "devops engineer", "qa engineer", "quality assurance", "graphic designer",
    "ux designer", "ui designer", "consultant", "advisor", "director", "vice president",
    "vp", "engineer", "developer", "analyst", "manager", "lead", "intern", "associate",
    "specialist", "administrator", "architect", "trainer", "recruiter", "support",
    "business development manager", "customer success", "account executive",
    "software architect", "full stack developer", "front end developer", "backend developer", "hr","human resource","director","inside","inbound"
]
JOBROLE_TOKENS = set(tok.lower() for tok in JOBROLE_KEYWORDS)

VERB_ROOTS = {
    "pay", "shop", "book", "drive", "ride", "send", "grab", "snap", "zoom", "drop",
    "flip", "share", "link", "trade", "sell", "buy", "order", "deliver", "serve",
    "hire", "work", "grow", "mint", "coin", "cash", "scan", "fetch", "tap", "payu","zant","trix"
}

COMPANY_WHITELIST = {"paypal", "paytm", "payme", "uber", "amazon", "google", "microsoft", "oracle", "ibm", "dell", "ncr", "hcl","concentrix","daksh","IBM","spinny","wipro","tcs","tata consultancy","consultancy"}

MIN_COMPANY_WORDS = 2
MIN_SINGLE_TOKEN_COMPANY_LEN = 4

SEGMENT_SEPARATORS = [r"\s*-\s*", r"\s*–\s*", r"\s*\|\s*", r"\s*\/\s*", r"\s*,\s*"]

# ---------- Load spaCy ----------
# If you have resources, consider switching to "en_core_web_trf" for better NER.
nlp = spacy.load("en_core_web_sm")

# ---------- Helpers ----------
def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())

def is_url(text: str) -> bool:
    return bool(URL_PATTERN.search(text))

def is_email(text: str) -> bool:
    return bool(EMAIL_PATTERN.search(text))

def contains_company_keyword(text: str) -> bool:
    t = text.lower()
    return any(kw in t for kw in COMPANY_KEYWORDS)

def contains_university_keyword(text: str) -> bool:
    t = text.lower()
    return any(kw in t for kw in UNIVERSITY_KEYWORDS)

def looks_like_person_name(text: str) -> bool:
    parts = [p for p in re.split(r"\s+", text.strip()) if p]
    if not (1 <= len(parts) <= 3):
        return False
    cap_count = 0
    for p in parts:
        if len(p) == 1 and p.isupper():
            cap_count += 1
        elif re.match(r"^[A-Z]\.$", p):
            cap_count += 1
        elif p[0].isupper():
            cap_count += 1
    return cap_count == len(parts) and not contains_company_keyword(text) and not contains_university_keyword(text)

def split_into_segments(text: str):
    for sep in SEGMENT_SEPARATORS:
        parts = re.split(sep, text)
        if len(parts) > 1:
            return [normalize(p) for p in parts if p and p.strip()]
    return [normalize(text)]

def split_camel_case(token: str):
    parts = re.findall(r'[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+', token)
    if not parts:
        parts = re.split(r'[^A-Za-z]+', token)
    return [p for p in parts if p]

def is_compound_verb_noun_company(text: str) -> bool:
    t_raw = text.strip()
    t = re.sub(r'[^A-Za-z0-9]', '', t_raw).lower()
    if not t:
        return False
    if t in COMPANY_WHITELIST:
        return True
    if len(t) < MIN_SINGLE_TOKEN_COMPANY_LEN:
        return False
    camel_parts = split_camel_case(text)
    if len(camel_parts) >= 2:
        first = camel_parts[0].lower()
        if first in VERB_ROOTS:
            return True
        for p in camel_parts:
            if p.lower() in VERB_ROOTS:
                return True
    for vr in VERB_ROOTS:
        if t.startswith(vr) and 1 <= len(t) - len(vr) <= 8:
            remainder = t[len(vr):]
            if not remainder.isdigit():
                return True
    for vr in VERB_ROOTS:
        if vr in t and 1 <= len(t) - len(vr) <= 10:
            return True
    return False

def detect_skill_or_jobrole(text: str, doc=None) -> bool:
    t = text.lower()
    for kw in JOBROLE_KEYWORDS:
        if kw in t:
            return True
    if doc is None:
        doc = nlp(text)
    for chunk in doc.noun_chunks:
        chunk_text = chunk.text.lower()
        for token in chunk_text.split():
            if token in JOBROLE_TOKENS:
                return True
    for token in doc:
        if token.text.lower() in JOBROLE_TOKENS:
            return True
    return False

# ---------- Confidence scoring ----------
def score_company_candidate(text: str, ner_org: bool, contains_kw: bool, is_compound: bool) -> float:
    """
    Weighted scoring:
      - ner_org: 0.5
      - contains_kw: 0.25
      - is_compound: 0.15
      - multi-word boost: 0.10
    Returns score in [0,1].
    """
    score = 0.0
    if ner_org:
        score += 0.5
    if contains_kw:
        score += 0.25
    if is_compound:
        score += 0.15
    if len(text.split()) >= 2:
        score += 0.10
    return min(score, 1.0)

# ---------- Classification logic ----------
def classify_segment(segment: str, categories: dict, debug_counters: dict, low_confidence_rows: list):
    text = segment.strip()
    if not text:
        return

    # quick filters
    if is_email(text):
        categories["discarded"].append(text)
        return
    if is_url(text):
        if "linkedin" in text.lower():
            categories["linkedin_url"].append(text)
        else:
            categories["discarded"].append(text)
        return

    doc = nlp(text)

    # PERSON detection
    person_ents = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
    if person_ents:
        if any(normalize(text) == normalize(p) for p in person_ents) or looks_like_person_name(text):
            categories["person"].append(text)
            if debug_counters["person"] < DEBUG_PRINTS:
                print(f"[person] {text}")
                debug_counters["person"] += 1
            return

    # SKILL / JOBROLE (priority)
    if detect_skill_or_jobrole(text, doc=doc):
        categories["skill_jobrole"].append(text)
        if debug_counters["skill_jobrole"] < DEBUG_PRINTS:
            print(f"[skill_jobrole] {text}")
            debug_counters["skill_jobrole"] += 1
        return

    # UNIVERSITY / COLLEGE
    if contains_university_keyword(text) or any(ent.label_ in ("ORG", "FAC") and contains_university_keyword(ent.text) for ent in doc.ents):
        categories["university_college"].append(text)
        if debug_counters["university_college"] < DEBUG_PRINTS:
            print(f"[university_college] {text}")
            debug_counters["university_college"] += 1
        return

    # LOCATION
    loc_ents = [ent.text for ent in doc.ents if ent.label_ in ("GPE", "LOC")]
    if loc_ents:
        filtered = [l for l in loc_ents if not (len(l.split()) == 1 and l[0].isupper())]
        if filtered:
            categories["location"].append(text)
            if debug_counters["location"] < DEBUG_PRINTS:
                print(f"[location] {text}")
                debug_counters["location"] += 1
            return

    # ORG / COMPANY via NER
    org_ents = [ent.text for ent in doc.ents if ent.label_ == "ORG"]
    ner_org = bool(org_ents)
    candidate = None
    if org_ents:
        candidate = max(org_ents, key=lambda s: len(s.split()))
    # Evaluate company signals
    contains_kw = contains_company_keyword(text) or (candidate and contains_company_keyword(candidate))
    is_compound = is_compound_verb_noun_company(text) or (candidate and is_compound_verb_noun_company(candidate))
    # Score
    score = score_company_candidate(text if candidate is None else candidate, ner_org, contains_kw, is_compound)

    # Decision rules using ensemble + thresholds
    if score >= CONF_ACCEPT:
        # Accept as company (prefer candidate if available)
        chosen = candidate if candidate else text
        # avoid misclassifying universities
        if not contains_university_keyword(chosen):
            categories["company"].append(chosen)
            if debug_counters["company"] < DEBUG_PRINTS:
                print(f"[company] {chosen}  (score={score:.2f})")
                debug_counters["company"] += 1
            return
    elif score >= CONF_REVIEW:
        # Low/medium confidence -> add to review queue for verification
        chosen = candidate if candidate else text
        categories["company"].append(chosen)
        low_confidence_rows.append({
            "text": text,
            "candidate": chosen,
            "ner_org": ner_org,
            "contains_kw": contains_kw,
            "is_compound": is_compound,
            "score": round(score, 3),
            "reason": "low_confidence"
        })
        if debug_counters["company"] < DEBUG_PRINTS:
            print(f"[company:REVIEW] {chosen}  (score={score:.2f})")
            debug_counters["company"] += 1
        return
    else:
        # Not a confident company via ensemble; try other heuristics
        if candidate:
            # try verb+noun heuristic for short ORG candidate
            cand_clean = re.sub(r'[^A-Za-z0-9]', '', candidate).strip()
            if is_compound_verb_noun_company(candidate) or cand_clean.lower() in COMPANY_WHITELIST:
                categories["company"].append(candidate)
                if debug_counters["company"] < DEBUG_PRINTS:
                    print(f"[company] {candidate}  (verb+noun fallback)")
                    debug_counters["company"] += 1
                return
            # else treat candidate as discarded noise
            categories["discarded"].append(candidate)
            if debug_counters["discarded"] < DEBUG_PRINTS:
                print(f"[discarded] {candidate}  (short/likely noise)")
                debug_counters["discarded"] += 1
            return

    # noun-chunk company keyword match
    noun_chunks = [chunk.text for chunk in doc.noun_chunks]
    matched_company = next((nc for nc in noun_chunks if contains_company_keyword(nc)), None)
    if matched_company:
        categories["company"].append(matched_company)
        if debug_counters["company"] < DEBUG_PRINTS:
            print(f"[company] {matched_company}  (noun-chunk)")
            debug_counters["company"] += 1
        return

    # single-token verb+noun style
    if " " not in text and is_compound_verb_noun_company(text):
        categories["company"].append(text)
        if debug_counters["company"] < DEBUG_PRINTS:
            print(f"[company] {text}  (single-token heuristic)")
            debug_counters["company"] += 1
        return

    # fallback role tokens
    if any(tok.text.lower() in JOBROLE_TOKENS for tok in doc):
        categories["skill_jobrole"].append(text)
        if debug_counters["skill_jobrole"] < DEBUG_PRINTS:
            print(f"[skill_jobrole] {text}  (fallback token)")
            debug_counters["skill_jobrole"] += 1
        return

    # otherwise discard
    categories["discarded"].append(text)
    if debug_counters["discarded"] < DEBUG_PRINTS:
        print(f"[discarded] {text}  (no match)")
        debug_counters["discarded"] += 1
    return

# ---------- Main pipeline ----------
def classify_from_excel(file_path: str):
    try:
        df = pd.read_excel(file_path)
    except Exception as e:
        print("Error reading Excel file:", e)
        return {}

    total_rows = df.shape[0]
    print(f"Data loaded: {df.shape}  (rows x cols). Starting classification at {datetime.now().isoformat()}")

    categories = defaultdict(list)
    debug_counters = defaultdict(int)
    low_confidence_rows = []

    processed = 0
    for idx, row in df.iterrows():
        if MAX_ROWS and processed >= MAX_ROWS:
            break
        for col in df.columns:
            raw_val = row[col]
            if pd.isna(raw_val):
                continue
            raw_text = str(raw_val).strip()
            if not raw_text:
                continue

            segments = split_into_segments(raw_text)
            if len(segments) > 1:
                for seg in segments:
                    classify_segment(seg, categories, debug_counters, low_confidence_rows)
            else:
                classify_segment(segments[0], categories, debug_counters, low_confidence_rows)

        processed += 1
        if processed % STATUS_EVERY == 0:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Processed {processed}/{total_rows} rows; "
                  f"counts -> company:{len(categories['company'])} location:{len(categories['location'])} "
                  f"person:{len(categories['person'])} skill:{len(categories['skill_jobrole'])} discarded:{len(categories['discarded'])}",
                  flush=True)

    # Deduplicate and normalize outputs
    result = {}
    for cat, items in categories.items():
        normalized = {normalize(i) for i in items if i and str(i).strip()}
        result[cat] = sorted(normalized)

    # Print summary (limited)
    print("\n--- Summary ---")
    for cat in ["company", "location", "person", "linkedin_url", "university_college", "skill_jobrole", "discarded"]:
        items = result.get(cat, [])
        print(f"\n{cat} ({len(items)}):")
        for it in items[:200]:
            print(" -", it)

    # Save outputs to CSV
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        for cat, items in result.items():
            out_path = os.path.join(OUTPUT_DIR, f"{cat}.csv")
            pd.DataFrame(sorted(items), columns=[cat]).to_csv(out_path, index=False)
        # low-confidence review queue
        review_path = os.path.join(OUTPUT_DIR, "company_low_confidence_review.csv")
        if low_confidence_rows:
            keys = ["text", "candidate", "ner_org", "contains_kw", "is_compound", "score", "reason"]
            with open(review_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                for r in low_confidence_rows:
                    writer.writerow(r)
        else:
            # create empty file to indicate none
            pd.DataFrame([], columns=["text", "candidate", "ner_org", "contains_kw", "is_compound", "score", "reason"]).to_csv(review_path, index=False)
        print(f"\nOutputs written to CSV files in: {OUTPUT_DIR}")
    except Exception as e:
        print("Warning: failed to write CSV outputs:", e)

    print(f"Finished classification at {datetime.now().isoformat()}")
    return result

if __name__ == "__main__":
    classify_from_excel(FILE_PATH)
