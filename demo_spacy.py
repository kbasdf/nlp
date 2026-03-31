import spacy

nlp = spacy.load("en_core_web_sm")

MODAL_LEMMA_SET = {
    "can", "could", "may", "might", "must", "shall", "should", "will", "would", "ought", "need", "dare"
}

def all_splits(word):
    """All two-part splits (left,right) for a word."""
    return [(word[:i], word[i:]) for i in range(1, len(word))]

def classify(part):
    """Return POS tag for a substring if spaCy recognizes it as a single token, else 'UNKNOWN'."""
    doc = nlp(part)
    if len(doc) == 1:
        return doc[0].pos_
    return "UNKNOWN"

def is_common_word(token):
    """
    Heuristic: treat token as common if:
      - token.is_stop (function words), OR
      - spaCy knows the token (not OOV) -> common English word
    This ensures 'home', 'working', 'from', etc. are treated as common and skipped.
    """
    if token.is_stop:
        return True
    lex = nlp.vocab[token.lower_]
    if not lex.is_oov:
        return True
    return False

def evaluate_token(token_text):
    """Try two-part splits for a single OOV token and return the first valid ORG candidate (or None)."""
    word = token_text.strip()
    if len(word) < 2:
        return None

    # Generate splits but skip any split that produces a single-letter part
    for left, right in all_splits(word):
        if len(left) < 2 or len(right) < 2:
            continue
        left_pos = classify(left)
        right_pos = classify(right)
        # Accept if left is NOUN/PROPN/VERB and right is NOUN/PROPN/VERB or UNKNOWN
        if left_pos in ("NOUN", "PROPN", "VERB") and (
            right_pos in ("NOUN", "PROPN", "VERB") or right_pos == "UNKNOWN"
        ):
            return f"{word} → {left}+{right} ({left_pos}+{right_pos}) → ORG candidate"

    return None

def token_is_modal(token):
    """
    Detect modal auxiliaries. Use token.tag_ when available (MD) or lemma/lowercase membership.
    """
    if token.tag_ == "MD":
        return True
    if token.lemma_.lower() in MODAL_LEMMA_SET:
        return True
    if token.lower_ in MODAL_LEMMA_SET:
        return True
    return False

def is_sentence_complete(doc):
    """
    Determine whether a doc (spaCy Doc) is a 'complete sentence' per your rule:
    - contains at least one VERB or AUX
    - and contains at least one NOUN or PROPN or PRON
    """
    has_verb = any(tok.pos_ in ("VERB", "AUX") for tok in doc)
    has_noun_or_pron = any(tok.pos_ in ("NOUN", "PROPN", "PRON") for tok in doc)
    return has_verb and has_noun_or_pron

def analyze_text(text):
    doc = nlp(text)

    # POS counts
    counts = {
        "tokens_alpha": len([t for t in doc if t.is_alpha]),
        "nouns": sum(1 for t in doc if t.pos_ in ("NOUN", "PROPN")),
        "adjectives": sum(1 for t in doc if t.pos_ == "ADJ"),
        "verbs": sum(1 for t in doc if t.pos_ == "VERB"),
        "auxiliaries": sum(1 for t in doc if t.pos_ == "AUX"),
        "modals": sum(1 for t in doc if token_is_modal(t)),
        "prepositions_adpositions": sum(1 for t in doc if t.pos_ == "ADP"),
        "postpositions": 0,  # English uses ADP for prepositions/postpositions; postpositions are rare
        "pronouns": sum(1 for t in doc if t.pos_ == "PRON"),
    }

    # Sentence completeness
    sentence_flag = is_sentence_complete(doc)

    # ORG detection (existing logic)
    orgs = [ent.text for ent in doc.ents if ent.label_ == "ORG"]
    org_result = None
    if orgs:
        org_result = f"recognized ORG: {orgs}"
    else:
        # If sentence-like (contains verb/AUX or adposition), inspect tokens individually but skip common words
        if len(doc) > 1 and any(tok.pos_ in ("VERB", "AUX", "ADP") for tok in doc):
            token_results = []
            for tok in doc:
                if not tok.is_alpha:
                    token_results.append((tok.text, "non-alpha, skipped"))
                    continue
                if is_common_word(tok):
                    token_results.append((tok.text, "common word (skip)"))
                    continue
                # token is OOV (not common) — evaluate splits
                split_res = evaluate_token(tok.text)
                token_results.append((tok.text, split_res or "no valid split"))
            org_result = token_results
        else:
            # Single-token path or multi-token without verb/AUX/adp: evaluate each alpha token that is OOV
            token_results = []
            for tok in doc:
                if not tok.is_alpha:
                    token_results.append((tok.text, "non-alpha, skipped"))
                    continue
                if is_common_word(tok):
                    token_results.append((tok.text, "common word (skip)"))
                    continue
                split_res = evaluate_token(tok.text)
                token_results.append((tok.text, split_res or "no valid split"))
            org_result = token_results

    return {
        "text": text,
        "is_sentence": sentence_flag,
        "counts": counts,
        "org_detection": org_result
    }

def pretty_print(result):
    print(f"Text: {result['text']}")
    print(f"  **Is sentence**: {result['is_sentence']}")
    c = result['counts']
    print(
        f"  **Counts**: tokens_alpha={c['tokens_alpha']}; nouns={c['nouns']}; adjectives={c['adjectives']}; "
        f"verbs={c['verbs']}; auxiliaries={c['auxiliaries']}; modals={c['modals']}; "
        f"prepositions/adpositions={c['prepositions_adpositions']}; postpositions={c['postpositions']}; pronouns={c['pronouns']}"
    )
    print("  **ORG detection**:")
    org = result['org_detection']
    if isinstance(org, str):
        print(f"    {org}")
    else:
        for item in org:
            print(f"    {item[0]} -> {item[1]}")
    print()

# Demo inputs
texts = [
    "herbey","i work from home", "i work from american express", "i work at paytm", "paypal",
    "homeplus", "homesaaz", "work from home", "I am working", "american express",
    "teleperformance", "work paytm", "i work at home","i work at hersheys"
]

for t in texts:
    res = analyze_text(t)
    pretty_print(res)
