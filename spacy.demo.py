import spacy

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Example: a comma-separated string
text_list = "working from home, American express, saraswati bpo, inside sales at amex"

# Split into individual texts
items = [t.strip() for t in text_list.split(",")]

# Process each item with spaCy
for item in items:
    doc = nlp(item)
    print(f"\nText: {item}")
    # Show part-of-speech tags
    for token in doc:
        print(f"  {token.text:<15} {token.pos_}")
    # Show named entities
    for ent in doc.ents:
        print(f"  Entity: {ent.text} ({ent.label_})")
