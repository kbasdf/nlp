import spacy
nlp = spacy.load("en_core_web_sm")
doc = nlp("Microsoft Corporation is a company.")
for token in doc:
    print(token.text, token.pos_)
