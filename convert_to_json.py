import pandas as pd

df = pd.read_excel(r"C:\Users\HP\Desktop\c programs\nlp\file.xlsx", sheet_name=0)   # sheet_name=0 or name or None for all
df.to_json(r"C:\Users\HP\Desktop\c programs\nlp\output.json", orient="records", force_ascii=False, date_format="iso")
