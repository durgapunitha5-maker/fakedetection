import pandas as pd

excel_path = "data/text/raw/bharatfakenewskosh.xlsx"
csv_path = "data/text/raw/fake_news_dataset.csv"

df = pd.read_excel(excel_path)

print("Available columns:", df.columns.tolist())

# Example: if the column that marks fake/real is 'Label'
# Adjust this line to your actual column name
df = df.rename(columns={"Eng_Trans_News_Body": "text", "Label": "label"})

# Convert textual labels into binary 0/1
df["label"] = df["label"].astype(str).str.lower().map(
    lambda x: 1 if "fake" in x or "false" in x else 0
)

# Drop empty rows
df = df.dropna(subset=["text", "label"])
print("Label counts:\n", df["label"].value_counts())

df[["text", "label"]].to_csv(csv_path, index=False)
print(f"✅ Saved cleaned CSV to {csv_path}")
