import pandas as pd
import os

# Input Excel file
input_file = "data/text/raw/bharatfakenewskosh.xlsx"
output_file = "data/text/raw/fake_news_dataset.csv"

# Load Excel file
df = pd.read_excel(input_file)

# Keep only English text and label columns
if 'Eng_Trans_News_Body' in df.columns and 'Label' in df.columns:
    df_clean = df[['Eng_Trans_News_Body', 'Label']].dropna()
    df_clean.columns = ['text', 'label']
else:
    raise KeyError("Expected columns 'Eng_Trans_News_Body' and 'Label' not found in Excel file")

# Save to CSV
os.makedirs(os.path.dirname(output_file), exist_ok=True)
df_clean.to_csv(output_file, index=False)

print(f"✅ Converted to CSV successfully! Saved as: {output_file}")
print(f"✅ Total rows: {len(df_clean)}")
print(df_clean.head())
