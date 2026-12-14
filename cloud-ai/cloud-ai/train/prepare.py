import pandas as pd

data = pd.read_csv("data/sentiment.tsv", sep="\t", header=None, names=["label", "text"])
data = data.dropna().drop_duplicates()
data = data[data["label"].isin(["pos", "neg"])]
data.to_csv("data/clean.tsv", sep="\t", header=False, index=False)
print(f"{len(data)} rows after cleaning")