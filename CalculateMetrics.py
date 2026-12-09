import pandas as pd

df = pd.read_csv("outputs/results.csv")
n = len(df)

summary = {
    "photos": n,
    "cards_correct": df["cards_correct"].sum(),
    "card_accuracy": df["cards_correct"].sum() / (5 * n),
    "hand_accuracy": df["hand_correct"].mean(),
    "all_5_accuracy": df["all_5_correct"].mean(),
}
print(pd.Series(summary))

print(df.groupby("method")[["hand_correct", "all_5_correct", "cards_correct"]].mean())
print(df.groupby("true_hand")["hand_correct"].agg(["sum", "count"]))
print(df["wrong_reads"].dropna().str.split().explode().value_counts().head(10))