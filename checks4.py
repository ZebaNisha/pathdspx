import pandas as pd, shutil
k = ["config", "protocol", "fold", "seed"]

# 1. authors file
a = pd.read_csv("results/runs_authors.csv")
print("authors rows:", len(a), "dups:", int(a.duplicated(k).sum()))
print(a.groupby("protocol").size().to_dict())
a.drop_duplicates(k, keep="first").to_csv("results/runs_authors.csv", index=False)

# 2. matched file: local + Colab ablation
shutil.copy("results/runs_matched.csv", "results/runs_matched_local_backup.csv")
m = pd.concat([pd.read_csv("results/runs_matched.csv"),
               pd.read_csv("results/runs_matched_colab.csv")], ignore_index=True)
print("matched rows before:", len(m), "dups:", int(m.duplicated(k).sum()))
m = m.drop_duplicates(k, keep="first")
m.to_csv("results/runs_matched.csv", index=False)

print("NaN metrics:", int(m[["rmse", "mae", "pearson"]].isna().sum().sum()))
print(m.groupby(["config", "protocol"]).size().unstack(fill_value=0))