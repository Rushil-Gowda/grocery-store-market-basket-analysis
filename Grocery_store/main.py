import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules



df = pd.read_csv("data/Groceries data.csv")



transactions_df = (
    df.groupby(["Member_number", "Date"])["itemDescription"]
    .apply(list)
    .reset_index()
)

transactions = transactions_df["itemDescription"].tolist()


all_items = [item for basket in transactions for item in basket]
item_counts = pd.Series(all_items).value_counts()

plt.figure(figsize=(10,6))
item_counts.head(10).plot(kind="bar")
plt.title("Top 10 Most Frequently Sold Items")
plt.xlabel("Item")
plt.ylabel("Frequency")
plt.savefig("outputs/top_10_items.svg")  # SVG FIX
plt.close()

print("\nMost Frequently Sold Items:")
print(item_counts.head(10))


te = TransactionEncoder()
te_array = te.fit(transactions).transform(transactions)

basket_df = pd.DataFrame(te_array, columns=te.columns_)


frequent_itemsets = apriori(
    basket_df,
    min_support=0.001,   
    use_colnames=True
)

rules = association_rules(
    frequent_itemsets,
    metric="confidence",
    min_threshold=0.1    
)


rules = rules.sort_values(by="lift", ascending=False)

print("\nTop Association Rules:")
print(rules[["antecedents", "consequents", "support", "confidence", "lift"]].head(10))


if not rules.empty:
    rules["antecedents"] = rules["antecedents"].apply(lambda x: ", ".join(x))
    rules["consequents"] = rules["consequents"].apply(lambda x: ", ".join(x))

    heatmap_data = rules.pivot_table(
        index="antecedents",
        columns="consequents",
        values="lift",
        fill_value=0
    )

    plt.figure(figsize=(12,8))
    sns.heatmap(heatmap_data, cmap="coolwarm")
    plt.title("Item Association Heatmap (Lift)")
    plt.savefig("outputs/association_heatmap.svg")
    plt.close()
else:
    print("\nNo strong association rules found for the given thresholds.")

