import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "docs/feature_importance.csv"
)

top15 = df.head(15)

plt.figure(figsize=(10,6))

plt.barh(
    top15["Feature"],
    top15["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Feature")

plt.title(
    "Top 15 Feature Importance"
)

plt.tight_layout()

plt.savefig(
    "docs/feature_importance.png"
)

plt.show()

print(
    "Chart saved to docs/feature_importance.png"
)