import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# make folder for graphs
if not os.path.exists('figures'):
    os.makedirs('figures')

sns.set_theme(style="whitegrid")

# data urls
b_url = "https://data.insideairbnb.com/united-states/ma/boston/2026-09-19/data/listings.csv.gz"
d_url = 'https://data.insideairbnb.com/united-states/co/denver/2026-09-25/data/listings.csv.gz'

boston_file = "data/boston_listings.csv.gz"
denver_file = "data/denver_listings.csv.gz"

if os.path.exists(boston_file):
    print("loading boston data")
    b = pd.read_csv(boston_file)
else:
    print("downloading boston data")
    b = pd.read_csv(b_url)
    os.makedirs("data", exist_ok=True)
    b.to_csv(boston_file, compression="gzip", index=False)

if os.path.exists(denver_file):
    print("loading denver data")
    d = pd.read_csv(denver_file)
else:
    print("downloading denver data")
    d = pd.read_csv(d_url)
    os.makedirs("data", exist_ok=True)
    d.to_csv(denver_file, compression='gzip', index=False)

print("boston raw rows:", len(b))
print("denver raw rows: " + str(len(d)))

# clean boston
b_clean = b.copy()
b_clean["price"] = b_clean["price"].replace(r"[\$,]", "", regex=True).astype(float)
b_clean = b_clean.dropna(subset=["price"])
b_clean = b_clean[(b_clean["price"] > 0) & (b_clean["price"] <= 1500)]
b_clean = b_clean[["price", "accommodates", "bedrooms", "beds", "number_of_reviews", "room_type"]].copy()

# clean denver (same thing)
d_clean = d.copy()
d_clean['price'] = d_clean['price'].replace(r'[\$,]', '', regex=True).astype(float)
d_clean = d_clean.dropna(subset=['price'])
d_clean = d_clean[(d_clean['price'] > 0) & (d_clean['price'] <= 1500)]
d_clean = d_clean[['price', 'accommodates', 'bedrooms', 'beds', 'number_of_reviews', 'room_type']].copy()

print(f"boston clean rows: {len(b_clean)} (removed {len(b) - len(b_clean)})")
print(f"denver clean rows: {len(d_clean)} (removed {len(d) - len(d_clean)})")

# medians
bMed = b_clean["price"].median()
dMed = d_clean['price'].median()
diff = bMed - dMed
pct = (diff / dMed) * 100

print(f"\nboston median price: ${bMed:.2f}")
print(f"denver median price: ${dMed:.2f}")
print(f"difference: ${diff:.2f} ({pct:.1f}% higher in boston)")

# graph 1
plt.figure(figsize=(7, 5))
bp = plt.boxplot([b_clean["price"], d_clean["price"]], tick_labels=["Boston", "Denver"], showfliers=False, patch_artist=True, medianprops=dict(color="purple", linewidth=1.5))
bp["boxes"][0].set_facecolor("plum")
bp["boxes"][1].set_facecolor("lightpink")
plt.title("Airbnb Nightly Prices: Boston vs. Denver", fontsize=13)
plt.xlabel("City", fontsize=11)
plt.ylabel("Nightly Price ($)", fontsize=11)
plt.text(1, bMed + 10, f"median: ${bMed:.2f}", ha="center", fontsize=9, fontweight="bold")
plt.text(2, dMed + 10, f"median: ${dMed:.2f}", ha="center", fontsize=9, fontweight="bold")
plt.tight_layout()
plt.savefig("figures/graph1.png", dpi=150)
plt.show(block=False)
plt.pause(0.5)

# room types
b_room = b_clean.groupby("room_type")["price"].median()
d_room = d_clean.groupby('room_type')['price'].median()
room_df = pd.DataFrame({"Boston": b_room, "Denver": d_room}).dropna()

print("\nmedian price by room type:")
print(room_df)
entire_diff = b_room["Entire home/apt"] - d_room["Entire home/apt"]
print(f"entire home difference: ${entire_diff:.2f}")

# graph 2
ax2 = room_df.plot(kind="bar", figsize=(9, 5), color=["plum", "lightpink"], width=0.65)
plt.title("Median Airbnb Price by Room Type: Boston vs. Denver", fontsize=13)
plt.xlabel("Room Type", fontsize=11)
plt.ylabel("Median Price ($)", fontsize=11)
plt.xticks(rotation=0)
plt.legend(title="City")
plt.ylim(0, 520)
for c in ax2.containers:
    ax2.bar_label(c, fmt="$%.2f", padding=3, fontsize=9)
plt.tight_layout()
plt.savefig("figures/graph2.png", dpi=150)
plt.show(block=False)
plt.pause(0.5)

# models
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --- boston ---
X = b_clean.drop("price", axis=1)
y = b_clean["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# fill missing
m1 = X_train["bedrooms"].median()
X_train["bedrooms"] = X_train["bedrooms"].fillna(m1)
X_test["bedrooms"] = X_test["bedrooms"].fillna(m1)
m2 = X_train["beds"].median()
X_train["beds"] = X_train["beds"].fillna(m2)
X_test["beds"] = X_test["beds"].fillna(m2)

X_train = pd.get_dummies(X_train, columns=["room_type"], drop_first=True)
X_test = pd.get_dummies(X_test, columns=["room_type"], drop_first=True)
X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

lr = LinearRegression()
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)

b_mae_lr = mean_absolute_error(y_test, pred_lr)
b_rmse_lr = np.sqrt(mean_squared_error(y_test, pred_lr))
b_r2_lr = r2_score(y_test, pred_lr)

b_mae_rf = mean_absolute_error(y_test, pred_rf)
b_rmse_rf = mean_squared_error(y_test, pred_rf) ** 0.5
b_r2_rf = r2_score(y_test, pred_rf)

print("\n--- Boston Results ---")
print(f"linear regression -> MAE: ${b_mae_lr:.2f}, RMSE: ${b_rmse_lr:.2f}, R2: {b_r2_lr:.3f}")
print(f"random forest     -> MAE: ${b_mae_rf:.2f}, RMSE: ${b_rmse_rf:.2f}, R2: {b_r2_rf:.3f}")

imp_b = pd.Series(rf.feature_importances_, index=X_train.columns)
b_imp = {
    "accommodates": imp_b["accommodates"],
    "number_of_reviews": imp_b["number_of_reviews"],
    "beds": imp_b["beds"],
    "bedrooms": imp_b["bedrooms"],
    "room_type": imp_b.filter(like="room_type").sum()
}

# --- denver ---
X2 = d_clean.drop('price', axis=1)
y2 = d_clean['price']
X_train2, X_test2, y_train2, y_test2 = train_test_split(X2, y2, test_size=0.2, random_state=42)

med_bed = X_train2['bedrooms'].median()
X_train2['bedrooms'] = X_train2['bedrooms'].fillna(med_bed)
X_test2['bedrooms'] = X_test2['bedrooms'].fillna(med_bed)
med_beds = X_train2['beds'].median()
X_train2['beds'] = X_train2['beds'].fillna(med_beds)
X_test2['beds'] = X_test2['beds'].fillna(med_beds)

X_train2 = pd.get_dummies(X_train2, columns=['room_type'], drop_first=True)
X_test2 = pd.get_dummies(X_test2, columns=['room_type'], drop_first=True)
X_train2, X_test2 = X_train2.align(X_test2, join='left', axis=1, fill_value=0)

lr2 = LinearRegression()
lr2.fit(X_train2, y_train2)
pred_lr2 = lr2.predict(X_test2)

rf2 = RandomForestRegressor(n_estimators=100, random_state=42)
rf2.fit(X_train2, y_train2)
pred_rf2 = rf2.predict(X_test2)

d_mae_lr = mean_absolute_error(y_test2, pred_lr2)
d_rmse_lr = np.sqrt(mean_squared_error(y_test2, pred_lr2))
d_r2_lr = r2_score(y_test2, pred_lr2)

d_mae_rf = mean_absolute_error(y_test2, pred_rf2)
d_rmse_rf = np.sqrt(mean_squared_error(y_test2, pred_rf2))
d_r2_rf = r2_score(y_test2, pred_rf2)

print("\n--- Denver Results ---")
print(f"linear regression -> MAE: ${d_mae_lr:.2f}, RMSE: ${d_rmse_lr:.2f}, R2: {d_r2_lr:.3f}")
print(f"random forest     -> MAE: ${d_mae_rf:.2f}, RMSE: ${d_rmse_rf:.2f}, R2: {d_r2_rf:.3f}")

imp_d = pd.Series(rf2.feature_importances_, index=X_train2.columns)
d_imp = {
    "accommodates": imp_d["accommodates"],
    "number_of_reviews": imp_d["number_of_reviews"],
    "beds": imp_d["beds"],
    "bedrooms": imp_d["bedrooms"],
    "room_type": imp_d.filter(like="room_type").sum()
}

# graph 3 heatmap
feat_df = pd.DataFrame({"Boston": b_imp, "Denver": d_imp})
feat_df = feat_df.reindex(["accommodates", "number_of_reviews", "bedrooms", "beds", "room_type"])

plt.figure(figsize=(7, 5))
sns.heatmap(feat_df, annot=True, fmt=".3f", cmap="PuRd", cbar_kws={"label": "Feature Importance"})
plt.title("Random Forest Feature Importance: Boston vs. Denver", fontsize=13)
plt.ylabel("Feature", fontsize=11)
plt.tight_layout()
plt.savefig("figures/graph3.png", dpi=150)
plt.show(block=False)
plt.pause(0.5)

# graph 4 rmse
labels = ["Boston LR", "Boston RF", "Denver LR", "Denver RF"]
vals = [b_rmse_lr, b_rmse_rf, d_rmse_lr, d_rmse_rf]
cols = ["mediumpurple", "thistle", "palevioletred", "lightpink"]

plt.figure(figsize=(8, 5))
bars = plt.bar(labels, vals, color=cols, width=0.55)
plt.title("Model Performance Comparison (Test RMSE)", fontsize=13)
plt.xlabel("City and Model", fontsize=11)
plt.ylabel("RMSE ($)", fontsize=11)
plt.ylim(0, 215)
for bar in bars:
    h = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, h + 3, f"${h:.2f}", ha="center", fontsize=10, fontweight="bold")
plt.tight_layout()
plt.savefig("figures/graph4.png", dpi=150)
plt.show(block=False)
plt.pause(0.5)

print("\nall 4 graphs saved into figures/ successfully!")
