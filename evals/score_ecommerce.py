"""Gold answers for the synthetic ecommerce questions. Run as a script."""
import pandas as pd
from pathlib import Path

p = Path(r"C:\Users\Gaurav Sethi\Downloads\text_to_sql_synthetic_data")
c = pd.read_csv(p / "customers.csv")
o = pd.read_csv(p / "orders.csv", parse_dates=["order_date"])
i = pd.read_csv(p / "order_items.csv")
pay = pd.read_csv(p / "payments.csv")
pr = pd.read_csv(p / "products.csv")
items = i.merge(o, on="order_id").merge(pr, on="product_id", suffixes=("", "_catalog"))
items["gmv"] = items["quantity"] * items["unit_price"]
deliv = items[items["order_status"] == "Delivered"].copy()

print("rows", len(c), len(o), len(i), len(pay), len(pr))
print("Q1\n", c.loc[c.region == "North", ["customer_name", "city"]].to_string(index=False))
print("Q2", o.loc[o.order_date.between("2026-03-01", "2026-03-31"), "order_id"].tolist())
print("Q3\n", pr.sort_values(["unit_price", "product_name"], ascending=[False, True]).head(5)[["product_name", "unit_price"]].to_string(index=False))
print("Q4", o.order_status.value_counts().to_dict())
print("Q5 rows", len(o))
print("Q6\n", deliv.groupby("category").gmv.sum().sort_values(ascending=False).to_string())
spend = deliv.groupby("customer_id").gmv.sum().reset_index().merge(c, on="customer_id")
print("Q7\n", spend.sort_values("gmv", ascending=False).head(5)[["customer_name", "gmv"]].to_string(index=False))
print("Q8", o.sales_channel.value_counts().to_dict())
multi = o.groupby("customer_id").size()
print("Q9", c.loc[c.customer_id.isin(multi[multi > 1].index), "customer_name"].tolist())
monthly = deliv[(deliv.order_date >= "2026-01-01") & (deliv.order_date <= "2026-05-31")]
print("Q10\n", monthly.groupby(monthly.order_date.dt.to_period("M")).gmv.sum().to_string())
cat_month = monthly.groupby([monthly.order_date.dt.to_period("M"), "category"]).gmv.sum().reset_index(name="gmv")
print("Q11")
for month, g in cat_month.groupby("order_date"):
    top = g.sort_values("gmv", ascending=False).iloc[0]
    print(month, top.category, top.gmv)
reg = spend
print("Q12")
for region, g in reg.groupby("region"):
    print(region)
    print(g.sort_values("gmv", ascending=False).head(3)[["customer_name", "gmv"]].to_string(index=False))
dord = o[o.order_status == "Delivered"]
per_order = deliv.groupby("order_id").gmv.sum()
aov_src = dord.join(per_order.rename("gmv"), on="order_id")
print("Q13")
for channel, g in aov_src.groupby("sales_channel"):
    print(channel, round(g.gmv.sum() / len(g), 2), "n", len(g))
paid_orders = set(pay.loc[pay.payment_status == "Paid", "order_id"])
never = []
for cid, g in o.groupby("customer_id"):
    if set(g.order_id).isdisjoint(paid_orders):
        never.append(int(cid))
print("Q14", c.loc[c.customer_id.isin(never), "customer_name"].tolist())
print("Q15\n", spend.loc[spend.gmv > 5000, ["customer_name", "gmv"]].sort_values("gmv", ascending=False).to_string(index=False))
march = items[items.order_date.between("2026-03-01", "2026-03-31")]
print("Q16 all", march.gmv.sum(), "delivered", march.loc[march.order_status == "Delivered", "gmv"].sum(), "paid", pay.loc[(pay.payment_status == "Paid") & (pay.order_id.isin(march.order_id)), "amount"].sum())
print("Q17 net", items.loc[~items.order_status.isin(["Cancelled", "Returned"]), "gmv"].sum(), "delivered", deliv.gmv.sum())
print("Q18\n", pay.loc[pay.payment_status == "Paid"].groupby("payment_method").amount.sum().sort_values(ascending=False).to_string())
print("Q19", round((o.order_status == "Cancelled").sum() / len(o), 4), (o.order_status == "Cancelled").sum(), len(o))
cs = deliv.groupby("customer_id").gmv.sum().sort_values(ascending=False)
total = cs.sum()
running = 0
print("Q20 total", total)
for cid, value in cs.items():
    running += value
    name = c.loc[c.customer_id == cid, "customer_name"].iloc[0]
    print(name, value, round(running / total, 3))
    if running / total >= 0.20:
        break
