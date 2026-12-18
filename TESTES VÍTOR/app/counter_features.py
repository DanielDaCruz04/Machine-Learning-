"""Features that can be computed at the counter: the customer's record, the list of past purchases and today's receipt."""
import numpy as np
import pandas as pd

# Commercial regions with at least 1% of the training purchases (checked in NB4).
# Any other region counts as "Other", like in the final model.
COMMON_REGIONS = ["RG17", "RG23", "RG18", "RG24", "RG29", "RG27", "RG31", "RG28", "RG9", "RG19", "RG34"]


def region_code(region):
    """'Region RG23: We Will See Later' -> 'RG23' (empty text if the region is unknown)."""
    if pd.isna(region) or region == "":
        return ""
    return region.split(":")[0].replace("Region ", "")


def counter_features(history, purchase_date, total, line_discount, n_items, region, has_island, since_year):
    """history: past purchases of this customer (columns purchase_date, total). An empty history means a new customer.
    region, has_island, since_year: from the customer's record (asked at the counter for a new customer)."""
    history = history[history["purchase_date"] < purchase_date].sort_values("purchase_date")
    days_ago = (purchase_date - history["purchase_date"]).dt.days
    code = region_code(region)
    month = purchase_date.month
    row = {
        "is_first_purchase": int(len(history) == 0),
        "purchases_before": len(history),
        "purchases_365d": int((days_ago <= 365).sum()),
        "purchases_90d": int((days_ago <= 90).sum()),
        "log_spend_365d": np.log1p(history.loc[days_ago <= 365, "total"].sum()),
        "log_total": np.log1p(total),
        "discount_pct": line_discount / (total + line_discount) if total + line_discount > 0 else 0,
        "log_items": np.log1p(n_items),
        # Customer record
        "has_island": int(has_island),
        "region_RG23": int(code == "RG23"),
        "region_RG24": int(code == "RG24"),
        "region_other": int(code != "" and code not in COMMON_REGIONS),
        "customer_since_year": since_year,
        # Month of the purchase, in the same 4-month cycle as the final model
        "month_jan_may_sep": int(month in [1, 5, 9]),
        "month_feb_jun_oct": int(month in [2, 6, 10]),
    }
    if len(history) > 0:
        row["log_days_since_previous"] = np.log1p(days_ago.iloc[-1])
        row["log_tenure_days"] = np.log1p(days_ago.iloc[0])
        row["log_mean_value"] = np.log1p(history["total"].mean())
        row["log_max_value"] = np.log1p(history["total"].max())
        gaps = history["purchase_date"].diff().dt.days.dropna()
        row["log_mean_gap"] = np.log1p(gaps.mean()) if len(gaps) > 0 else np.nan
        row["log_std_gap"] = np.log1p(gaps.std()) if len(gaps) > 1 else np.nan
        # Share of the earlier purchases followed by another purchase within 90 days.
        # Only purchases older than 90 days count: for newer ones the answer is not known yet.
        dates = history["purchase_date"].tolist() + [purchase_date]
        followed = [(dates[i + 1] - dates[i]).days <= 90 for i in range(len(history))]
        old_enough = (days_ago > 90).tolist()
        known = [f for f, o in zip(followed, old_enough) if o]
        row["past_repeat_share"] = np.mean(known) if len(known) > 0 else np.nan
    else:
        for c in ["log_days_since_previous", "log_tenure_days", "log_mean_value", "log_max_value",
                  "log_mean_gap", "log_std_gap", "past_repeat_share"]:
            row[c] = np.nan
    return row


def customer_segment(row):
    """Type of customer, used to show how reliable the prediction is."""
    if row["is_first_purchase"] == 1:
        return "First purchase"
    if row["purchases_365d"] == 0:
        return "0 in last year"
    if row["purchases_365d"] <= 3:
        return "1-3 in last year"
    return "4+ in last year"
