"""
Repeat purchase app (Group 28, Machine Learning 2026/2027).

The counter: a customer makes a purchase today, the receipt goes into the system and the model predicts,
from the customer's past purchases, whether they will buy again within 90 days.
The model, the purchase history and the customer records were saved in Notebook 4 (counter model).
A customer ID that is not in our records is a new customer: the app asks for the region and island first.
"""
from pathlib import Path

import base64
import io

import joblib
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import pandas as pd
import streamlit as st

from counter_features import counter_features, customer_segment, region_code

THRESHOLD = 0.50
# Coupon policy (Notebook 4, section 7.2): a business rule, not an effect measured by the model
# Three fixed tiers, all above the store's median line discount (13%); the closer to 0.40, the larger the coupon.
# The coupon guarantees a minimum discount: the customer gets the larger of the coupon and the line discount,
# and a coupon that is not needed (line discount larger) is kept for a later purchase.
COUPON_TIERS = [(0.45, 0.25), (0.50, 0.20), (0.55, 0.15)]   # (upper limit of the probability, coupon)
ZONE_LOW, ZONE_HIGH = 0.40, 0.55   # uncertain zone (about half of these purchases return): only here a coupon is given
COUPON_DAYS = 60         # the coupon expires before the 90-day window ends
INACTIVE_COUPON = 0.13   # inactive customers coming back: the store's median line discount, no more than a loyal customer gets

folder = Path(__file__).parent   # the files are next to app.py, wherever the app is started from

st.set_page_config(page_title="Repeat purchase assistant", page_icon="🛒", layout="wide")

# Colours and the look of the receipts
st.markdown("""
<style>
div[data-testid="stFormSubmitButton"] button {
    background-color: #047857; color: white; border: none; font-weight: 600; padding: 0.4em 2.5em;
}
div[data-testid="stFormSubmitButton"] button:hover { background-color: #065f46; color: white; }
div[data-testid="stButton"] button {
    background-color: #047857; color: white; border: none; font-weight: 600; padding: 0.4em 2.5em;
}
div[data-testid="stButton"] button:hover { background-color: #065f46; color: white; }
.receipt {
    background: #fffdf7; color: #222; font-family: "Courier New", monospace;
    padding: 18px 22px; border-radius: 6px; box-shadow: 0 2px 10px rgba(0,0,0,0.18);
    border-top: 6px dotted #ccc; border-bottom: 6px dotted #ccc; max-width: 420px; min-width: 300px;
    height: 250px; box-sizing: border-box; animation: print 1s ease-out both;
}
.receipt .shop { text-align: center; font-weight: bold; font-size: 1.1em; }
.receipt .line { display: flex; justify-content: space-between; }
.receipt hr { border: none; border-top: 1px dashed #999; margin: 8px 0; }
.coupon {
    background: linear-gradient(90deg, #047857, #34d399); color: white; text-align: center;
    padding: 22px; border-radius: 12px; border: 3px dashed white; max-width: 420px;
    font-family: "Courier New", monospace; min-width: 300px;
    height: 250px; box-sizing: border-box; display: flex; flex-direction: column; justify-content: center;
    animation: print 1s ease-out both;
}
/* The receipt and the coupon are printed together; the rest appears when they are done */
@keyframes fadein { from { opacity: 0; } to { opacity: 0.8; } }
div[data-testid="stExpander"] { animation: fadein2 0.4s 1s both; }
@keyframes fadein2 { from { opacity: 0; } to { opacity: 1; } }
@keyframes print { from { clip-path: inset(0 0 100% 0); } to { clip-path: inset(0 0 0 0); } }
.coupon .big { font-size: 2em; font-weight: bold; margin: 6px 0; }
.nocoupon { background: linear-gradient(90deg, #065f46, #6ee7b7); }
.block-container { max-width: 1050px; }
.meta { color: inherit; opacity: 0.8; font-size: 0.95em; margin-top: 20px; margin-bottom: 28px; animation: fadein 0.4s 1s both; max-width: 420px; line-height: 1.6; }
.dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(folder / "counter_model.joblib")


@st.cache_data
def load_data():
    history = pd.read_csv(folder / "history.csv", parse_dates=["purchase_date"])
    reliability = pd.read_csv(folder / "app_reliability.csv", index_col="segment")["AUC"]
    clients = pd.read_csv(folder / "clients.csv", index_col="customer_id")
    return history, reliability, clients


model = load_model()
history, reliability, clients = load_data()

# Why the model is more or less reliable for each type of customer
reliability_reason = {
    "First purchase": "There is no earlier purchase, so the model only sees today's receipt.",
    "0 in last year": "The customer was away for more than a year, so the old history says little about today.",
    "1-3 in last year": "With only a few recent purchases, customers who return and customers who don't look alike.",
    "4+ in last year": "A regular customer: plenty of recent history to learn from.",
}


def decide(segment, probability):
    """Suggested action and coupon for one purchase.
    Coupons go to customers in the uncertain zone (0.40 to 0.55): 25% below 0.45, 20% below 0.50, 15% below 0.55. Inactive customers who come back get the store's median discount (13%).
    This is a business rule, not an effect measured by the model."""
    inactive = segment == "0 in last year"
    if segment == "First purchase":
        return 0.0, False   # no history to judge, and no proof that coupons work
    if inactive:
        return INACTIVE_COUPON, inactive   # coming back after more than a year: encourage the return with the usual discount
    if ZONE_LOW <= probability < ZONE_HIGH:
        for upper, coupon in COUPON_TIERS:
            if probability < upper:
                return coupon, inactive
    return 0.0, inactive


def reliability_label(auc):
    if auc < 0.65:
        return "low"
    if auc < 0.72:
        return "medium"
    return "good"


# Plain names of the model's features, for the explanation
feature_names = {
    "is_first_purchase": "first purchase", "purchases_before": "number of earlier purchases",
    "purchases_365d": "purchases in the last 365 days", "purchases_90d": "purchases in the last 90 days",
    "log_spend_365d": "amount spent in the last 365 days", "log_total": "amount paid today",
    "discount_pct": "discount today", "log_items": "lines on the receipt",
    "log_days_since_previous": "days since the previous purchase", "log_tenure_days": "time as a customer",
    "log_mean_value": "usual purchase value", "log_mean_gap": "usual time between purchases",
    "past_repeat_share": "past returns within 90 days", "log_max_value": "largest earlier purchase",
    "log_std_gap": "regularity of the visits", "has_island": "lives on an island",
    "region_RG23": "region RG23", "region_RG24": "region RG24", "region_other": "a less common region",
    "customer_since_year": "year the customer joined", "month_jan_may_sep": "month (Jan/May/Sep)",
    "month_feb_jun_oct": "month (Feb/Jun/Oct)",
}


def compare_label(z):
    """How far a value is from most training purchases, in standard deviations."""
    if z >= 2:
        return "⚠️ much higher than most purchases"
    if z <= -2:
        return "⚠️ much lower than most purchases"
    if z >= 1:
        return "higher than most purchases"
    if z <= -1:
        return "lower than most purchases"
    return "✓ usual"




# ---------- Today's receipt, in the centre, sent with the green button ----------
st.title("🛒 Repeat purchase assistant")

# Each new customer gets a fresh form (new widget keys), so every field goes back to its default
form_round = st.session_state.setdefault("form_round", 0)
with st.form("receipt_form"):
    st.write("**Today's purchase**")
    col1, col2 = st.columns(2)
    customer_text = col1.text_input("Customer ID", "", key=f"customer_text_{form_round}")
    purchase_date = col2.date_input("Date", pd.Timestamp.today(), key=f"purchase_date_{form_round}")
    col1, col2, col3 = st.columns(3)
    total = col1.number_input("Total paid (EUR)", min_value=0.0, value=500.0, step=10.0, key=f"total_{form_round}")
    line_discount = col2.number_input("Line discounts (EUR)", min_value=0.0, value=0.0, step=5.0, key=f"line_discount_{form_round}")
    n_items = col3.number_input("Lines on the receipt", min_value=1, value=10, step=1, key=f"n_items_{form_round}")
    # Only the store's coupon values exist (13% for inactive customers, 15/20/25% for undecided ones)
    coupon_choice = st.radio("Coupon presented?", ["No", "Yes, 13%", "Yes, 15%", "Yes, 20%", "Yes, 25%"], horizontal=True, key=f"coupon_choice_{form_round}")
    coupon_presented = 0 if coupon_choice == "No" else int(coupon_choice.replace("Yes, ", "").replace("%", ""))
    sent = st.form_submit_button("Submit data")

if sent:
    # The coupon guarantees a minimum discount: the larger of the coupon and the line discount is applied
    gross = total + line_discount                     # value before any discount
    # The coupon is only valid on purchases of at least the customer's usual (median) purchase
    earlier = history[(history["customer_id"].astype(str) == customer_text.strip())
                      & (history["purchase_date"] < pd.Timestamp(purchase_date))]
    coupon_minimum = earlier["total"].median() if len(earlier) > 0 else 0.0
    coupon_valid = total >= coupon_minimum
    coupon_value = gross * coupon_presented / 100 if coupon_valid else 0.0
    coupon_used = coupon_value > line_discount
    if coupon_used:
        line_discount, total = coupon_value, gross - coupon_value
    st.session_state["receipt"] = {"customer": customer_text.strip(), "date": pd.Timestamp(purchase_date),
                                   "total": total, "discount": line_discount, "items": n_items,
                                   "coupon presented": coupon_presented, "coupon used": coupon_used,
                                   "coupon minimum": coupon_minimum, "coupon valid": coupon_valid}

if "receipt" not in st.session_state or st.session_state["receipt"]["customer"] == "":
    st.stop()

# ---------- Who is the customer? ----------
receipt = st.session_state["receipt"]
customer = receipt["customer"]
if not customer.isdigit():
    st.error("Invalid customer ID: it can only contain digits.")
    st.stop()
customer_id = int(customer)
if "registered" not in st.session_state:
    st.session_state["registered"] = {}

if customer_id in clients.index:
    record = clients.loc[customer_id]
    region, island, since_year = record["commercial_region"], record["island"], record["customer_since_year"]
    new_customer = False
elif customer_id in st.session_state["registered"]:
    region, island, since_year = st.session_state["registered"][customer_id]
    new_customer = True
elif customer_id in set(history["customer_id"]):
    region, island, since_year = np.nan, np.nan, np.nan   # bought before but has no record: the model fills the gaps
    new_customer = False
else:
    # A new customer: register the region and island before the prediction
    st.subheader(f"🆕 New customer {customer_id}: register the customer's details")
    regions = sorted(clients["commercial_region"].dropna().unique(), key=lambda r: int(region_code(r)[2:]))
    islands = sorted(clients["island"].dropna().unique(), key=lambda i: int(i.split(":")[0].replace("Island IS", "")))
    with st.form("register_form"):
        col1, col2 = st.columns(2)
        most_common = [region_code(r) for r in regions].index("RG17")   # the region of most customers
        new_region = col1.selectbox("Commercial region", regions, index=most_common, format_func=region_code)
        new_island = col2.selectbox("Island", ["No (mainland)"] + islands, format_func=lambda i: i.split(":")[0])
        registered = st.form_submit_button("Register customer")
    if not registered:
        st.stop()
    if new_island == "No (mainland)":
        new_island = np.nan
    st.session_state["registered"][customer_id] = (new_region, new_island, receipt["date"].year)
    st.rerun()

place = "mainland" if pd.isna(island) else island.split(":")[0].replace("Island ", "island ")
place_text = f"region {region_code(region)}, {place}" if region_code(region) != "" else place
if new_customer:
    st.caption(f"🆕 Customer {customer_id} registered today · {place_text}")

# ---------- Prediction ----------
past = history[(history["customer_id"] == customer_id) & (history["purchase_date"] < receipt["date"])]
features = counter_features(past, receipt["date"], receipt["total"], receipt["discount"], receipt["items"],
                            region, pd.notna(island), since_year)
probability = model.predict_proba(pd.DataFrame([features]))[0, 1]
segment = customer_segment(features)
coupon, flag = decide(segment, probability)
has_coupon = receipt.get("coupon presented", 0) > 0
if has_coupon:
    coupon = 0.0   # one coupon at a time: a customer who already has a coupon does not receive a new one
usual_purchase = past["total"].median()          # median, since a few large orders would inflate the mean
small_purchase = len(past) > 0 and receipt["total"] < usual_purchase
if small_purchase:
    coupon = 0.0   # minimum purchase: today's amount must reach the customer's usual (median) purchase
auc = reliability[segment]
# A model probability is never exactly 100% or 0%, so very high or low values are not rounded to them
if probability >= 0.995:
    shown_probability = "&gt;99%"
elif probability < 0.005:
    shown_probability = "&lt;1%"
else:
    shown_probability = f"{probability:.0%}"
if probability >= ZONE_HIGH:
    colour, predicted = "#047857", "will probably return"
elif probability >= ZONE_LOW:
    colour, predicted = "#d97706", "uncertain"
else:
    colour, predicted = "#dc2626", "will probably not return"
valid_until = (receipt["date"] + pd.Timedelta(days=COUPON_DAYS)).date()

# ---------- Comparison with the other purchases and with the customer's own habits ----------
imputer, scaler, logistic = model[0], model[1], model[2]
row = pd.DataFrame([features])[model.feature_names_in_]
scaled = scaler.transform(imputer.transform(row))[0]
z = dict(zip(model.feature_names_in_, scaled))
typical = dict(zip(model.feature_names_in_, imputer.statistics_))   # medians of the training purchases

table = [
    ["Amount paid", f"{receipt['total']:.2f} EUR", f"{np.expm1(typical['log_total']):.0f} EUR", compare_label(z["log_total"])],
    ["Discount", f"{features['discount_pct']:.1%}", f"{typical['discount_pct']:.1%}", compare_label(z["discount_pct"])],
    ["Lines on the receipt", f"{receipt['items']}", f"{np.expm1(typical['log_items']):.0f}", compare_label(z["log_items"])],
    ["Purchases in the last 365 days", f"{features['purchases_365d']}", f"{typical['purchases_365d']:.0f}", compare_label(z["purchases_365d"])],
]
if len(past) > 0:
    table.append(["Days since the previous purchase", f"{np.expm1(features['log_days_since_previous']):.0f}",
                  f"{np.expm1(typical['log_days_since_previous']):.0f}", compare_label(z["log_days_since_previous"])])
if pd.notna(features["past_repeat_share"]):
    table.append(["Past returns within 90 days", f"{features['past_repeat_share']:.0%}",
                  f"{typical['past_repeat_share']:.0%}", compare_label(z["past_repeat_share"])])

alerts = []
if new_customer:
    alerts.append(f"New customer, registered today ({place_text}).")
if flag:
    alerts.append("An inactive customer (no purchase in the last year) is coming back.")
if len(past) > 0:
    usual_value = past["total"].median()   # same "usual purchase" as the coupon minimum
    ratio = receipt["total"] / usual_value
    if ratio >= 3:
        alerts.append(f"Today's amount is {ratio:.1f} times this customer's usual purchase.")
    elif ratio <= 1 / 3:
        alerts.append(f"Today's amount is much smaller than this customer's usual purchase ({ratio:.0%} of it).")
    if len(past) >= 2:
        usual_gap = np.expm1(features["log_mean_gap"])
        gap_today = np.expm1(features["log_days_since_previous"])
        if gap_today >= 2 * usual_gap:
            alerts.append(f"The customer was away for {gap_today:.0f} days but usually comes back every {usual_gap:.0f} days.")
for item in table:
    if item[3].startswith("⚠️"):
        alerts.append(f"{item[0]}: {item[1]}, {item[3][3:]} (typical {item[2]}).")

contributions = pd.Series(logistic.coef_[0] * scaled, index=model.feature_names_in_)
top = contributions.abs().sort_values(ascending=False).index[:3]

# ---------- Receipt and coupon, printed ----------
left, right = st.columns(2)

# Which discount was applied, when the customer presented a coupon
coupon_line, status = "", ""
if receipt.get("coupon presented", 0) > 0:
    if not receipt["coupon valid"]:
        status = f"kept, min. {receipt['coupon minimum']:.0f} EUR"   # purchase below the coupon's minimum
    elif receipt["coupon used"]:
        status = "applied"
    else:
        status = "kept for later"   # today's line discount is larger
    coupon_line = f'<div class="line"><span>Coupon {receipt["coupon presented"]}%</span><span>{status}</span></div>'

# The receipt and the ticket keep the same height; the coupon line adds one row to both
box_style = 'style="height: 282px"' if coupon_line else ""

with left:
    st.subheader("What the system sees")
    st.markdown(f"""
<div class="receipt" {box_style}>
  <div class="shop">EVERYTHING &amp; THEN SOME</div>
  <hr>
  <div class="line"><span>Customer ID</span><span>{customer}</span></div>
  <div class="line"><span>Date</span><span>{receipt['date'].date()}</span></div>
  <div class="line"><span>Lines</span><span>{receipt['items']}</span></div>
  <div class="line"><span>Discounts</span><span>-{receipt['discount']:.2f} EUR</span></div>
  {coupon_line}
  <hr>
  <div class="line"><b>TOTAL PAID</b><b>{receipt['total']:.2f} EUR</b></div>
</div>
""", unsafe_allow_html=True)
    st.markdown(f"""
<div class="meta">
  <span class="dot" style="background:{colour}"></span><b>{shown_probability}</b> chance of a return in 90 days
  &nbsp;·&nbsp; reliability: {reliability_label(auc)}
</div>
""" if segment != "First purchase" else """
<div class="meta">
  <span class="dot" style="background:#9ca3af"></span>New customer · not enough history yet to predict a return
</div>
""", unsafe_allow_html=True)

with right:
    st.subheader("What the customer receives")
    if segment == "First purchase":
        st.markdown(f"""
<div class="coupon" {box_style}>
  <div>EVERYTHING &amp; THEN SOME</div>
  <div class="big">Welcome!</div>
  <div>We're glad to have you with us.</div>
  <br>
  <div>See you soon!</div>
</div>
""", unsafe_allow_html=True)
    elif coupon > 0:
        st.markdown(f"""
<div class="coupon" {box_style}>
  <div>EVERYTHING &amp; THEN SOME</div>
  <div>At least</div>
  <div class="big">{coupon:.0%} OFF</div>
  <div>on your next purchase</div>
  <div>from {usual_purchase:.0f} EUR</div>
  <div>Valid until {valid_until}</div>
</div>
""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
<div class="coupon nocoupon" {box_style}>
  <div>EVERYTHING &amp; THEN SOME</div>
  <div class="big">Have a great day!</div>
  <div>It's always a pleasure to see you.</div>
</div>
""", unsafe_allow_html=True)

# ---------- Receipt and coupon as images, to attach to the email ----------
def ticket_image(lines, green, min_height=270):
    """A picture of the receipt (white) or of the coupon (green gradient), to attach to the email.
    Each line is a text (centred), a pair (left, right) or ("BIG", text)."""
    width = 440
    content_height = sum(56 if isinstance(line, tuple) and line[0] == "BIG" else 28 for line in lines)
    height = max(min_height, 60 + content_height)
    image = Image.new("RGB", (width, height), "#fffdf7")
    draw = ImageDraw.Draw(image)
    if green:
        for x in range(width):   # same gradient as the coupon in the app: #047857 -> #34d399
            share = x / width
            colour = (int(4 + share * (52 - 4)), int(120 + share * (211 - 120)), int(87 + share * (153 - 87)))
            draw.line([(x, 0), (x, height)], fill=colour)
    ink = "white" if green else "#222222"
    try:
        small, big = ImageFont.load_default(size=19), ImageFont.load_default(size=44)
    except TypeError:   # older Pillow versions have only one small default font
        small = big = ImageFont.load_default()
    draw.rectangle([6, 6, width - 7, height - 7], outline=ink, width=2)
    y = (height - content_height) / 2   # text centred vertically, like the coupon in the app
    for line in lines:
        if isinstance(line, tuple) and line[0] == "BIG":
            draw.text((width / 2, y), line[1], fill=ink, font=big, anchor="ma")
            y += 56
        elif isinstance(line, tuple):
            draw.text((30, y), line[0], fill=ink, font=small)
            draw.text((width - 30, y), line[1], fill=ink, font=small, anchor="ra")
            y += 28
        else:
            draw.text((width / 2, y), line, fill=ink, font=small, anchor="ma")
            y += 28
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


receipt_lines = ["EVERYTHING & THEN SOME", "- " * 18, ("Customer ID", customer), ("Date", str(receipt["date"].date())),
                 ("Lines", str(receipt["items"])), ("Discounts", f"-{receipt['discount']:.2f} EUR")]
if status:
    receipt_lines.append((f"Coupon {receipt['coupon presented']}%", status))
receipt_lines += ["- " * 18, ("TOTAL PAID", f"{receipt['total']:.2f} EUR")]
receipt_height = 60 + 28 * len(receipt_lines)
receipt_png = ticket_image(receipt_lines, green=False)
if segment == "First purchase":
    coupon_png = ticket_image(["EVERYTHING & THEN SOME", "", ("BIG", "Welcome!"), "We're glad to have you with us.", "",
                               "See you soon!"], green=True, min_height=receipt_height)
elif coupon > 0:
    coupon_png = ticket_image(["EVERYTHING & THEN SOME", "", "At least", ("BIG", f"{coupon:.0%} OFF"), "on your next purchase", f"from {usual_purchase:.0f} EUR", "",
                               f"Valid until {valid_until}"], green=True, min_height=receipt_height)
else:
    coupon_png = ticket_image(["EVERYTHING & THEN SOME", "", ("BIG", "Have a great day!"), "It's always a pleasure to see you."],
                              green=True, min_height=receipt_height)

# ---------- Email to the managers, written automatically ----------
if len(past) > 0:
    usual_value = past["total"].median()   # same "usual purchase" as the coupon minimum
    ratio = receipt["total"] / usual_value
    if ratio >= 1.2:
        compared = f"which is more than the customer's usual purchase of {usual_value:.2f} EUR"
    elif ratio <= 0.8:
        compared = f"which is less than the customer's usual purchase of {usual_value:.2f} EUR"
    else:
        compared = f"which is close to the customer's usual purchase of {usual_value:.2f} EUR"
    days_since = (receipt["date"] - past["purchase_date"].max()).days
    n_past = f"{len(past)} earlier purchase" + ("s" if len(past) > 1 else "")
    n_year = features["purchases_365d"]
    last_year = "no purchase" if n_year == 0 else (f"{n_year} purchase" + ("s" if n_year > 1 else ""))
    if n_year == 0:   # "no purchase in the last year" is already clear from the days since the last one
        history_sentence = f"The customer has {n_past}, the last one {days_since} days ago."
    else:
        history_sentence = (f"The customer has {n_past}, the last one {days_since} days ago, "
                            f"and made {last_year} in the last year.")
else:
    compared = "and this is the customer's first purchase in our records"
    history_sentence = ""

if probability >= 0.80:
    chance = "so a return <b>within the next 90 days</b> is <b>very likely</b>"
elif probability >= ZONE_HIGH:
    chance = "so a return <b>within the next 90 days</b> is <b>likely</b>"
elif probability >= ZONE_LOW:
    chance = "so a return <b>within the next 90 days</b> is <b>uncertain</b>"
elif probability >= 0.20:
    chance = "so a return <b>within the next 90 days</b> is <b>unlikely</b>"
else:
    chance = "so a return <b>within the next 90 days</b> is <b>very unlikely</b>"
if has_coupon:
    coupon_sentence = "Because the customer presented a coupon today, no new coupon was given (only one coupon at a time)."
elif small_purchase and (flag or ZONE_LOW <= probability < ZONE_HIGH):
    coupon_sentence = (f"Because today's purchase is below the customer's usual purchase "
                       f"({usual_purchase:.2f} EUR, the median of the earlier purchases), no coupon was given.")
elif flag:
    coupon_sentence = (f"Because the customer is coming back after more than a year away, a {coupon:.0%} coupon "
                       f"was given for the next purchase of at least {usual_purchase:.0f} EUR (the store's usual discount), valid until {valid_until}; "
                       f"it guarantees at least this discount, and is kept if a larger discount is given.")
elif coupon > 0:
    coupon_sentence = (f"Because of that, a {coupon:.0%} coupon was given for the next purchase of at least {usual_purchase:.0f} EUR, "
                       f"valid until {valid_until}; it guarantees at least this discount, and is kept if a larger discount is given.")
else:
    coupon_sentence = "Because of that, no coupon was given."

hard_to_predict = {
    "First purchase": "with no earlier purchases, new customers are hard to predict",
    "0 in last year": "customers coming back after more than a year away are hard to predict",
    "1-3 in last year": "customers with only a few purchases in the last year are hard to predict",
    "4+ in last year": "",
}
if reliability_label(auc) == "good":
    reliability_sentence = "We recommend a retention contact." if probability < THRESHOLD else ""
else:
    reliability_sentence = f"However, the prediction is not very accurate here: {hard_to_predict[segment]}."
    if segment == "First purchase":
        reliability_sentence += " We recommend a welcome contact."
    elif segment == "0 in last year":
        reliability_sentence += " We recommend following up with the customer in the next weeks."
    else:
        reliability_sentence += " We recommend a retention contact."

if segment == "First purchase":   # no prediction shown: too little history, and no coupon
    prediction_sentence = ("As this is the customer's first purchase, there is not enough history yet to predict a return, "
                           "so no coupon was given. We recommend a welcome contact.")
    reliability_sentence = ""
else:
    prediction_sentence = (f"The model gives a <b>{shown_probability}</b> chance of a new purchase, {chance}. {coupon_sentence}")

if segment == "First purchase":
    coupon_file, coupon_name = f"welcome_{customer}.png", "welcome note"
elif coupon > 0:
    coupon_file, coupon_name = f"coupon_{customer}.png", "coupon"
else:
    coupon_file, coupon_name = f"thank_you_{customer}.png", "thank-you note"
subject = f"Counter report: customer {customer}, {receipt['date'].date()}"
paragraphs_list = [
    "Dear managers,",
    f"Today ({receipt['date'].date()}), customer {customer} came to the store and spent {receipt['total']:.2f} EUR, {compared}. {history_sentence}",
    prediction_sentence,
    reliability_sentence,
    "Points to note:\n" + "\n".join(f"- {a}" for a in alerts) if alerts else "",
    f"Please find attached the receipt and the {coupon_name} given to the customer.",
    "Best regards,",
]
body = "\n\n".join(p.strip() for p in paragraphs_list if p.strip() != "")



def attachment(name, png):
    """A paper-clip link that downloads the picture, like an attachment in an email."""
    data = base64.b64encode(png).decode()
    return (f'<a download="{name}" href="data:image/png;base64,{data}" style="display:inline-block; margin:4px 8px 0 0; '
            f'padding:6px 12px; border:1px solid #ccc; border-radius:16px; text-decoration:none; color:inherit;">📎 {name}</a>')


paragraphs = "".join(f"<p>{p.replace(chr(10), '<br>')}</p>" for p in body.split("\n\n"))
st.write("")
with st.expander("📧 Email to the managers"):
    st.markdown(f"""
<div style="border:1px solid #ddd; border-radius:8px; padding:16px 20px;">
  <div style="opacity:0.7; font-size:0.9em">To: store managers<br>Subject: <b>{subject}</b></div>
  <hr style="margin:10px 0">
  {paragraphs}
  <div>{attachment(f"receipt_{customer}.png", receipt_png)}{attachment(coupon_file, coupon_png)}</div>
</div>
""", unsafe_allow_html=True)


# ---------- Next customer: clear the form and start again ----------
def next_customer():
    st.session_state.pop("receipt", None)
    st.session_state["form_round"] += 1

st.write("")
st.button("Next customer", on_click=next_customer)

st.markdown("""
<div style="border-top:1px solid #ddd; margin-top:30px; padding-top:14px; font-size:0.8em; opacity:0.6;
            animation: fadein 0.4s 1s both;">
Coupons (25%, 20% or 15%) go to customers between 40% and 55%, where the outcome is most uncertain, larger the further below 55%; inactive customers who come back get 13%. One coupon at a time; it is given on, and valid for, purchases at least as large as the customer's usual (median) one, and it guarantees a minimum discount rather than adding to the line discount.
In our data, discounts are associated with more returns mainly because loyal customers receive them; their effect on
returns is not proven and should be tested by the store before adopting this policy.
</div>
""", unsafe_allow_html=True)
