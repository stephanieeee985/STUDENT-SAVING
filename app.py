import numpy as np, pandas as pd, plotly.express as px, streamlit as st
from fpdf import FPDF
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.dummy import DummyClassifier

st.set_page_config(page_title="ASSU Student Saving Habits", layout="wide")
EXP = ["Food Expense", "Transportation Expense", "School Expense", "Personal Expense"]
CAT = ["College", "Year Level", "Living Arrangement"]
NUM = ["Monthly Allowance"] + EXP
COLS = CAT + NUM + ["Monthly Savings"]
ORDER = ["High", "Moderate", "Low"]
COLORS = {"High": "#1F6F54", "Moderate": "#D9A21B", "Low": "#B23A48"}

@st.cache_data
def simulated(n=320, seed=42):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({
        "College": r.choice(["CCIS", "CAS", "CEIT", "CTE", "Agriculture"], n),
        "Year Level": r.choice(["1st", "2nd", "3rd", "4th"], n),
        "Living Arrangement": r.choice(["Home", "Boarding", "Dormitory"], n),
        "Monthly Allowance": r.integers(20, 101, n) * 100})
    for c, p in zip(EXP, [.38, .13, .12, .17]):
        d[c] = (d["Monthly Allowance"] * p * r.uniform(.5, 1.5, n)).round(-1)
    left = d["Monthly Allowance"] - d[EXP].sum(axis=1)
    d["Monthly Savings"] = (left * r.uniform(.4, 1, n)).clip(lower=0).round(-1)
    return d

def prepare(raw):
    d = raw[COLS].drop_duplicates().copy()
    for c in NUM + ["Monthly Savings"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").where(lambda s: s >= 0)
    d = d.dropna()
    d = d[d["Monthly Allowance"] > 0]
    d["Savings Rate"] = d["Monthly Savings"] / d["Monthly Allowance"] * 100
    d["Saving Class"] = np.select([d["Savings Rate"] >= 20, d["Savings Rate"] >= 10], ORDER[:2], "Low")
    return d

@st.cache_resource
def train(d):
    X = pd.get_dummies(d[CAT + NUM], columns=CAT, dtype=int)
    y = d["Saving Class"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
    gs = GridSearchCV(DecisionTreeClassifier(random_state=42),
        {"criterion": ["gini", "entropy"], "max_depth": [2, 3, 4, 5, 6], "min_samples_leaf": [3, 5, 10]},
        cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="f1_macro").fit(Xtr, ytr)
    pred = gs.predict(Xte)
    p, r, f, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
    base = DummyClassifier().fit(Xtr, ytr).score(Xte, yte)
    metrics = {"Accuracy": accuracy_score(yte, pred), "Precision": p, "Recall": r, "F1-Score": f, "Baseline accuracy": base}
    return gs, X.columns.tolist(), metrics, confusion_matrix(yte, pred, labels=ORDER)

st.sidebar.title("Saving Habits")
up = st.sidebar.file_uploader("Upload survey CSV", type="csv")
raw = pd.read_csv(up) if up else simulated()
missing = [c for c in COLS if c not in raw.columns]
if missing:
    st.error(f"Your CSV is missing these columns: {', '.join(missing)}"); st.stop()
if not up:
    st.sidebar.warning("Showing simulated data. These are not real findings.")
st.sidebar.download_button("Download CSV template", simulated(10)[COLS].to_csv(index=False), "template.csv")
data = prepare(raw)
if len(data) < 50 or data["Saving Class"].value_counts().reindex(ORDER, fill_value=0).min() < 10:
    st.error("Need at least 50 complete records and 10 per saving class (High, Moderate, Low)."); st.stop()
page = st.sidebar.radio("Module", ["1. Data Exploration", "2. Data Mining Analysis", "3. Interactive Visualization",
    "4. Interpretation and Insights", "5. Decision Support", "6. Reporting"])
view = data.copy()
for c in CAT:
    pick = st.sidebar.multiselect(c, sorted(data[c].unique().astype(str)))
    if pick:
        view = view[view[c].astype(str).isin(pick)]
lo, hi = int(data["Monthly Allowance"].min()), int(data["Monthly Allowance"].max())
if lo < hi:
    a, b = st.sidebar.slider("Allowance range (PHP)", lo, hi, (lo, hi))
    view = view[view["Monthly Allowance"].between(a, b)]
if view.empty:
    st.info("No records match. Widen the filters."); st.stop()

model, features, metrics, cm = train(data)
tree = model.best_estimator_
imp = pd.Series(tree.feature_importances_, index=features).sort_values(ascending=False)
rules = export_text(tree, feature_names=features)

def leaf_rules():
    t, out = tree.tree_, []
    def walk(i, conds):
        if t.children_left[i] == -1:
            v = t.value[i][0]; k = int(np.argmax(v))
            out.append({"Rule": " and ".join(conds) or "All students", "Predicted class": tree.classes_[k],
                        "Purity %": round(v[k] / v.sum() * 100, 1), "Training students": int(t.n_node_samples[i])})
            return
        name, x = features[t.feature[i]], t.threshold[i]
        cat = any(name.startswith(c + "_") for c in CAT)
        n = name.replace("_", " = ")
        walk(t.children_left[i], conds + [f"not ({n})" if cat else f"{name} is at most {x:,.0f}"])
        walk(t.children_right[i], conds + [n if cat else f"{name} is above {x:,.0f}"])
    walk(0, [])
    return pd.DataFrame(out).sort_values("Training students", ascending=False)

def priority(col):
    g = view.groupby(col)["Saving Class"].agg(Students="size", Low=lambda s: (s == "Low").mean() * 100).reset_index()
    g = g.rename(columns={"Low": "Low savers %"})
    g["Priority"] = np.select([g.Students < 10, g["Low savers %"] >= 50, g["Low savers %"] >= 30],
                              ["Too few to judge", "High", "Medium"], "Monitor")
    return g.sort_values("Low savers %", ascending=False).round(1)

def actions():
    out = []
    for col in CAT:
        for _, g in priority(col).iterrows():
            if g.Priority == "High":
                out.append(f"Schedule a budgeting seminar for {col}: {g[col]} ({g['Low savers %']}% Low savers).")
    ratio = view.groupby("Saving Class")[EXP].mean().div(view.groupby("Saving Class")["Monthly Allowance"].mean(), axis=0)
    if {"Low", "High"} <= set(ratio.index):
        gap = (ratio.loc["Low"] - ratio.loc["High"]).idxmax()
        out.append(f"Run a spending-awareness campaign on {gap.lower()}, the largest gap between Low and High savers.")
    n = ((view["Saving Class"] == "Low") & (view[EXP].sum(axis=1) >= view["Monthly Allowance"])).sum()
    if n:
        out.append(f"Offer guidance or assistance referral: {n} Low savers spend their whole allowance or more.")
    return out or ["No group crosses the priority thresholds. Continue monitoring."]

def patterns():
    out = []
    g = view.groupby("Saving Class")[["Monthly Allowance"] + EXP].mean()
    for c in ["Monthly Allowance"] + EXP:
        if {"Low", "High"} <= set(g.index):
            out.append(f"{c}: High savers average PHP {g.loc['High', c]:,.0f}; Low savers average PHP {g.loc['Low', c]:,.0f}.")
    for col in CAT:
        t = priority(col); t = t[t.Students >= 10]
        if len(t):
            x = t.iloc[0]
            out.append(f"{col}: {x[col]} has the highest share of Low savers ({x['Low savers %']}% of {x.Students} students).")
    return out

def decisions():
    rows = []
    for col in CAT:
        t = priority(col); t = t[t.Students >= 10]
        if len(t):
            x = t.iloc[0]
            office = "College Dean and Student Affairs" if col == "College" else "Student Affairs"
            rows.append({"Finding": f"{x[col]}: {x['Low savers %']}% Low savers (highest by {col.lower()})",
                         "Priority": x.Priority, "Decision": "Hold a budgeting seminar for this group first", "Responsible": office})
    g = view.groupby("Saving Class")[EXP].mean().div(view.groupby("Saving Class")["Monthly Allowance"].mean(), axis=0)
    if {"Low", "High"} <= set(g.index):
        gap = g.loc["Low"] - g.loc["High"]
        rows.append({"Finding": f"Low savers spend {gap.max() * 100:.1f} points more of their allowance on {gap.idxmax().lower()} than High savers",
                     "Priority": "Campaign", "Decision": "Run a spending-awareness campaign on this expense", "Responsible": "Student Government"})
    n = ((view["Saving Class"] == "Low") & (view[EXP].sum(axis=1) >= view["Monthly Allowance"])).sum()
    if n:
        rows.append({"Finding": f"{n} Low savers spend their whole allowance or more", "Priority": "Individual support",
                     "Decision": "Offer voluntary financial guidance", "Responsible": "Guidance and Counseling Office"})
    return pd.DataFrame(rows)

st.title(page[3:])
st.caption(f"{len(view)} of {len(data)} students shown" + ("" if up else " (simulated data)"))

if page[0] == "1":
    a, b, c = st.columns(3)
    a.metric("Respondents", len(view)); b.metric("Survey attributes", len(COLS))
    c.metric("Complete rows after cleaning", f"{len(data) / len(raw):.0%}")
    st.subheader("Summary statistics"); st.dataframe(view[NUM + ["Monthly Savings", "Savings Rate"]].describe().T.round(1))
    var = st.selectbox("Distribution of", NUM + ["Monthly Savings"])
    st.plotly_chart(px.histogram(view, x=var, nbins=30))
    by = st.radio("Trend by", CAT, horizontal=True)
    st.plotly_chart(px.bar(view.groupby(by)[NUM + ["Monthly Savings"]].mean().reset_index().melt(by), x=by, y="value", color="variable", barmode="group"))
    st.subheader("Correlation"); st.plotly_chart(px.imshow(view[NUM + ["Monthly Savings"]].corr().round(2), text_auto=True, color_continuous_scale="RdBu", zmin=-1, zmax=1))
    st.subheader("Missing values (before cleaning)"); st.dataframe(raw[COLS].isna().sum().rename("Missing"))
elif page[0] == "2":
    st.caption("Trained on all cleaned records with an 80/20 stratified split. Sidebar filters do not change the model. Precision, Recall and F1 are macro averages.")
    for col, (k, v) in zip(st.columns(5), metrics.items()):
        col.metric(k, f"{v:.1%}")
    st.write(f"Best settings: {model.best_params_}. Cross-validation macro F1: {model.best_score_:.1%}")
    st.plotly_chart(px.imshow(cm, x=ORDER, y=ORDER, text_auto=True, labels={"x": "Predicted", "y": "Actual"}, color_continuous_scale="Greens"))
    st.plotly_chart(px.bar(imp[imp > 0].sort_values(), orientation="h", title="Feature importance").update_layout(showlegend=False))
    st.subheader("Decision tree"); st.code(rules)
    with st.expander("Cross-validation results"):
        st.dataframe(pd.DataFrame(model.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]])
elif page[0] == "3":
    st.plotly_chart(px.pie(view, names="Saving Class", color="Saving Class", color_discrete_map=COLORS, hole=.5))
    by = st.selectbox("Compare saving classes by", CAT)
    st.plotly_chart(px.histogram(view, x=by, color="Saving Class", barnorm="percent", color_discrete_map=COLORS, category_orders={"Saving Class": ORDER}))
    st.subheader("Drill down")
    col = st.selectbox("College", ["All"] + sorted(view.College.unique()))
    d = view if col == "All" else view[view.College == col]
    yr = st.selectbox("Year level", ["All"] + sorted(d["Year Level"].astype(str).unique()))
    d = d if yr == "All" else d[d["Year Level"].astype(str) == yr]
    cat = st.selectbox("Expense category", EXP)
    st.plotly_chart(px.box(d, x="Saving Class", y=cat, color="Saving Class", points="all", color_discrete_map=COLORS, category_orders={"Saving Class": ORDER}))
elif page[0] == "4":
    share = view["Saving Class"].value_counts(normalize=True)
    st.write(f"**{share.idxmax()} savers** are the largest group ({share.max():.0%}). The model relies most on **{imp.index[0]}**.")
    gain = metrics["Accuracy"] - metrics["Baseline accuracy"]
    st.write(f"The tree is {gain * 100:+.1f} points against always guessing the most common class." + ("" if gain > 0 else " It does not add value yet."))
    st.subheader("Discovered patterns")
    for x in patterns(): st.markdown(f"- {x}")
    st.subheader("Decision rules"); st.dataframe(leaf_rules(), hide_index=True)
    st.subheader("Predict a student's saving class")
    inp = {c: st.selectbox(c, sorted(data[c].unique().astype(str)), key="p" + c) for c in CAT}
    inp.update({c: st.number_input(c + " (PHP)", 0, value=int(data[c].median())) for c in NUM})
    one = pd.DataFrame(0, index=[0], columns=features)
    for c in NUM: one[c] = inp[c]
    for c in CAT:
        if f"{c}_{inp[c]}" in features: one[f"{c}_{inp[c]}"] = 1
    st.success(f"Predicted class: {model.predict(one)[0]}")
elif page[0] == "5":
    by = st.radio("Priority by", CAT, horizontal=True)
    st.dataframe(priority(by), hide_index=True)
    st.caption("High: 50% or more Low savers. Medium: 30% or more. Groups under 10 students are not ranked.")
    st.subheader("From findings to decisions")
    st.dataframe(decisions(), hide_index=True)
    st.subheader("Recommended actions")
    for a in actions(): st.markdown(f"- {a}")
else:
    lines = ["ASSU Student Saving Habits Report", "" if up else "SIMULATED DATA - NOT REAL FINDINGS",
             f"Students in current filter: {len(view)}", "", "Model performance (full dataset):"]
    lines += [f"  {k}: {v:.1%}" for k, v in metrics.items()]
    lines += ["", "Class distribution:"] + [f"  {k}: {v}" for k, v in view["Saving Class"].value_counts().items()]
    lines += ["", "Findings:"] + [f"- {x}" for x in patterns()]
    lines += ["", "Decisions:"] + [f"- {r.Finding} -> {r.Decision} ({r.Responsible}; {r.Priority})" for r in decisions().itertuples()]
    lines += ["", "Recommended actions:"] + [f"- {a}" for a in actions()] + ["", "Decision rules:"]
    lines += [f"- {x.Rule} => {x['Predicted class']}" for _, x in leaf_rules().iterrows()]
    text = "\n".join(lines)
    pdf = FPDF(); pdf.add_page(); pdf.set_font("Helvetica", size=10)
    pdf.multi_cell(0, 5, text.encode("latin-1", "replace").decode("latin-1"))
    st.text(text)
    st.download_button("Download PDF report", bytes(pdf.output()), "saving_report.pdf", "application/pdf")
    st.download_button("Download priority table (CSV)", priority("College").to_csv(index=False), "priority.csv")
