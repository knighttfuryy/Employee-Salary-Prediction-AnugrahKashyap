"""Replicates the internship notebook's pipeline on the UCI Adult data and exports
everything the frontend needs (encoders, scaler, Gradient Boosting trees, metrics, EDA) to JSON."""
import json, sys
import numpy as np, pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

data_dir, out_path = sys.argv[1], sys.argv[2]
cols = ['age','workclass','fnlwgt','education','educational-num','marital-status','occupation',
        'relationship','race','gender','capital-gain','capital-loss','hours-per-week','native-country','income']
test = pd.read_csv(f"{data_dir}/adult.test", names=cols, skiprows=1, skipinitialspace=True)
train = pd.read_csv(f"{data_dir}/adult.data", names=cols, skipinitialspace=True)
# The notebook's "adult 3.csv" is the Kaggle version: test rows first, then train rows, labels without "."
data = pd.concat([test, train], ignore_index=True).dropna()
data['income'] = data['income'].str.rstrip('.')
print("raw", data.shape)
funnel = [{"step": "Raw dataset", "rows": len(data)}]
edu_names = data.groupby('educational-num')['education'].first().to_dict()

# ---- cleaning, exactly as in the notebook ----
data = data[~data['workclass'].isin(['Without-pay', 'Never-worked'])]
funnel.append({"step": "Drop 'Without-pay' / 'Never-worked' workclass", "rows": len(data)})
data = data.drop(columns=['education'])
data = data[data['native-country'] != 'Holand-Netherlands']
funnel.append({"step": "Drop 'Holand-Netherlands' (1 row)", "rows": len(data)})
data = data[data['occupation'] != 'Armed-Forces']
funnel.append({"step": "Drop 'Armed-Forces' occupation", "rows": len(data)})
data['occupation'] = data['occupation'].replace({'?': 'Others'})
data['workclass'] = data['workclass'].replace({'?': 'NotListed'})
data = data[(data['age'] <= 75) & (data['age'] >= 17)]
funnel.append({"step": "Keep ages 17–75 (outlier removal)", "rows": len(data)})
print("clean", data.shape)
raw_clean = data.copy()

cat_cols = ['workclass','marital-status','occupation','relationship','race','gender','native-country']
encoders = {}
for c in cat_cols:
    le = LabelEncoder(); data[c] = le.fit_transform(data[c]); encoders[c] = le.classes_.tolist()
x = data.drop(columns=['income']); y = data['income']
features = x.columns.tolist()
scaler = MinMaxScaler(); xs = scaler.fit_transform(x)
xtrain, xtest, ytrain, ytest = train_test_split(xs, y, test_size=0.2, random_state=23, stratify=y)

models = {
    "KNN": KNeighborsClassifier(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Neural Network (MLP)": MLPClassifier(solver='adam', hidden_layer_sizes=(5, 2), random_state=2, max_iter=2000),
    "Naive Bayes": GaussianNB(),
    "Gradient Boosting": GradientBoostingClassifier(random_state=0),
    "Random Forest": RandomForestClassifier(random_state=0),
}
metrics = []
for name, m in models.items():
    m.fit(xtrain, ytrain); p = m.predict(xtest)
    cm = confusion_matrix(ytest, p, labels=['<=50K', '>50K'])
    pr, rc, f1, _ = precision_recall_fscore_support(ytest, p, labels=['<=50K', '>50K'])
    metrics.append({"name": name, "accuracy": accuracy_score(ytest, p), "cm": cm.tolist(),
                    "precision": pr.tolist(), "recall": rc.tolist(), "f1": f1.tolist()})
    print(f"{name:22s} {accuracy_score(ytest, p):.4f} {cm.tolist()}")

gb = models["Gradient Boosting"]
assert list(gb.classes_) == ['<=50K', '>50K']
trees = []
for est in gb.estimators_[:, 0]:
    t = est.tree_
    trees.append({"f": t.feature.tolist(), "t": [round(v, 8) for v in t.threshold.tolist()],
                  "l": t.children_left.tolist(), "r": t.children_right.tolist(),
                  "v": [round(v, 8) for v in t.value[:, 0, 0].tolist()]})
prior = gb._raw_predict_init(xtest[:1])[0, 0]

# verify a hand-rolled traversal (what the JS will do) matches sklearn
def raw(row):
    s = prior
    for tr in trees:
        n = 0
        while tr["l"][n] != -1:
            n = tr["l"][n] if row[tr["f"][n]] <= tr["t"][n] else tr["r"][n]
        s += gb.learning_rate * tr["v"][n]
    return 1 / (1 + np.exp(-s))
mine = np.array([raw(r) for r in xtest[:500]]); ref = gb.predict_proba(xtest[:500])[:, 1]
print("max prob diff vs sklearn:", np.abs(mine - ref).max())

# sample real test-set people for "load an example"
idx = np.random.RandomState(7).choice(len(xtest), 300, replace=False)
inv = scaler.inverse_transform(xtest[idx])
samples = []
for row, truth in zip(inv, ytest.values[idx]):
    rec = {}
    for f, v in zip(features, row):
        v = int(round(v)); rec[f] = encoders[f][v] if f in encoders else v
    rec["income"] = truth; samples.append(rec)

# EDA aggregates from the cleaned data
def rate(col, order=None):
    out = []
    for k, s in raw_clean.groupby(col)['income']:
        out.append({"k": int(k) if isinstance(k, (np.integer, int)) else str(k), "n": int(len(s)), "rate": float((s == '>50K').mean())})
    return out
ages = raw_clean.assign(b=(raw_clean.age // 5) * 5)
eda = {
    "byEducation": [dict(d, label=edu_names[d["k"]]) for d in rate('educational-num')],
    "byAge": [{"k": int(k), "n": int(len(g)), "rate": float((g.income == '>50K').mean())} for k, g in ages.groupby('b')],
    "byOccupation": sorted(rate('occupation'), key=lambda d: -d["rate"]),
    "byWorkclass": sorted(rate('workclass'), key=lambda d: -d["rate"]),
    "byMarital": sorted(rate('marital-status'), key=lambda d: -d["rate"]),
    "byGender": rate('gender'), "byRace": sorted(rate('race'), key=lambda d: -d["rate"]),
    "byHours": [{"k": k, "n": int(len(g)), "rate": float((g.income == '>50K').mean())}
                for k, g in raw_clean.assign(b=pd.cut(raw_clean['hours-per-week'], [0, 20, 30, 39, 40, 45, 50, 60, 99],
                labels=['1–20', '21–30', '31–39', '40', '41–45', '46–50', '51–60', '61+'])).groupby('b', observed=True)],
    "classBalance": raw_clean.income.value_counts().to_dict(),
}

out = {
    "features": features, "encoders": encoders, "eduNames": {int(k): v for k, v in edu_names.items()},
    "scaler": {"min": scaler.data_min_.tolist(), "max": scaler.data_max_.tolist()},
    "fnlwgtMedian": int(raw_clean.fnlwgt.median()),
    "gb": {"prior": float(prior), "lr": gb.learning_rate, "trees": trees},
    "importances": dict(zip(features, gb.feature_importances_.tolist())),
    "metrics": metrics, "funnel": funnel, "eda": eda, "samples": samples,
    "split": {"train": len(xtrain), "test": len(xtest)},
}
json.dump(out, open(out_path, "w"), separators=(",", ":"))
print("wrote", out_path)

# Also write model.js so index.html works when opened straight from disk (file://), where fetch() is blocked
with open(out_path.rsplit(".", 1)[0] + ".js", "w") as fh:
    fh.write("window.MODEL_DATA = " + json.dumps(out, separators=(",", ":")) + ";\n")
