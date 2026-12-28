"""Run from the project root with Python and scikit-learn >= 1.7."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import ParameterSampler, StratifiedKFold, train_test_split
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             average_precision_score, balanced_accuracy_score)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "clinical_results"
FEATURES = ["age_at_index", "ajcc_pathologic_stage", "ER_status", "PR_status", "HER2_status"]
SEEDS = [42, 137, 501]


def inputs(frame):
    x = frame[FEATURES].copy()
    x[FEATURES[1:]] = x[FEATURES[1:]].fillna("Unknown").replace("Stage X", "Unknown")
    # Preserve substages and also supply the ordered major stage.
    stage = x.ajcc_pathologic_stage.str.extract(r"^Stage (IV|III|II|I|0)", expand=False)
    x["major"] = stage.map({"0": 0, "I": 1, "II": 2, "III": 3, "IV": 4}).fillna(2)
    return x


def encoder():
    return ColumnTransformer([
        ("numeric", StandardScaler(), ["age_at_index", "major"]),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), FEATURES[1:])
    ])


def train(x, y, params, epochs):
    models = []
    weights = np.where(y == 1, params["weight"], 1.)
    for seed in SEEDS:
        net = MLPClassifier(hidden_layer_sizes=params["layers"], activation=params["activation"],
                            alpha=params["alpha"], learning_rate_init=params["lr"],
                            batch_size=params["batch"], random_state=seed)
        models.append(net)
    for step in range(1, max(epochs) + 1):
        for net in models:
            net.partial_fit(x, y, classes=[0, 1], sample_weight=weights)
        if step in epochs:
            yield step, models


def score(models, x):
    return np.mean([net.predict_proba(x)[:, 1] for net in models], axis=0)


def tune(x, y):
    folds = []
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(x, y):
        pre = encoder()
        folds.append((pre.fit_transform(x.iloc[tr]), y[tr], pre.transform(x.iloc[va]), va))
    space = dict(layers=[(4,), (8,), (16,), (16, 8), (32, 8)], activation=["relu", "tanh"],
                 alpha=[.001, .1, 1.], lr=[.003, .01, .02], weight=[1., 2.5, 5.], batch=[128, 512])
    rows = []
    epochs = [5, 10, 20, 40]
    thresholds = np.arange(1, 100) / 100
    for params in ParameterSampler(space, n_iter=24, random_state=42):
        oof = {e: np.zeros(len(y)) for e in epochs}
        for xt, yt, xv, va in folds:
            for e, nets in train(xt, yt, params, epochs):
                oof[e][va] = score(nets, xv)
        for e, s in oof.items():
            pred = s[:, None] >= thresholds
            tp = pred[y == 1].sum(axis=0)
            tn = (~pred[y == 0]).sum(axis=0)
            errors = len(y) - tp - tn
            macro = tp / (2 * tp + errors) + tn / (2 * tn + errors)
            i = macro.argmax()
            rows.append(dict(**params, epochs=e, threshold=float(thresholds[i]),
                             cv_macro_f1=float(macro[i]), cv_ap=float(average_precision_score(y, s))))
    rows.sort(key=lambda r: (r["cv_macro_f1"], r["cv_ap"]), reverse=True)
    pd.DataFrame(rows).to_csv(OUT / "search.csv", index=False)
    return rows[0]


def predict(frame, bundle):
    s = score(bundle["models"], bundle["encoder"].transform(inputs(frame)))
    return s, (s >= bundle["settings"]["threshold"]).astype(int)


@threadpool_limits.wrap(limits=1)
def main():
    OUT.mkdir(exist_ok=True)
    d = pd.read_csv(ROOT / "clinical_processed.csv")
    assert d.patient_id.is_unique and d.patient_id.notna().all()
    assert d.vital_status.map({"Alive": 0, "Dead": 1}).eq(d.event).all()
    dev, test = train_test_split(d, test_size=.2, random_state=42, stratify=d.event)
    x, y = inputs(dev), dev.event.to_numpy()
    best = tune(x, y)
    pre = encoder()
    _, nets = next(train(pre.fit_transform(x), y, best, [best["epochs"]]))
    bundle = dict(encoder=pre, models=nets, settings=best, sklearn=sklearn.__version__)
    path = OUT / "classifier.joblib"
    joblib.dump(bundle, path)
    s, pred = predict(test, joblib.load(path))
    np.testing.assert_allclose(s, predict(test[FEATURES], bundle)[0])
    truth = test.event.to_numpy()
    report = classification_report(truth, pred, target_names=["Alive", "Dead"], digits=4, zero_division=0)
    matrix = confusion_matrix(truth, pred, labels=[0, 1])
    report += f"\nRows actual, columns predicted [Alive, Dead]\n{matrix}\n"
    report += f"ROC AUC {roc_auc_score(truth, s):.4f}\nAverage precision {average_precision_score(truth, s):.4f}\n"
    report += f"Balanced accuracy {balanced_accuracy_score(truth, pred):.4f}\n"
    report += f"Always Alive accuracy {np.mean(truth == 0):.4f}\n"
    report += f"Development {len(dev)}, test {len(test)}\n" + json.dumps(best, indent=2)
    print(report)
    (OUT / "report.txt").write_text(report, encoding="utf8")
    pd.DataFrame(dict(row_index=test.index, event=truth, score=s, prediction=pred)).to_csv(
        OUT / "test_predictions.csv", index=False)


if __name__ == "__main__":
    main()

