"""Phase 3 classification on the 16 shared features (slice-level tumour presence).

80/20 split, 40 training and 10 test slices per member. A member's 10 test
slices are 5 of the 6 Phase 2 test slice pairs, so neither segmentation tuning
nor the classifier has seen them. The 40 training slices are the 28 Phase 2
training slices, the 10 slices of the second patient (never used to tune
segmentation) and the sixth test pair, chosen with seed 42 from the larger
class so that both classes stay in the test set.

Only the approved classifiers with the approved settings are used. Each
member's classifier is trained on the 160 pooled training rows. Validation is
grouped 5-fold cross-validation on those rows (StratifiedGroupKFold, grouped by
group_id). Each model is then tested on the 40 pooled test rows and the
member's own 10 test rows. The Dummy baseline is reported next to every score.

Run from the repository root after all four notebooks have exported features:
    python group_study/classify.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
MEMBERS = ['charvi', 'sama', 'kritikaa', 'evangeline']

# The approved list, with exactly these settings. Nothing else may be used.
models = {
    "Dummy baseline": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=2500, random_state=SEED),
    "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=7),
    "Support Vector Machine": SVC(kernel="rbf", probability=True, decision_function_shape="ovr", random_state=SEED),
    "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=SEED, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=250, random_state=SEED, class_weight="balanced"),
    "Extra Trees": ExtraTreesClassifier(n_estimators=250, random_state=SEED, class_weight="balanced"),
    "Gaussian Naive Bayes": GaussianNB(),
    "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=SEED)
}
MEMBER_MODEL = {'charvi': 'K-Nearest Neighbours', 'sama': 'Support Vector Machine',
                'kritikaa': 'Random Forest', 'evangeline': 'Decision Tree'}
META = ['member', 'patient', 'slice', 'group_id', 'split', 'label']
NOT_DEFINED = 'not defined: one class'


def feature_columns(data):
    """Use the 16 measured features only, excluding labels and split information."""
    return [c for c in data.columns if c not in META + ['id', 'phase3']]


def pipeline(name):
    """StandardScaler fitted inside the pipeline, then the approved classifier."""
    return make_pipeline(StandardScaler(), clone(models[name]))


def exports_ready(root=ROOT):
    """True when all four members have written their 50 feature rows."""
    return all((root / m / 'results' / f'{m}_features_50.csv').exists() for m in MEMBERS)


def moved_pair(rows):
    """The one Phase 2 test pair that joins Phase 3 training, chosen with seed 42 from the larger class."""
    test = rows[rows.split == 'test']
    pairs = test.groupby('group_id').label.agg(['min', 'max'])
    larger = 0 if (test.label == 0).sum() >= (test.label == 1).sum() else 1
    pure = sorted(pairs[(pairs['min'] == larger) & (pairs['max'] == larger)].index)
    if not pure:
        raise ValueError('No test pair contains two slices of the larger class.')
    return pure[np.random.default_rng(SEED).integers(len(pure))]


def load(root=ROOT):
    """Merge the exports and assign the 80/20 split without changing files on disk."""
    rows = []
    for m in MEMBERS:
        r = pd.read_csv(root / m / 'results' / f'{m}_features_50.csv')
        assert len(r) == 50 and r.id.is_unique and r.member.eq(m).all(), m
        if rows:
            assert feature_columns(r) == feature_columns(rows[0]), f'{m}: feature columns differ'
        moved = moved_pair(r)
        r['phase3'] = np.where((r.split == 'test') & (r.group_id != moved), 'test', 'train')
        rows.append(r)
    data = pd.concat(rows, ignore_index=True)
    features = feature_columns(data)
    assert len(features) == 16 and len(data) == 200
    for _, part in data.groupby('member'):
        assert part.phase3.value_counts().to_dict() == {'train': 40, 'test': 10}
    assert data[data.phase3 == 'test'].groupby('member').label.nunique().eq(2).all()
    assert not data[META].isna().any().any() and np.isfinite(data[features]).all().all()
    assert data.groupby('group_id').phase3.nunique().max() == 1
    assert set(data[data.phase3 == 'test'].split) == {'test'}
    return data[META + ['phase3'] + features]


def scores(y, p):
    """Confusion counts, accuracy, recall, specificity and F1 (tumour is positive).

    Metrics that need a class missing from y are marked as not defined.
    """
    y, p = np.asarray(y), np.asarray(p)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    positives, negatives = tp + fn, tn + fp
    recall = tp / positives if positives else NOT_DEFINED
    specificity = tn / negatives if negatives else NOT_DEFINED
    if positives:
        f1 = 2 * tp / (2 * tp + fp + fn)
    else:
        f1 = NOT_DEFINED
    return dict(n=len(y), TP=int(tp), TN=int(tn), FP=int(fp), FN=int(fn), accuracy=(tp + tn) / len(y),
                recall=recall, specificity=specificity, F1=f1)


def cross_validate(name, train):
    """Out-of-fold predictions from grouped, stratified 5-fold CV on the training rows."""
    folds = StratifiedGroupKFold(n_splits=5)
    pred = np.zeros(len(train), int)
    fold = np.zeros(len(train), int)
    x, y, g = train[feature_columns(train)], train.label.to_numpy(), train.group_id.to_numpy()
    for i, (fit, held) in enumerate(folds.split(x, y, g), 1):
        model = pipeline(name).fit(x.iloc[fit], y[fit])
        pred[held] = model.predict(x.iloc[held])
        fold[held] = i
    return pred, fold


def evaluate(root=ROOT, member=None, show=True):
    """Train and evaluate one member's approved model next to the Dummy baseline."""
    if not exports_ready(root):
        missing = [m for m in MEMBERS if not (root / m / 'results' / f'{m}_features_50.csv').exists()]
        print('Waiting for feature exports from:', ', '.join(missing), '- rerun this cell after they finish.')
        return None
    data = load(root)
    data.to_csv(root / 'group_study' / 'combined_200.csv', index=False)
    features = feature_columns(data)
    train = data[data.phase3 == 'train'].reset_index(drop=True)
    test = data[data.phase3 == 'test'].reset_index(drop=True)
    sets = {'grouped 5-fold CV (160 train)': None,
            'test, pooled (40)': test,
            f'test, {member} (10)': test[test.member == member]}
    rows, predictions = [], []
    for name in [MEMBER_MODEL[member], 'Dummy baseline']:
        oof, fold = cross_validate(name, train)
        model = pipeline(name).fit(train[features], train.label)
        for label, part in sets.items():
            if part is None:
                y, p = train.label, oof
                ids = train[['member', 'patient', 'slice']].assign(fold=fold)
            else:
                y, p = part.label, model.predict(part[features])
                ids = part[['member', 'patient', 'slice']].assign(fold=0)
            rows.append(dict(model=name, set=label, **scores(y, p)))
            predictions.append(ids.assign(model=name, set=label, label=np.asarray(y), prediction=p))
    table = pd.DataFrame(rows)
    out = root / member / 'results'
    table.to_csv(out / 'classification.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / 'classification_predictions.csv', index=False)
    if show:
        from IPython.display import display
        display(table)
        for label in sets:
            m, d = table[(table.set == label)].set_index('model').accuracy[[MEMBER_MODEL[member], 'Dummy baseline']]
            verdict = 'beats' if m > d else 'does NOT beat'
            print(f'{label}: {MEMBER_MODEL[member]} accuracy {m:.3f} {verdict} the Dummy baseline ({d:.3f}).')
    return table


def main():
    """Evaluate all four members and write the group summary."""
    tables = []
    for m in MEMBERS:
        t = evaluate(ROOT, m, show=False)
        if t is None:
            raise SystemExit('Run all four notebooks before classifying the group.')
        tables.append(t.assign(member=m))
    summary = pd.concat(tables, ignore_index=True)
    summary.to_csv(ROOT / 'group_study' / 'classification_summary.csv', index=False)
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(summary[['member', 'model', 'set', 'accuracy', 'recall', 'specificity', 'F1', 'TP', 'TN', 'FP', 'FN']])


if __name__ == '__main__':
    main()
