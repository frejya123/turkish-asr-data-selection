import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn


class SvmScorer:
    def fit(self, x, y):
        self.svm = SVC(kernel="rbf", C=1.0).fit(x, y)
        return self

    def raw_score(self, x):
        return self.svm.decision_function(x)


class MlpScorer:
    def __init__(self, hidden=128, epochs=60, batch_size=64, seed=0):
        self.hidden, self.epochs = hidden, epochs
        self.batch_size, self.seed = batch_size, seed

    def fit(self, x, y):
        torch.manual_seed(self.seed)
        x = torch.tensor(x, dtype=torch.float32)
        y = torch.tensor(y, dtype=torch.float32)
        self.net = nn.Sequential(
            nn.Linear(x.shape[1], self.hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(self.hidden, 1),
        )
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=1e-3, weight_decay=1e-2)
        loss_function = nn.BCEWithLogitsLoss()

        for _ in range(self.epochs):
            for batch in torch.randperm(len(x)).split(self.batch_size):
                loss = loss_function(self.net(x[batch]).squeeze(1), y[batch])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.net.eval()
        return self

    def raw_score(self, x):
        with torch.no_grad():
            return self.net(torch.tensor(x, dtype=torch.float32)).squeeze(1).numpy()


class QualityModel:
    """Scales the features, scores a clip and maps the score to [0, 1].

    The mapping is a one-variable logistic regression fitted on clips that the
    scorer has not seen.
    """

    def __init__(self, scorer):
        self.scorer = scorer

    def fit(self, x_fit, y_fit, x_calibration, y_calibration):
        self.scaler = StandardScaler().fit(x_fit)
        self.scorer.fit(self.scaler.transform(x_fit), y_fit)
        raw = self.scorer.raw_score(self.scaler.transform(x_calibration))
        self.calibrator = LogisticRegression().fit(raw[:, None], y_calibration)
        return self

    def score(self, x):
        raw = self.scorer.raw_score(self.scaler.transform(x))
        return self.calibrator.predict_proba(raw[:, None])[:, 1]


def quality_metrics(labels, scores):
    return {
        "auc": roc_auc_score(labels, scores),
        "f1": f1_score(labels, scores > 0.5, average="macro"),
    }


def bootstrap_auc_gain(labels, scores_a, scores_b, clip_ids, rounds=1000, seed=0):
    """95% interval for AUC(a) - AUC(b).

    Each source clip appears twice, clean and degraded, so whole pairs are drawn.
    """
    rng = np.random.default_rng(seed)
    pairs = [np.flatnonzero(clip_ids == clip) for clip in np.unique(clip_ids)]
    gains = []
    for _ in range(rounds):
        rows = np.concatenate([pairs[i] for i in rng.integers(len(pairs), size=len(pairs))])
        gains.append(roc_auc_score(labels[rows], scores_a[rows])
                     - roc_auc_score(labels[rows], scores_b[rows]))
    gain = roc_auc_score(labels, scores_a) - roc_auc_score(labels, scores_b)
    return [gain, *np.percentile(gains, [2.5, 97.5])]
