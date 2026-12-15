"""Deep models: the supervisor's CNN+SVM reference baseline and the proposed
CNN-BiLSTM hybrid detector.

Design rationale (defended in the thesis):
  * The supervisor's reference pairs a CNN feature extractor with an SVM
    classifier. We reproduce that architecture
    faithfully: a 1-D CNN learns an embedding of the behavioural feature vector,
    and an RBF-SVM classifies the embedding.
  * The PROPOSED detector adds the temporal dimension the baseline lacks. A
    ransomware episode is a *sequence* of windows (traversal -> encrypt -> rename
    -> delete); a per-window classifier cannot see that. The proposed model
    consumes a short SEQUENCE of consecutive windows through a CNN (local
    pattern extraction) followed by a BiLSTM (temporal context), with an
    attention pooling layer, and classifies the sequence's final window. A
    gradient-boosted head on the concatenation of the learned embedding and the
    raw engineered features gives the final score.

Both are trained with class-weighted loss to handle the ~1:130 imbalance.
"""
from __future__ import annotations

import numpy as np
from typing import Optional, Tuple

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    TORCH = True
except Exception:      # pragma: no cover
    TORCH = False


# ---------------------------------------------------------------------------
# Sequence construction
# ---------------------------------------------------------------------------
def make_sequences(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                   order: np.ndarray, seq_len: int = 8):
    """Build per-host sequences of `seq_len` consecutive windows.

    Returns (Xs, ys) where Xs has shape (N, seq_len, n_features) and the label is
    that of the LAST window in the sequence (causal: only past context is used).
    """
    W = sequence_index(groups, order, seq_len)
    if not len(W):
        return (np.empty((0, seq_len, X.shape[1])), np.empty((0,), dtype=int),
                np.empty((0,), dtype=int))
    return gather_sequences(X, W), y[W[:, -1]].astype(np.int64), W[:, -1]


def sequence_index(groups: np.ndarray, order: np.ndarray, seq_len: int = 8) -> np.ndarray:
    """Row indices of every sequence, shape (N, seq_len), in make_sequences order.

    Building indices first and gathering once keeps memory at one float32 array;
    the former list of per-sequence slices cost a Python object per window and ran
    out of memory at ~1.7 M windows.
    """
    parts = []
    for g in np.unique(groups):
        m = np.where(groups == g)[0]
        m = m[np.argsort(order[m])]
        if len(m) < seq_len:
            continue
        parts.append(m[np.arange(len(m) - seq_len + 1)[:, None] + np.arange(seq_len)])
    return np.concatenate(parts) if parts else np.empty((0, seq_len), dtype=int)


def gather_sequences(X: np.ndarray, W: np.ndarray, chunk: int = 100_000) -> np.ndarray:
    Xs = np.empty((len(W), W.shape[1], X.shape[1]), dtype=np.float32)
    for c in range(0, len(W), chunk):
        Xs[c:c + chunk] = X[W[c:c + chunk]]
    return Xs


# ---------------------------------------------------------------------------
# Architectures
# ---------------------------------------------------------------------------
if TORCH:
    class CNNEncoder(nn.Module):
        """1-D CNN over the feature axis — the supervisor's baseline extractor."""
        def __init__(self, n_features: int, emb: int = 32):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(1, 32, kernel_size=3, padding=1), nn.ReLU(),
                nn.BatchNorm1d(32),
                nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
                nn.BatchNorm1d(64),
                nn.AdaptiveAvgPool1d(4), nn.Flatten(),
                nn.Linear(64 * 4, emb), nn.ReLU(),
            )

        def forward(self, x):            # x: (B, F)
            return self.net(x.unsqueeze(1))

    class CNNBiLSTMAttn(nn.Module):
        """Proposed: CNN (per-window) -> BiLSTM (temporal) -> attention -> head."""
        def __init__(self, n_features: int, cnn_emb: int = 48, hidden: int = 64):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(32),
                nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(64),
                nn.AdaptiveAvgPool1d(4), nn.Flatten(),
                nn.Linear(64 * 4, cnn_emb), nn.ReLU(),
            )
            self.lstm = nn.LSTM(cnn_emb, hidden, batch_first=True, bidirectional=True)
            self.attn = nn.Linear(hidden * 2, 1)
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden * 2, 64),
                                      nn.ReLU(), nn.Linear(64, 2))

        def embed(self, x):              # x: (B, T, F)
            B, T, F = x.shape
            h = self.cnn(x.reshape(B * T, F).unsqueeze(1)).reshape(B, T, -1)
            o, _ = self.lstm(h)                      # (B, T, 2H)
            w = torch.softmax(self.attn(o), dim=1)   # (B, T, 1)
            return (o * w).sum(dim=1)                # (B, 2H)

        def forward(self, x):
            return self.head(self.embed(x))


def _train_torch(model, Xtr, ytr, epochs=12, bs=256, lr=1e-3, seed=0, verbose=False):
    torch.manual_seed(seed)
    dev = "cpu"
    model = model.to(dev)
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long)
    # class-weighted loss for the heavy imbalance
    n_pos = max(int(yt.sum()), 1); n_neg = max(len(yt) - n_pos, 1)
    wts = torch.tensor([1.0, n_neg / n_pos], dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=wts)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    dl = DataLoader(TensorDataset(Xt, yt), batch_size=bs, shuffle=True)
    model.train()
    for ep in range(epochs):
        tot = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward(); opt.step()
            tot += float(loss) * len(xb)
        if verbose:
            print(f"    epoch {ep+1}/{epochs} loss={tot/len(dl.dataset):.4f}")
    model.eval()
    return model


@torch.no_grad() if TORCH else (lambda f: f)
def _scores(model, X, bs=1024):
    out = []
    for i in range(0, len(X), bs):
        xb = torch.tensor(X[i:i + bs], dtype=torch.float32)
        out.append(torch.softmax(model(xb), dim=1)[:, 1].numpy())
    return np.concatenate(out) if out else np.empty(0)


@torch.no_grad() if TORCH else (lambda f: f)
def _embeddings(model, X, bs=1024):
    out = []
    for i in range(0, len(X), bs):
        xb = torch.tensor(X[i:i + bs], dtype=torch.float32)
        out.append(model.embed(xb).numpy())
    return np.concatenate(out) if out else np.empty(0)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def fit_cnn_svm(Xtr, ytr, Xte, seed=0, svm_subsample=20000, epochs=10):
    """Supervisor's reference: CNN feature extractor + RBF-SVM classifier."""
    if not TORCH:
        raise RuntimeError("PyTorch unavailable")
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    enc = CNNEncoder(Xtr.shape[1])
    # train the encoder with a temporary linear head (standard practice)
    head = nn.Sequential(enc, nn.Linear(32, 2))
    head = _train_torch(head, Xtr, ytr, epochs=epochs, seed=seed)

    with torch.no_grad():
        Etr = enc(torch.tensor(Xtr, dtype=torch.float32)).numpy()
        Ete = enc(torch.tensor(Xte, dtype=torch.float32)).numpy()

    # SVM on a bounded stratified subsample (kernel SVM is superlinear)
    rng = np.random.default_rng(seed)
    pos = np.where(ytr == 1)[0]
    neg = np.where(ytr == 0)[0]
    n_neg = min(len(neg), max(svm_subsample - len(pos), 1000))
    sel = np.concatenate([pos, rng.choice(neg, size=n_neg, replace=False)])
    svm = Pipeline([("sc", StandardScaler()),
                    ("clf", SVC(kernel="rbf", C=2.0, gamma="scale",
                                class_weight="balanced", random_state=seed))])
    svm.fit(Etr[sel], ytr[sel])
    score = svm.decision_function(Ete)
    pred = svm.predict(Ete)
    return pred, score, {"svm_train_samples": int(len(sel)), "embedding_dim": 32}


def fit_proposed_hybrid(Xtr_seq, ytr_seq, Xte_seq, Xtr_flat, Xte_flat,
                        seed=0, epochs=14):
    """Proposed: CNN-BiLSTM-attention embedding + gradient-boosted head."""
    if not TORCH:
        raise RuntimeError("PyTorch unavailable")
    from sklearn.ensemble import HistGradientBoostingClassifier

    net = CNNBiLSTMAttn(Xtr_seq.shape[2])
    net = _train_torch(net, Xtr_seq, ytr_seq, epochs=epochs, seed=seed)

    Etr = _embeddings(net, Xtr_seq)
    Ete = _embeddings(net, Xte_seq)
    # fuse the learned temporal embedding with the raw engineered features
    Ftr = np.hstack([Etr, Xtr_flat])
    Fte = np.hstack([Ete, Xte_flat])

    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                        random_state=seed)
    # class weighting via sample_weight
    n_pos = max(int(ytr_seq.sum()), 1); n_neg = max(len(ytr_seq) - n_pos, 1)
    sw = np.where(ytr_seq == 1, n_neg / n_pos, 1.0)
    gb.fit(Ftr, ytr_seq, sample_weight=sw)
    score = gb.predict_proba(Fte)[:, 1]
    pred = (score >= 0.5).astype(int)
    net_score = _scores(net, Xte_seq)
    return pred, score, {"embedding_dim": int(Etr.shape[1]),
                         "net_only_score": net_score}
