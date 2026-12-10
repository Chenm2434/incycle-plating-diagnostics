# In-cycle self-referencing model and the four comparative methods.
from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SVD_RANK = 3
RIDGE_LAMBDA = 2e-2

SEED = 2026
LR = 2e-3
WEIGHT_DECAY = 1e-2
BATCH_SIZE = 128
MAX_EPOCHS = 100
PATIENCE = 15
VAL_FRAC = 0.15
VAL_MIN = 30

# Zero-sum local stage-contrast weights across late-CC (3.95-4.20 V, 25 bins)
# and CV relaxation (1.95C-0.25C, 14 bands)
W_LATE_CC = np.zeros(25, dtype=np.float64)
W_LATE_CC[0:8] = -0.5 / 8.0      # 3.95-4.03 V lower flank
W_LATE_CC[8:19] = +1.0 / 11.0    # 4.03-4.14 V peak zone
W_LATE_CC[19:25] = -0.5 / 6.0    # 4.14-4.20 V upper flank

W_CV = np.zeros(14, dtype=np.float64)
W_CV[0:7] = +0.5 / 7.0           # 1.95-1.35C initial CV decay
W_CV[7:12] = -1.0 / 5.0          # 1.35-0.525C mid-CV stripping dip
W_CV[12:14] = +0.5 / 2.0         # 0.525-0.25C late-CV tail


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def causal_cv_weights(cutoff_node: int) -> np.ndarray:
    """Zero-sum CV contrast weights truncated causally at specific-current node `cutoff_node`."""
    if cutoff_node == 14:
        return W_CV.copy()
    w = np.zeros(14, dtype=np.float64)
    if cutoff_node <= 12:
        w[0:7] = +1.0 / 7.0
        w[7:cutoff_node] = -1.0 / float(cutoff_node - 7)
    elif cutoff_node == 13:
        w[0:7] = +0.5 / 7.0
        w[7:12] = -1.0 / 5.0
        w[12:13] = +0.5 / 1.0
    else:
        raise ValueError(f"Unsupported CV cutoff node index: {cutoff_node}")
    return w


def _standardize_stage_contrasts(
    r_train: np.ndarray,
    r_test: np.ndarray,
    w_cc: np.ndarray = W_LATE_CC,
    w_cv: np.ndarray = W_CV,
) -> np.ndarray:
    s_cc_tr = r_train[:, :25] @ w_cc
    s_cv_tr = r_train[:, 25:] @ w_cv
    mu_cc, sd_cc = float(s_cc_tr.mean()), max(float(s_cc_tr.std(ddof=1)), 1e-9)
    mu_cv, sd_cv = float(s_cv_tr.mean()), max(float(s_cv_tr.std(ddof=1)), 1e-9)

    z_cc_te = (r_test[:, :25] @ w_cc - mu_cc) / sd_cc
    z_cv_te = (r_test[:, 25:] @ w_cv - mu_cv) / sd_cv
    return np.maximum(z_cc_te, z_cv_te)


class InCycleSelfReferencing:
    """Closed-form linear model fitted on plating-free cycles only.

    Early-CC shifts are projected on their leading SVD modes and mapped to the expected
    high-voltage shifts; the residual is read out with zero-sum stage contrasts.
    """

    def __init__(self, rank: int = SVD_RANK, ridge: float = RIDGE_LAMBDA):
        self.rank = rank
        self.ridge = ridge

    def fit(self, x_early: np.ndarray, x_high_v: np.ndarray) -> "InCycleSelfReferencing":
        self.x_early, self.x_high_v = x_early, x_high_v
        self.rms_f = np.maximum(np.sqrt((x_early ** 2).mean(axis=0)), 1e-9).astype(np.float64)
        self.rms_r = np.maximum(np.sqrt((x_high_v ** 2).mean(axis=0)), 1e-9).astype(np.float64)
        f_tr = x_early / self.rms_f
        r_tr = x_high_v / self.rms_r

        _, _, vt = np.linalg.svd(f_tr, full_matrices=False)
        self.V = vt[:self.rank].T.astype(np.float64)
        self.B = np.linalg.lstsq(f_tr @ self.V, r_tr, rcond=None)[0].astype(np.float64)
        return self

    def score(
        self,
        x_early_test: np.ndarray,
        x_high_v_test: np.ndarray,
        start_cut: int = 0,
        cv_cut_node: int = 14,
    ) -> np.ndarray:
        """Score held-out cycles; start_cut masks the first CC bins (partial charging) without refitting V or B."""
        mask = np.ones(self.x_early.shape[1], dtype=np.float64)
        if start_cut > 0:
            mask[:start_cut] = 0.0

        vm = self.V * mask[:, None]
        gram_inv = np.linalg.inv(vm.T @ vm + self.ridge * np.eye(self.V.shape[1], dtype=np.float64))
        proj = vm @ gram_inv

        yhat_tr = (((self.x_early / self.rms_f) * mask[None, :]) @ proj @ self.B) * self.rms_r
        yhat_te = (((x_early_test / self.rms_f) * mask[None, :]) @ proj @ self.B) * self.rms_r

        res_tr = self.x_high_v - yhat_tr
        res_te = x_high_v_test - yhat_te
        sd_h = np.maximum(np.sqrt((res_tr ** 2).mean(axis=0)), 1e-9)

        w_cv = causal_cv_weights(cv_cut_node)
        return _standardize_stage_contrasts(res_tr / sd_h, res_te / sd_h, w_cc=W_LATE_CC, w_cv=w_cv)


def score_unreferenced(
    x_high_v_train: np.ndarray,
    x_high_v_test: np.ndarray,
) -> np.ndarray:
    """Unreferenced baseline (y_hat_R = 0) using the same stage-contrast readout."""
    rms_r = np.maximum(np.sqrt((x_high_v_train ** 2).mean(axis=0)), 1e-9).astype(np.float64)
    return _standardize_stage_contrasts(x_high_v_train / rms_r, x_high_v_test / rms_r)


def high_voltage_ica_shift(dqdv_hv: np.ndarray, dqdv_hv_ref: np.ndarray) -> np.ndarray:
    """3-point smoothed high-voltage (4.00-4.19 V) dQ/dV peak height shift relative to c_ref."""
    n_bins = dqdv_hv.shape[1]
    sm_cur = np.column_stack([
        dqdv_hv[:, [max(i - 1, 0), i, min(i + 1, n_bins - 1)]].mean(axis=1)
        for i in range(n_bins)
    ])
    sm_ref = np.column_stack([
        dqdv_hv_ref[:, [max(i - 1, 0), i, min(i + 1, n_bins - 1)]].mean(axis=1)
        for i in range(n_bins)
    ])
    return sm_cur.max(axis=1) - sm_ref.max(axis=1)


class Conv1DAutoencoder(nn.Module):
    """Unsupervised 1D convolutional autoencoder conditioned on standardized charging rate."""

    def __init__(self, d_in: int = 70, d_lat: int = 8):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.Tanh(),
            nn.Conv1d(16, 8, kernel_size=5, padding=2),
            nn.Tanh(),
            nn.Flatten(),
            nn.Linear(8 * d_in, d_lat),
        )
        self.dec = nn.Sequential(
            nn.Linear(d_lat + 1, 32),
            nn.Tanh(),
            nn.Linear(32, d_in),
        )

    def forward(self, x_seq: torch.Tensor, c_norm: torch.Tensor) -> torch.Tensor:
        z = self.enc(x_seq.unsqueeze(1))
        return self.dec(torch.cat([z, c_norm], dim=1))


class SupervisedConv1DCNN(nn.Module):
    """Supervised 1D convolutional classifier trained on full charging features and C-rate."""

    def __init__(self, seq_len: int = 70):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 24, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(24, 24, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(24, 16, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        flat_d = 16 * (seq_len // 4)
        self.fc = nn.Sequential(
            nn.Linear(flat_d, 24),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(24, 1),
        )

    def forward(self, x_seq: torch.Tensor, c_norm: torch.Tensor) -> torch.Tensor:
        c_ch = c_norm.expand(-1, x_seq.shape[1])
        inp = torch.stack([x_seq, c_ch], dim=1)
        return self.fc(self.net(inp).flatten(1)).squeeze(1)


def _split_train_val_indices(n_samples: int, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    perm = np.random.RandomState(seed).permutation(n_samples)
    n_val = max(int(VAL_FRAC * n_samples), VAL_MIN)
    return perm[n_val:], perm[:n_val]


def train_autoencoder_fold(
    x_train_unplated: np.ndarray,
    c_rate_train_unplated: np.ndarray,
    device: torch.device,
    seed: int = SEED,
) -> dict:
    """Train Conv1DAutoencoder solely on plating-free cycles of the 21 training cells."""
    set_seed(seed)
    tr_i, va_i = _split_train_val_indices(len(x_train_unplated), seed=seed)
    rms = np.maximum(np.sqrt((x_train_unplated[tr_i] ** 2).mean(axis=0)), 1e-9).astype(np.float32)
    c_mu = float(np.mean(c_rate_train_unplated))
    c_sd = max(float(np.std(c_rate_train_unplated)), 1e-6)
    c_norm = ((c_rate_train_unplated - c_mu) / c_sd)[:, None].astype(np.float32)

    x_tr = torch.tensor((x_train_unplated[tr_i] / rms).astype(np.float32), device=device)
    c_tr = torch.tensor(c_norm[tr_i], device=device)
    x_va = torch.tensor((x_train_unplated[va_i] / rms).astype(np.float32), device=device)
    c_va = torch.tensor(c_norm[va_i], device=device)

    model = Conv1DAutoencoder(x_train_unplated.shape[1], d_lat=8).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val, best_state, wait = 1e9, None, 0
    for _ in range(MAX_EPOCHS):
        model.train()
        order = torch.randperm(len(x_tr), device=device)
        for i in range(0, len(x_tr), BATCH_SIZE):
            b = order[i:i + BATCH_SIZE]
            loss = F.mse_loss(model(x_tr[b], c_tr[b]), x_tr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(F.mse_loss(model(x_va, c_va), x_va).item())
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()
    x_all_tr = torch.tensor((x_train_unplated / rms).astype(np.float32), device=device)
    c_all_tr = torch.tensor(c_norm, device=device)
    with torch.no_grad():
        err_tr = (x_all_tr - model(x_all_tr, c_all_tr)).cpu().numpy()
    sd_h = np.maximum(np.sqrt((err_tr ** 2).mean(axis=0)), 1e-9).astype(np.float64)

    return {
        "state_dict": best_state,
        "rms": rms,
        "c_mu": c_mu,
        "c_sd": c_sd,
        "sd_h": sd_h,
    }


def predict_autoencoder_fold(
    ckpt: dict,
    x_test: np.ndarray,
    c_rate_test: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    model = Conv1DAutoencoder(x_test.shape[1], d_lat=8).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    xt = torch.tensor((x_test / ckpt["rms"]).astype(np.float32), device=device)
    ct = torch.tensor(((c_rate_test[:, None] - ckpt["c_mu"]) / ckpt["c_sd"]).astype(np.float32), device=device)
    with torch.no_grad():
        err = (xt - model(xt, ct)).cpu().numpy()
    return np.sqrt(((err / ckpt["sd_h"]) ** 2).mean(axis=1)).astype(np.float64)


def train_supervised_cnn_fold(
    x_train: np.ndarray,
    c_rate_train: np.ndarray,
    y_train: np.ndarray,
    device: torch.device,
    seed: int = SEED,
) -> dict:
    """Train SupervisedConv1DCNN on all cycles (including plated labels) of the 21 training cells."""
    set_seed(seed)
    tr_i, va_i = _split_train_val_indices(len(x_train), seed=seed)
    mu = x_train[tr_i].mean(axis=0).astype(np.float32)
    sd = np.maximum(x_train[tr_i].std(axis=0), 1e-6).astype(np.float32)
    c_mu = float(np.mean(c_rate_train))
    c_sd = max(float(np.std(c_rate_train)), 1e-6)
    c_norm = ((c_rate_train - c_mu) / c_sd)[:, None].astype(np.float32)

    x_tr = torch.tensor(((x_train[tr_i] - mu) / sd).astype(np.float32), device=device)
    c_tr = torch.tensor(c_norm[tr_i], device=device)
    y_tr = torch.tensor(y_train[tr_i].astype(np.float32), device=device)

    x_va = torch.tensor(((x_train[va_i] - mu) / sd).astype(np.float32), device=device)
    c_va = torch.tensor(c_norm[va_i], device=device)
    y_va = torch.tensor(y_train[va_i].astype(np.float32), device=device)

    pos_w_val = float((y_train[tr_i] == 0).sum()) / max(float((y_train[tr_i] == 1).sum()), 1.0)
    pos_w = torch.tensor([pos_w_val], dtype=torch.float32, device=device)

    model = SupervisedConv1DCNN(x_train.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val, best_state, wait = 1e9, None, 0
    for _ in range(MAX_EPOCHS):
        model.train()
        order = torch.randperm(len(x_tr), device=device)
        for i in range(0, len(x_tr), BATCH_SIZE):
            b = order[i:i + BATCH_SIZE]
            loss = F.binary_cross_entropy_with_logits(model(x_tr[b], c_tr[b]), y_tr[b], pos_weight=pos_w)
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(F.binary_cross_entropy_with_logits(model(x_va, c_va), y_va, pos_weight=pos_w).item())
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    return {
        "state_dict": best_state,
        "mu": mu,
        "sd": sd,
        "c_mu": c_mu,
        "c_sd": c_sd,
    }


def predict_supervised_cnn_fold(
    ckpt: dict,
    x_test: np.ndarray,
    c_rate_test: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    model = SupervisedConv1DCNN(x_test.shape[1]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    xt = torch.tensor(((x_test - ckpt["mu"]) / ckpt["sd"]).astype(np.float32), device=device)
    ct = torch.tensor(((c_rate_test[:, None] - ckpt["c_mu"]) / ckpt["c_sd"]).astype(np.float32), device=device)
    with torch.no_grad():
        return model(xt, ct).cpu().numpy().astype(np.float64)
