# =============================================
# FILE: train_detection_cnn.py
# =============================================
#!/usr/bin/env python3
"""
Supervised detector training (CNN) on labeled scenes.

Architektura cnn jest prosta, ale można ją rozbudować (np. ResNet, EfficientNet) — wystarczy dodać opcję w build_model() i GUI.

Data layout (per scene):
  scene_<numer>/
    H1.wav ... H4.wav
    labels.npy      # list of [start, end] in seconds; [] for background-only
    meta.json       # optional metadata (ignored if missing)

Labeling rule: a spectrogram window is POSITIVE (1) if its CENTER time t_c
falls inside any [start, end] interval; otherwise NEGATIVE (0).

Wywołanie bez użycia GUI:
  python train_detector_cnn.py --data labeled_data --epochs 2 --batch 128 --lr 1e-3 --out cnn.pt --model cnn --log-csv log.csv

"""
import argparse
from pathlib import Path
import json
import math
import csv
import numpy as np
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, stft, decimate

import matplotlib.pyplot as plt

try:
    from sklearn.metrics import roc_auc_score
    _HAS_SK = True
except Exception:
    _HAS_SK = False

# ---- DSP params (keep in sync with detection / GUI) ----
FS_ORIG = 250_000
FS      = 50_000
BAND    = (800, 10_000)
NFFT    = 2048
NHOP    = 512
WIN_S   = 0.10       # domyślnie 100 ms (GUI może to nadpisać)
HOP_S   = 0.05       # domyślnie 50 ms

# ---- DSP helpers ----
def bandpass(x, fs, lo, hi, order=6):
    sos = butter(order, [lo, hi], btype='band', fs=fs, output='sos')
    fade = min(int(0.01*fs), 1024)
    if fade > 0 and len(x) > 2*fade:
        w = np.linspace(0, 1, fade, dtype=np.float32)
        x = x.copy()
        x[:fade]  *= w
        x[-fade:] *= w[::-1]
    return sosfiltfilt(sos, x, padtype='odd')

def stft_logmag(x, fs):
    f, t, Z = stft(x, fs=fs, nperseg=NFFT, noverlap=NFFT-NHOP, nfft=NFFT, boundary=None)
    sel = (f >= BAND[0]) & (f <= BAND[1])
    S = np.log1p(np.abs(Z[sel])).astype(np.float32)
    return S, np.real(t)

def spec_windows(S: np.ndarray, win_frames: int, hop_frames: int) -> Tuple[np.ndarray, np.ndarray]:
    F, T = S.shape
    idx = np.arange(0, max(0, T - win_frames + 1), hop_frames, dtype=int)
    if len(idx) == 0:
        return np.empty((0, F, win_frames), dtype=np.float32), np.array([], dtype=int)
    W = np.stack([S[:, i:i+win_frames] for i in idx], axis=0).astype(np.float32)
    return W, idx

def window_centers(tvec: np.ndarray, idx: np.ndarray, fs_cur: int) -> np.ndarray:
    win_frames = max(8, int(round(WIN_S * fs_cur / NHOP)))
    centers = []
    for k in idx:
        a = k
        b = min(k + win_frames - 1, len(tvec) - 1)
        centers.append(float(0.5*(tvec[a] + tvec[b])))
    return np.array(centers) if len(centers) else np.array([])

# ---- Dataset ----
class LabeledWindows(Dataset):
    def __init__(self, root: str, use_channels=(1,2,3,4)):
        self.samples = []  # list of (Win[ CxFxT ], label)
        rootp = Path(root)
        scenes = sorted([p for p in rootp.glob('scene_*') if p.is_dir()])
        if not scenes:
            raise RuntimeError(f"No scenes in {rootp}")
        for sc in scenes:
            labels = []
            npy = sc / 'labels.npy'
            if npy.exists():
                arr = np.load(str(npy), allow_pickle=True)
                labels = [tuple(map(float, x)) for x in arr] if arr.size else []
            # process each requested hydrophone
            for ch in use_channels:
                wavp = sc / f'H{ch}.wav'
                if not wavp.exists():
                    continue
                fs, x = wavfile.read(str(wavp))
                if x.dtype.kind in 'iu':
                    x = x.astype(np.float32) / (np.iinfo(x.dtype).max + (x.dtype.kind=='i'))
                else:
                    x = x.astype(np.float32)
                fs_cur = FS
                if fs == FS_ORIG:
                    x = decimate(x, int(FS_ORIG/FS), ftype='fir')
                else:
                    fs_cur = fs
                x = bandpass(x, fs_cur, *BAND)
                S, tvec = stft_logmag(x, fs_cur)
                win_frames = max(8, int(round(WIN_S * fs_cur / NHOP)))
                hop_frames = max(4, int(round(HOP_S * fs_cur / NHOP)))
                W, idx = spec_windows(S, win_frames, hop_frames)
                if not len(W):
                    continue
                centers = window_centers(tvec, idx, fs_cur)
                # label per window
                y = np.zeros(len(W), dtype=np.float32)
                for (a, b) in labels:
                    y = ((centers >= a) & (centers <= b)).astype(np.float32)
                # z-normalize per-window, add channel dim
                Win = W[:, None, :, :]
                m = Win.mean(axis=(2,3), keepdims=True)
                s = Win.std(axis=(2,3), keepdims=True) + 1e-8
                Wn = (Win - m)/s
                for i in range(len(Wn)):
                    self.samples.append((Wn[i], y[i]))
        if not self.samples:
            raise RuntimeError("Empty dataset — check data path.")
        # cache shapes
        self.C = self.samples[0][0].shape[0]
        self.F = self.samples[0][0].shape[1]
        self.T = self.samples[0][0].shape[2]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        x, y = self.samples[i]
        return torch.from_numpy(x.astype(np.float32)), torch.tensor([y], dtype=torch.float32)

# ---- MODELE ----

class TrainCNN(nn.Module):
    def __init__(self, C, F, T):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(C, 16, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.ReLU(inplace=True),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, C, F, T)
            out = self.net(dummy)
            feat = out.shape[1]*out.shape[2]*out.shape[3]
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat, 128), nn.ReLU(inplace=True),
            nn.Linear(128, 1)
        )
    def forward(self, x):
        z = self.net(x)
        logit = self.head(z)
        return logit

def build_model(arch: str, C: int, F: int, T: int) -> nn.Module:
    arch = (arch or "cnn").lower()
    if arch == "cnn":
        return TrainCNN(C, F, T)
    else:
        print(f"[WARN] Nieznana architektura '{arch}', używam 'cnn'.")
        return TrainCNN(C, F, T)

# ---- Eval ----
@torch.no_grad()
def eval_epoch(model, dl, device):
    model.eval()
    BCE = nn.BCEWithLogitsLoss(reduction='sum')
    tot_loss = 0.0
    n = 0
    all_p = []
    all_y = []
    for xb, yb in dl:
        xb = xb.to(device)
        yb = yb.to(device)
        logit = model(xb)
        loss = BCE(logit, yb)
        tot_loss += float(loss.item())
        n += len(xb)
        p = torch.sigmoid(logit).squeeze(1).detach().cpu().numpy()
        all_p.append(p)
        all_y.append(yb.squeeze(1).detach().cpu().numpy())
    if n == 0:
        return math.inf, 0.0, 0.0
    p = np.concatenate(all_p) if all_p else np.array([])
    y = np.concatenate(all_y) if all_y else np.array([])
    acc = float(((p >= 0.5).astype(np.float32) == y).mean()) if p.size else 0.0
    if _HAS_SK and (len(np.unique(y)) > 1):
        try:
            auroc = float(roc_auc_score(y, p))
        except Exception:
            auroc = 0.0
    else:
        auroc = 0.0
    return tot_loss / n, acc, auroc

# ---- Zapis wykresu ----
def save_curves(history, png_path: Path, title: str = "Training Progress"):
    epochs = history["epoch"]
    tr_loss = history["train_loss"]
    va_loss = history["val_loss"]
    va_acc  = history["val_acc"]

    if not epochs:
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

    # Accuracy (górny)
    ax1.plot(epochs, [a*100.0 for a in va_acc], label="Val Accuracy")
    ax1.set_ylabel("Accuracy [%]")
    ax1.set_title(title)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right")

    # Loss (dolny)
    ax2.plot(epochs, tr_loss, label="Train loss")
    ax2.plot(epochs, va_loss, label="Val loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

# ---- Train ----
def train(args, cb=None):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    arch = getattr(args, "model", "cnn").lower()
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Architektura: {arch}")
    print(f"[INFO] WIN_S={WIN_S:.3f}s, HOP_S={HOP_S:.3f}s")

    ds = LabeledWindows(args.data)
    C, F, T = ds.C, ds.F, ds.T

    # split (simple window-level split)
    n_val = int(0.15 * len(ds))
    n_train = len(ds) - n_val
    g = torch.Generator().manual_seed(123)
    ds_tr, ds_va = random_split(ds, [n_train, n_val], generator=g)

    # class weights
    y_all = np.array([float(ds[i][1].item()) for i in range(len(ds))])
    pos = max(1.0, y_all.sum())
    neg = max(1.0, len(y_all) - pos)
    w_pos = neg/(pos+neg)
    w_neg = pos/(pos+neg)
    cls_weights = torch.tensor([w_neg if t < 0.5 else w_pos for t in y_all], dtype=torch.float32)

    def make_loader(split):
        if split is ds_tr:
            sampler_weights = [cls_weights[i].item() for i in split.indices]
            sampler = torch.utils.data.WeightedRandomSampler(
                sampler_weights,
                num_samples=len(split.indices),
                replacement=True
            )
            return DataLoader(split, batch_size=args.batch, sampler=sampler, num_workers=0)
        else:
            return DataLoader(split, batch_size=args.batch, shuffle=False, num_workers=0)

    dl_tr = make_loader(ds_tr)
    dl_va = make_loader(ds_va)

    model = build_model(arch, C, F, T).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    bce = nn.BCEWithLogitsLoss()

    best = {
        'val_loss': math.inf,
        'epoch': 0,
        'state_dict': None,
        'metrics': {}
    }

    # historia do wykresów i CSV
    history = {
        "epoch":      [],
        "train_loss": [],
        "val_loss":   [],
        "val_acc":    [],
        "val_auroc":  [],
    }

    for ep in range(1, args.epochs+1):
        model.train()
        run_loss = 0.0
        n = 0
        for xb, yb in dl_tr:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            logit = model(xb)
            loss = bce(logit, yb)
            loss.backward()
            opt.step()
            run_loss += float(loss.item()) * len(xb)
            n += len(xb)
        tr_loss = run_loss / max(1, n)
        va_loss, va_acc, va_auc = eval_epoch(model, dl_va, device)
        print(f"[Epoch {ep:03d}] train={tr_loss:.4f}  val={va_loss:.4f}  acc={va_acc:.3f}  auroc={va_auc:.3f}")

        # aktualizacja historii
        history["epoch"].append(ep)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["val_auroc"].append(va_auc)

        # callback do GUI
        if cb is not None:
            try:
                cb(ep, tr_loss, va_loss, va_acc, va_auc)
            except Exception as e:
                print(f"[WARN] callback error: {e}")

        # --- ZAPIS MODELU PO KAŻDEJ EPOCE ---
        try:
            base_path = Path(args.out)
            stem = base_path.with_suffix('').name
            out_dir = base_path.parent
            ep_path = out_dir / f"{stem}_ep{ep:03d}.pt"

            ckpt_ep = {
                'state_dict': model.state_dict(),
                'C': C, 'F': F, 'T': T,
                'arch': arch,
                'dsp': {
                    'FS_ORIG': FS_ORIG,
                    'FS': FS,
                    'BAND': BAND,
                    'NFFT': NFFT,
                    'NHOP': NHOP,
                    'WIN_S': WIN_S,
                    'HOP_S': HOP_S
                },
                'metrics': {
                    'epoch': ep,
                    'train_loss': tr_loss,
                    'val_loss': va_loss,
                    'val_acc': va_acc,
                    'val_auroc': va_auc
                }
            }

            torch.save(ckpt_ep, ep_path)
            print(f"[INFO] Saved epoch checkpoint: {ep_path}")
        except Exception as e:
            print(f"[WARN] Could not save epoch checkpoint (ep={ep}): {e}")


        # best model (po val_loss)
        if va_loss < best['val_loss']:
            best.update({'val_loss': va_loss, 'epoch': ep, 'state_dict': model.state_dict(),
                         'metrics': {'val_acc': va_acc, 'val_auroc': va_auc, 'train_loss': tr_loss}})

    # save model
    if best['state_dict'] is None:
        best['state_dict'] = model.state_dict()
    ckpt = {
        'state_dict': best['state_dict'],
        'C': C, 'F': F, 'T': T,
        'arch': arch,
        'dsp': {'FS_ORIG': FS_ORIG, 'FS': FS, 'BAND': BAND, 'NFFT': NFFT,
                'NHOP': NHOP, 'WIN_S': WIN_S, 'HOP_S': HOP_S},
        'metrics': best['metrics'], 'best_epoch': best['epoch']
    }
    torch.save(ckpt, args.out)
    print('Saved model to:', args.out)

    # --- zapis CSV ---
    log_csv = getattr(args, "log_csv", None)
    if log_csv is None or log_csv == "":
        log_csv = str(Path(args.out).with_suffix(".csv"))
    log_csv = Path(log_csv)
    try:
        with open(log_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "train_loss", "val_loss", "val_acc", "val_auroc"])
            for i in range(len(history["epoch"])):
                w.writerow([
                    history["epoch"][i],
                    history["train_loss"][i],
                    history["val_loss"][i],
                    history["val_acc"][i],
                    history["val_auroc"][i],
                ])
        print("Saved training log CSV to:", log_csv)
    except Exception as e:
        print("[WARN] could not save CSV:", e)

    # --- zapis wykresu PNG ---
    png_path = Path(args.out).with_suffix(".png")
    try:
        save_curves(history, png_path, title=f"Training Progress ({Path(args.out).name}, arch={arch})")
        print("Saved training curves PNG to:", png_path)
    except Exception as e:
        print("[WARN] could not save PNG:", e)

    return history

# ---- CLI ----
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=str, required=True)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--out', type=str, default='best_cnn.pt')
    ap.add_argument('--log-csv', type=str, default=None,
                    help="ścieżka do pliku CSV z historią treningu (domyślnie: out z rozszerzeniem .csv)")
    ap.add_argument('--model', type=str, default='cnn',
                    help="architektura: cnn")
    args = ap.parse_args()
    train(args)
