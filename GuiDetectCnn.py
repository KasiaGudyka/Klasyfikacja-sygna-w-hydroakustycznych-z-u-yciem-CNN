#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GUI for CNN-based detection on underwater acoustic scenes.

- Możesz wybrać model (.pt) wytrenowany w cnn

- Możesz wybrać katalog sceny (scene_<numer> z plikami H1, H2, H3,H4.wav, labels.npy).
- Dla każdego hydrofonu wyświetlany jest:
  1) wykres sygnału,
  2) wykres p (target),
  3) panel tekstowy z informacjami: peak, p, detections.

Układ:
    H1 (góra lewa)   |   H2 (góra prawa)
    H3 (dół lewa)    |   H4 (dół prawa)

Uruchom:
    python "GUICNN.py"
"""

from pathlib import Path
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, stft, decimate
from scipy.ndimage import uniform_filter1d

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import torch
import torch.nn as nn

# ======================================================================
# DSP parameters (muszą być zgodne z treningiem)
# ======================================================================

FS_ORIG = 250_000
FS = 50_000
BAND = (800, 10_000)
NFFT = 2048
NHOP = 512

WIN_S_DEFAULT = 0.10
HOP_S_DEFAULT = 0.05


# ======================================================================
# DSP helpers
# ======================================================================

def bandpass(x: np.ndarray, fs: int, lo: float, hi: float, order: int = 6) -> np.ndarray:
    """Prosty filtr pasmowy z delikatnym fade-in/out na końcach."""
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    fade = min(int(0.01 * fs), 1024)
    if fade > 0 and len(x) > 2 * fade:
        w = np.linspace(0, 1, fade, dtype=np.float32)
        x = x.copy()
        x[:fade] *= w
        x[-fade:] *= w[::-1]
    return sosfiltfilt(sos, x, padtype="odd")


def stft_logmag(x: np.ndarray, fs: int):
    """STFT + log-magnitude, ograniczone do pasma BAND."""
    f, t, Z = stft(
        x,
        fs=fs,
        nperseg=NFFT,
        noverlap=NFFT - NHOP,
        nfft=NFFT,
        boundary=None,
    )
    sel = (f >= BAND[0]) & (f <= BAND[1])
    S = np.log1p(np.abs(Z[sel])).astype(np.float32)
    return S, np.real(t)


def spec_windows(S: np.ndarray, win_frames: int, hop_frames: int):
    """Wycinanie okien (F x win_frames) przesuwanych co hop_frames."""
    F, T = S.shape
    idx = np.arange(0, max(0, T - win_frames + 1), hop_frames, dtype=int)
    if len(idx) == 0:
        return np.empty((0, F, win_frames), dtype=np.float32), np.array([], dtype=int)
    W = np.stack([S[:, i:i + win_frames] for i in idx], axis=0).astype(np.float32)
    return W, idx


def window_centers(tvec: np.ndarray, idx: np.ndarray, fs_cur: int, win_frames: int):
    """Środek czasowy okna (w sekundach)."""
    centers = []
    for k in idx:
        a = k
        b = min(k + win_frames - 1, len(tvec) - 1)
        centers.append(float(0.5 * (tvec[a] + tvec[b])))
    return np.array(centers) if len(centers) else np.array([])


# ======================================================================
# Fallback: DetectCNN
# ======================================================================

class DetectCNN(nn.Module):
    def __init__(self, C: int, F: int, T: int):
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
            feat = out.numel()
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat, 128), nn.ReLU(inplace=True),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        z = self.net(x)
        return self.head(z)


# ======================================================================
# Model loading – obsługa CNN
# ======================================================================

def load_model(model_path: str, device: str):
    """
    Wczytuje model zapisany przez train_detector_cnn.py.

    - odczytuje architekturę z ckpt['arch']: 'cnn',
    - korzysta z funkcji build_model z train_detector_cnn.py,
    - jeśli się nie uda, a arch='cnn', używa fallback SmallCNN.
    """
    ckpt = torch.load(model_path, map_location=device)
    C, F, T = ckpt["C"], ckpt["F"], ckpt["T"]
    arch = ckpt.get("arch", "cnn").lower()

    model = None
    try:
        import train_detection_cnn as trainer
        if hasattr(trainer, "build_model"):
            model = trainer.build_model(arch, C, F, T).to(device)
    except Exception:
        model = None

    if model is None:
        if arch != "cnn":
            raise RuntimeError(
                f"Checkpoint wskazuje architekturę '{arch}', "
                "ale nie udało się zbudować modelu z train_detector_cnn.py. "
                "Upewnij się, że ten plik znajduje się w tym samym katalogu co GUI."
            )
        model = DetectCNN(C, F, T).to(device)

    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    dsp_info = ckpt.get("dsp", {})
    dsp_info.setdefault("arch", arch)
    return model, (C, F, T), dsp_info


# ======================================================================
# Inference for one wav
# ======================================================================

def infer_one_wav(
    wavp: Path,
    model: nn.Module,
    device: str,
    *,
    thr: float = 0.5,
    smooth: int = 3,
    min_merge: float = 0.03,
    win_s: float = WIN_S_DEFAULT,
    hop_s: float = HOP_S_DEFAULT,
    model_T=None,
):
    """
    Uruchamia detekcję na jednym pliku WAV z jednego hydrofonu.
    Zwraca słownik z:
      - 'times': lista przedziałów detekcji,
      - 'probs': wektor p(target),
      - 'centers': czasy środków okien,
      - 'peak_time', 'peak_prob',
      - 'tvec', 'x' (czas i sygnał).
    """
    fs, x = wavfile.read(str(wavp))
    if x.dtype.kind in "iu":
        x = x.astype(np.float32) / (np.iinfo(x.dtype).max + (x.dtype.kind == "i"))
    else:
        x = x.astype(np.float32)

    fs_cur = FS
    if fs == FS_ORIG:
        x = decimate(x, int(FS_ORIG / FS), ftype="fir")
    else:
        fs_cur = fs

    x = bandpass(x, fs_cur, *BAND)
    S, tvec = stft_logmag(x, fs_cur)

    win_frames = max(8, int(round(win_s * fs_cur / NHOP)))
    hop_frames = max(4, int(round(hop_s * fs_cur / NHOP)))

    if model_T is not None and abs(win_frames - model_T) > 1:
        raise RuntimeError(
            f"WIN_S={win_s:.3f}s daje {win_frames} ramek, "
            f"a model oczekuje T={model_T}. Ustaw takie samo WIN_S jak w treningu."
        )

    W, idx = spec_windows(S, win_frames, hop_frames)
    if not len(W):
        return {
            "times": np.array([]),
            "probs": np.array([]),
            "centers": np.array([]),
            "peak_time": 0.0,
            "peak_prob": 0.0,
            "tvec": tvec,
            "x": x,
        }

    centers = window_centers(tvec, idx, fs_cur, win_frames)

    Win = W[:, None, :, :]  # dodaj kanał C=1
    m = Win.mean(axis=(2, 3), keepdims=True)
    s = Win.std(axis=(2, 3), keepdims=True) + 1e-8
    Wn = (Win - m) / s

    Xb = torch.from_numpy(Wn.astype(np.float32)).to(device)
    with torch.no_grad():
        logit = model(Xb)
        p = torch.sigmoid(logit).squeeze(1).cpu().numpy()

    if smooth > 1:
        p_s = uniform_filter1d(p, size=smooth, mode="nearest")
    else:
        p_s = p

    above = p_s >= thr
    det_times = []
    if above.any():
        in_run = False
        start_t = None
        for tc, flag in zip(centers, above):
            if flag and not in_run:
                in_run = True
                start_t = float(tc)
            elif not flag and in_run:
                end_t = float(tc)
                if (end_t - start_t) >= min_merge:
                    det_times.append((start_t, end_t))
                in_run = False
        if in_run and start_t is not None:
            end_t = float(centers[-1])
            if (end_t - start_t) >= min_merge:
                det_times.append((start_t, end_t))

    if p_s.size:
        peak_idx = int(np.argmax(p_s))
        peak_time = float(centers[peak_idx])
        peak_prob = float(p_s[peak_idx])
    else:
        peak_time = 0.0
        peak_prob = 0.0

    return {
        "times": np.array(det_times),
        "probs": p_s,
        "centers": centers,
        "peak_time": peak_time,
        "peak_prob": peak_prob,
        "tvec": tvec,
        "x": x,
    }


# ======================================================================
# GUI
# ======================================================================

class App(tk.Frame):
    def __init__(self, parent, *args, **kwargs):
        tk.Frame.__init__(self, parent, *args, **kwargs)

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = None
        self._model_path = None
        self._model_T = None

        self._thr = tk.DoubleVar(value=0.5)
        self._smooth = tk.IntVar(value=3)
        self._minmerge = tk.DoubleVar(value=0.03)
        self._win_s = tk.DoubleVar(value=WIN_S_DEFAULT)
        self._hop_s = tk.DoubleVar(value=HOP_S_DEFAULT)
        self._use_h = [tk.BooleanVar(value=True) for _ in range(4)]
        self._show_gt = tk.BooleanVar(value=True)

        self._scene_dir = None
        self._gt_intervals = []

        self._build_ui()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_ui(self):
        top = ttk.Frame(self)
        top.pack(side=tk.TOP, fill=tk.X, padx=8, pady=4)

        ttk.Label(top, text="Sprawdzenie mechanizmu detekcji dla wygenerowanych modeli.\nNależy podać model i scenę, a następnie wybrać parametry i liczbę hydrofonów.").grid(row=0, column=3, sticky="w")

        ttk.Label(top, text="Scena:").grid(row=1, column=0, sticky="w")
        self.scene_entry = ttk.Entry(top, width=60)
        self.scene_entry.grid(row=1, column=1, padx=4)
        ttk.Button(top, text=". . .", command=self.browse_scene).grid(row=1, column=2, padx=4)

        ttk.Label(top, text="Model (.pt):").grid(row=2, column=0, sticky="w")
        self.model_entry = ttk.Entry(top, width=60)
        self.model_entry.grid(row=2, column=1, padx=4)
        ttk.Button(top, text=". . .", command=self.browse_model).grid(row=2, column=2, padx=4)

        # Parametry
        params = ttk.Frame(top)
        params.grid(row=3, column=0, columnspan=3, sticky="w", pady=4)

        ttk.Label(params, text="Próg:").grid(row=0, column=0, sticky="w")
        ttk.Entry(params, width=6, textvariable=self._thr).grid(row=0, column=1, padx=4)

        ttk.Label(params, text="Smooth (N):").grid(row=0, column=2, sticky="w")
        ttk.Entry(params, width=6, textvariable=self._smooth).grid(row=0, column=3, padx=4)

        ttk.Label(params, text="Długość próbki [s]:").grid(row=0, column=4, sticky="w")
        ttk.Entry(params, width=8, textvariable=self._minmerge).grid(row=0, column=5, padx=4)

        params2 = ttk.Frame(top)
        params2.grid(row=4, column=0, columnspan=3, sticky="w", pady=4)

        ttk.Label(params2, text="Okno [s]:").grid(row=1, column=0, sticky="w")
        ttk.Entry(params2, width=8, textvariable=self._win_s).grid(row=1, column=1, padx=4)

        ttk.Label(params2, text="Krok [s]:").grid(row=1, column=2, sticky="w")
        ttk.Entry(params2, width=8, textvariable=self._hop_s).grid(row=1, column=3, padx=4)

        ttk.Label(params2, text="Należy przekopiować wartości z zakładki Train").grid(row=1, column=4, sticky="w", padx=8)

        params3 = ttk.Frame(top)
        params3.grid(row=5, column=0, columnspan=3, sticky="w", pady=4)
        ttk.Label(params3, text="Wybierz hydrofon/y:").grid(row=0, column=0, sticky="w", padx=8)

        for i in range(1, 5):
            ttk.Checkbutton(params3, text=f"H{i}", variable=self._use_h[i-1]).grid(row=0, column=i, sticky="w")

        ttk.Checkbutton(params3, text="Pokaż ground-truth", variable=self._show_gt).grid(row=0, column=5, sticky="w")

        self._run_button = ttk.Button(params3, text="Uruchom detekcję", command=self.run_detection_thread)
        self._run_button.grid(row=1, column=0, columnspan=2, pady=4, sticky="w")

        plot_frame = ttk.Frame(self)
        plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=4)

        self.fig = Figure(figsize=(13, 10), dpi=100)
        gs = self.fig.add_gridspec(
            6,
            2,
            height_ratios=[3, 2, 2, 3, 2, 2],
        )

        self.axes = []

        for i in range(4):
            col = i % 2
            row_offset = 0 if i < 2 else 3

            ax_sig = self.fig.add_subplot(gs[row_offset, col])
            ax_p = self.fig.add_subplot(gs[row_offset + 1, col], sharex=ax_sig)
            ax_info = self.fig.add_subplot(gs[row_offset + 2, col])
            ax_info.axis("off")

            self.axes.append((ax_sig, ax_p, ax_info))

        self.fig.subplots_adjust(hspace=0.7, wspace=0.35)

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    def _set_cursor(self, cursor_name: str):
        try:
            self.config(cursor=cursor_name)
            self.canvas.get_tk_widget().config(cursor=cursor_name)
        except tk.TclError:
            pass

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------
    def browse_model(self):
        p = filedialog.askopenfilename(
            title="Wybierz model .pt",
            filetypes=[("PyTorch model", "*.pt"), ("All files", "*.*")],
        )
        if p:
            self.model_entry.delete(0, tk.END)
            self.model_entry.insert(0, p)

    def browse_scene(self):
        p = filedialog.askdirectory(title="Wybierz katalog sceny (scene_XXXX)")
        if p:
            self.scene_entry.delete(0, tk.END)
            self.scene_entry.insert(0, p)
            self._scene_dir = Path(p)


    # ------------------------------------------------------------------
    # Uruchomienie wątku detekcji
    # ------------------------------------------------------------------

    def run_detection_thread(self):
        t = threading.Thread(target=self._run_detection, daemon=True)
        t.start()

    # ------------------------------------------------------------------
    # Detekcja
    # ------------------------------------------------------------------
    def _run_detection(self):
        results = {}
        gt_intervals = []
        error = None
        scene_dir = None

        try:
            model_path = self.model_entry.get().strip()
            scene_dir = self.scene_entry.get().strip()

            if not model_path or not Path(model_path).exists():
                error = "Wskaż prawidłowy plik modelu .pt"
                return
            if not scene_dir or not Path(scene_dir).exists():
                error = "Wskaż prawidłowy katalog sceny."
                return

            # Wczytanie modelu, jeśli zmieniła się ścieżka lub jeszcze jej nie ma
            if self._model is None or (model_path != self._model_path):
                model, (C, F, T), dsp_info = load_model(model_path, self._device)
                self._model = model
                self._model_T = int(T)
                self._model_path = model_path

            # Wczytaj GT (labels.npy) jeśli istnieje
            scene_path = Path(scene_dir)
            labels_path = scene_path / "labels.npy"
            if labels_path.exists():
                arr = np.load(str(labels_path), allow_pickle=True)
                if arr.size:
                    gt_intervals = [tuple(map(float, x)) for x in arr]

            win_s = float(self._win_s.get())
            hop_s = float(self._hop_s.get())

            # Zbierz pliki WAV dla wybranych hydrofonów
            for i in range(4):
                if not self._use_h[i].get():
                    continue
                wavp = scene_path / f"H{i+1}.wav"
                if not wavp.exists():
                    continue

                res = infer_one_wav(
                    wavp,
                    self._model,
                    self._device,
                    thr=float(self._thr.get()),
                    smooth=int(self._smooth.get()),
                    min_merge=float(self._minmerge.get()),
                    win_s=win_s,
                    hop_s=hop_s,
                    model_T=self._model_T,
                )
                results[i] = res

        except Exception as e:
            error = str(e)
        finally:
            # UI updates must happen on the main thread.
            self.after(0, self._finish_detection, results, gt_intervals, error, scene_dir)

    def _finish_detection(self, results, gt_intervals, error, scene_dir):

        if error:
            messagebox.showerror("Błąd", error)
            return

        if scene_dir is not None:
            self._scene_dir = Path(scene_dir)

        self._gt_intervals = gt_intervals

        if not results:
            messagebox.showinfo(
                "Info",
                "Brak danych do detekcji (sprawdź pliki H1..H4.wav i wybór hydrofonów).",
            )
            return

        self._plot_results(results)

    # ------------------------------------------------------------------
    # Rysowanie wyników
    # ------------------------------------------------------------------
    def _plot_results(self, results):
        try:
            for i in range(4):
                ax_sig, ax_p, ax_info = self.axes[i]
                ax_sig.clear()
                ax_p.clear()
                ax_info.clear()
                ax_info.axis("off")

                if i not in results:
                    ax_sig.set_title(f"H{i+1} (brak danych)")
                    continue

                res = results[i]
                x = res["x"]
                t_sig = np.arange(len(x)) / FS

                # sygnał
                ax_sig.plot(t_sig, x)
                ax_sig.set_title(f"H{i+1} - sygnał")
                ax_sig.set_ylabel("Amplituda")

                # p(target)
                if res["probs"].size and res["centers"].size:
                    ax_p.plot(res["centers"], res["probs"])
                ax_p.set_title("p(target)", pad=6)
                ax_p.set_xlabel("Czas [s]")
                ax_p.set_ylabel("p")

                # ground-truth (jeśli jest)
                if self._show_gt.get() and self._gt_intervals:
                    for (a, b) in self._gt_intervals:
                        ax_sig.axvspan(a, b, color="green", alpha=0.14)
                        ax_p.axvspan(a, b, color="green", alpha=0.14)

                # Tekst w panelu info (pod p(target))
                dets = res["times"].tolist() if isinstance(res["times"], np.ndarray) and res["times"].size else []
                gt_txt = self._gt_intervals if self._gt_intervals else "---"

                txt = (
                    f"H{i+1}:\n"
                    f"peak={res['peak_time']:.4f}s\n"
                    f"p={res['peak_prob']:.3f}\n"
                    f"detections={dets}\n"
                    f"GT={gt_txt}"
                )
                ax_info.text(
                    0.0,
                    0.9,
                    txt,
                    transform=ax_info.transAxes,
                    va="top",
                    ha="left",
                    family="monospace",
                    fontsize=9,
                    bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
                )

            self.canvas.draw()
        except Exception as e:
            messagebox.showerror("Błąd", str(e))


if __name__ == "__main__":
    app = App()
    app.mainloop()
