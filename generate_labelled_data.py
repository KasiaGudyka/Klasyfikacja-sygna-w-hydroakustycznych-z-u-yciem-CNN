#!/usr/bin/env python3
"""
generate_labelled_data.py

Program generujący dane do uczenia detekcji celu. Zawiera następujące funkcje:
- Wybrany przez użytkownika czas trwania scen (np. ~0.5–1.0 s).
- W każdej scenie generowane jest tło oraz (opcjonalnie) pojedynczy epizod celu.
- labels.npy zawiera oznaczone za pomocą flaf start i end pojawienie się celu w scenie.


Generowana struktura katalogów:
labelled_dataset/
    scene_0000/
      H1.wav ... H4.wav
      labels.npy
      meta.json

Wywołanie bez użycia GUI:
  python generate_labelled_data.py --out labelled_dataset --n 3000 --p-target 0.6 --amp-min 0.08 --amp-max 0.60
"""

import os
import json
import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from SimZopBsp import (
    HydroStruct,
    SubmStruct,
    gen_sign_source,
    calc_paths,
    gen_sign_hydro,
)


# ------------------ PARAMETRY GLOBALNE ------------------

FS_KHZ = 250.0                 # jak w SimZopBsp
FS = int(FS_KHZ * 1000.0)      # 250 kHz

# Zakres losowania czasu trwania epizodu celu
TP_MIN = 0.04    # 40 ms
TP_MAX = 0.20    # 200 ms

# Zakres długości całej sceny
SCENE_T_MIN = 0.6   # s
SCENE_T_MAX = 1.0   # s

# Zakres SNR celu względem tła [dB]
SNR_MIN_DB = -6.0
SNR_MAX_DB = 12.0


def random_hydro_geometry(rng: np.random.Generator) -> HydroStruct:
    """
    Losuje położenie źródła w obszarze mniej więcej w środku kwadratu hydrofonów.
    Hydrofony zostawiamy, jak miałeś: kwadrat 100x100 m.
    """
    # Hydrofony – stałe położenie, tworzą kwadrat 100x100 m, na wysokości -4 m.
    H1 = np.array([0,   50, -4.0], dtype=float)
    H2 = np.array([50,   0, -4.0], dtype=float)
    H3 = np.array([100, 50, -4.0], dtype=float)
    H4 = np.array([50, 100, -4.0], dtype=float)

    # Cel w środku obszaru z lekką losowością
    Sx = rng.uniform(30.0, 70.0)
    Sy = rng.uniform(30.0, 70.0)
    Sz = -4.0

    Hydro = HydroStruct(
        S1=np.array([Sx, Sy, Sz], dtype=float),
        H1=H1,
        H2=H2,
        H3=H3,
        H4=H4,
        Bs=-25.0,
        AC=np.array([0.9, 0.9], dtype=float),
        Vs=1500.0,
        TL=1.0,
    )
    return Hydro


def make_subm_target(rng: np.random.Generator, amp_target: float, Tp: float) -> SubmStruct:
    """
    Parametry źródła celu:
    - wieloton 1.0–2.0 kHz,
    - stałe amplitudy (skalowane przez amp_target),
    - losowe wzmocnienie toru AM (wpływa na szum w gen_sign_source),
    - czas trwania Tp.
    """
    TF = np.linspace(1.0, 2.0, 11, dtype=float)   # kHz
    TA = np.full_like(TF, amp_target, dtype=float)

    AM = float(rng.uniform(20.0, 40.0))           # dB
    RD = np.array([
        rng.integers(5, 15),      # liczba zakłóceń tonowych
        0.005,                    # max czas trwania pojedynczego zakłócenia
        1.0,                      # fmin [kHz]
        30.0                      # fmax [kHz]
    ], dtype=float)

    Subm = SubmStruct(
        TF=TF,
        TA=TA,
        AM=AM,
        Fs=FS_KHZ,
        Tp=Tp,
        RD=RD,
    )
    return Subm


def make_background_signals(rng: np.random.Generator, duration_s: float, n_channels: int = 4):
    """
    Proste tło: szum gaussowski + lekkie pasmo (nie używamy tu całej fizyki SimZopBsp).
    Zwraca: ndarray shape (n_channels, N).
    """
    N = int(round(duration_s * FS))
    # Szum o RMS ~0.05
    bg = rng.normal(0.0, 0.05, size=(n_channels, N)).astype(np.float32)
    return bg


def embed_target_in_background(
    rng: np.random.Generator,
    bg: np.ndarray,
    signH_target,
    snr_db: float,
    start_time_s: float,
):
    """
    Wstrzykuje sygnał celu (signH_target – lista 4 wektorów) w tło 'bg'
    z zadanym SNR (snr_db) i start_time_s (w s).
    Zwraca:
      - sygnały wyjściowe (4, N),
      - faktyczny [start_s, end_s] celu (w domenie sceny).
    """
    n_channels, N = bg.shape
    assert n_channels == 4, "Oczekuję 4 kanałów"

    out = bg.copy()
    start_idx = int(round(start_time_s * FS))

    # długość celu = długość ścieżki bezpośredniej H1 (zakładamy podobną dla pozostałych)
    L_target = len(signH_target[0])
    end_idx = min(start_idx + L_target, N)
    L = max(0, end_idx - start_idx)
    if L <= 0:
        # w razie błędu – nie mieszczamy się w scenie
        return out, (0.0, 0.0)

    for ch in range(4):
        sig = np.asarray(signH_target[ch], dtype=np.float32)

        # Dopasowanie długości
        sig = sig[:L]

        # Wycinamy tło w miejscu wstrzyknięcia, żeby policzyć RMS
        noise_seg = out[ch, start_idx:end_idx]
        sig_rms = float(np.sqrt(np.mean(sig**2)) + 1e-12)
        noise_rms = float(np.sqrt(np.mean(noise_seg**2)) + 1e-12)

        # skala dla zadanej SNR
        alpha = (10.0 ** (snr_db / 20.0)) * (noise_rms / sig_rms)
        sig_scaled = sig * alpha

        out[ch, start_idx:end_idx] = noise_seg + sig_scaled

    start_s = start_idx / FS
    end_s = end_idx / FS
    return out, (start_s, end_s)


def generate_scene_v2(outdir: Path, kind: str, amp_target: float, rng: np.random.Generator):
#def generate_scene_v2(args, cb=None):
    """
    Generuje pojedynczą scenę:
      kind='target' -> scena z celem
      kind='bg'     -> tylko tło
    """

    # 1) Losowa geometria środowiska
    Hydro = random_hydro_geometry(rng)

    # 2) Losowy czas trwania całej sceny
    scene_T = float(rng.uniform(SCENE_T_MIN, SCENE_T_MAX))
    N_scene = int(round(scene_T * FS))

    # 3) Tło (4 kanały)
    bg = make_background_signals(rng, scene_T, n_channels=4)

    labels = np.zeros((0, 2), dtype=float)  # domyślnie brak celu

    if kind == "target":
        # 4) Losowy czas trwania epizodu celu
        Tp = float(rng.uniform(TP_MIN, TP_MAX))

        # 5) Parametry celu
        Subm = make_subm_target(rng, amp_target, Tp)

        # 6) Sygnał źródłowy + propagacja do hydrofonów
        signS = gen_sign_source(Subm, visualization=0)
        propPaths = calc_paths(Hydro)
        signH = gen_sign_hydro(signS, Hydro, propPaths, fs=FS, wizualizacja=0)

        # 7) Losowy start w scenie (z marginesami, żeby się zmieścić)
        max_start = max(0.0, scene_T - Tp - 0.05)
        start_time_s = float(rng.uniform(0.05, max_start)) if max_start > 0 else 0.05

        # 8) Losowy SNR
        snr_db = float(rng.uniform(SNR_MIN_DB, SNR_MAX_DB))

        # 9) Wstrzykujemy cel w tło
        sig_out, (start_s, end_s) = embed_target_in_background(
            rng, bg, signH, snr_db, start_time_s
        )

        labels = np.array([[start_s, end_s]], dtype=float)
    else:
        # BG only – brak celu, sygnał wyjściowy to samo tło
        sig_out = bg

    # 10) Zapis WAV + labels + meta
    outdir.mkdir(parents=True, exist_ok=True)
    for ch in range(4):
        x = sig_out[ch].astype(np.float64)
        peak = float(np.max(np.abs(x)) + 1e-12)
        y = np.clip(x * (0.999 / peak if peak > 0 else 1.0), -0.999, 0.999)
        wavfile.write(str(outdir / f"H{ch+1}.wav"),
                      FS,
                      (y * 32767.0).round().astype(np.int16))

    np.save(outdir / "labels.npy", labels)

    meta = {
        "kind": kind,
        "amp_target": float(amp_target),
        "fs": FS,
        "scene_T": scene_T,
        "has_target": bool(kind == "target" and labels.size > 0),
        "labels": labels.tolist(),
        "snr_range_db": [SNR_MIN_DB, SNR_MAX_DB],
        "Tp_range": [TP_MIN, TP_MAX],
    }
    with open(outdir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="labelled_data_files")
    ap.add_argument("--n", type=int, default=2500)
    ap.add_argument("--p-target", type=float, default=0.5)
    ap.add_argument("--amp-min", type=float, default=0.1)
    ap.add_argument("--amp-max", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    for i in range(args.n):
        kind = "target" if rng.random() < args.p_target else "bg"
        amp = float(rng.uniform(args.amp_min, args.amp_max))
        outdir = out_root / f"scene_{i:04d}"
        generate_scene_v2(outdir, kind=kind, amp_target=amp, rng=rng)
        print(f"[{i+1}/{args.n}] {kind} amp={amp:.3f}")

    print("Gotowe. Dane zapisane w:", out_root)


if __name__ == "__main__":
    main()
