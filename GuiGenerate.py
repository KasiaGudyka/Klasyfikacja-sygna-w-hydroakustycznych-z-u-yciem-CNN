#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GuiGenerate.py

GUI do generowania danych do trenowania i testowania za pomocą modelu CNN.

Funkcje:
- wybór katalogu z danymi
- ustawianie: epoki, batch, learning rate, plik modelu
- ustawianie: okno [s], krok [s]
- Generowaniewykresów w czasie rzeczywistym:
    górny: Val Accuracy [%] vs epoch
    dolny: Train/Val loss vs epoch
- log treningu w oknie tekstowym

UWAGA:
Plik musi się znajdować w tym samym katalogu co train_detector_cnn.py.
"""

import threading
import sys
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
import argparse
import numpy as np

import matplotlib
matplotlib.use("TkAgg")

try:
    import generate_labelled_data as generator
except ImportError as e:
    generator = None
    _IMPORT_ERR = e
else:
    _IMPORT_ERR = None


class TextRedirector:
    """Przekierowanie stdout/stderr do widgetu Text."""
    def __init__(self, text_widget: tk.Text):
        self.text_widget = text_widget

    def write(self, s):
        if not s:
            return
        self.text_widget.after(0, self._append, s)

    def flush(self):
        pass

    def _append(self, s):
        self.text_widget.insert(tk.END, s)
        self.text_widget.see(tk.END)


class GenerateApp(tk.Frame):
    def __init__(self, parent, *args, **kwargs):
        tk.Frame.__init__(self, parent, *args, **kwargs)

        if generator is None:
            messagebox.showerror(
                "Błąd importu",
                f"Nie można zaimportować generate_labelled_database_v2.py\n\n{_IMPORT_ERR}"
            )

        self.history = {
            "out": [],
            "n": [],
            "p-target": [],
            "amp-min": [],
            "amp-max": [],
        }

        self._build_widgets()
        self._generating_thread = None

    def _build_widgets(self):
        # --- Górny panel: parametry ---
        top = ttk.Frame(self)
        top.pack(side=tk.TOP, fill=tk.X, padx=8, pady=6)

        ttk.Label(top, text="Generacja danych do trenowania i detekcji za pomocą modelu CNN.\nNależy podać nazwę katalogu, w którym mają zostać zapisane wygenerowane dane.").grid(row=0, column=2, sticky="w")

        ttk.Label(top, text="Nazwa nowego katalogu:").grid(row=1, column=0, sticky="w")
        self.folder_name = ttk.Entry(top, width=60)
        self.folder_name .insert(0, "labelled_data_files")
        self.folder_name.grid(row=1, column=1, padx=4)

        params = ttk.Frame(top)
        params.grid(row=2, column=0, columnspan=3, sticky="w", pady=4)

        ttk.Label(params, text="Liczba scen:").grid(row=0, column=0, sticky="w")
        self.scenes_var = tk.IntVar(value=2500)
        ttk.Entry(params, width=6, textvariable=self.scenes_var).grid(row=0, column=1, padx=4)

        ttk.Label(params, text="p-target:").grid(row=0, column=2, sticky="w")
        self.p_target_var = tk.DoubleVar(value=0.6)
        ttk.Entry(params, width=6, textvariable=self.p_target_var).grid(row=0, column=3, padx=4)

        ttk.Label(params, text="AMP-MIN:").grid(row=0, column=4, sticky="w")
        self.amp_min_var = tk.DoubleVar(value=0.08)
        ttk.Entry(params, width=10, textvariable=self.amp_min_var).grid(row=0, column=5, padx=4)

        ttk.Label(params, text="AMP-MAX:").grid(row=0, column=6, sticky="w")
        self.amp_max_var = tk.DoubleVar(value=0.60)
        ttk.Entry(params, width=10, textvariable=self.amp_max_var).grid(row=0, column=7, padx=4)

        btns = ttk.Frame(top)
        btns.grid(row=4, column=0, columnspan=3, sticky="w", pady=4)

        self.train_button = ttk.Button(btns, text="Generuj i nadaj etykiety", command=self.start_generating_thread)
        self.train_button.grid(row=0, column=0, padx=4)

        # --- Dolny panel: log ---
        bottom = ttk.Frame(self)
        bottom.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=4)

        # Log tekstowy
        log_frame = ttk.Frame(bottom)
        log_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 4))

        ttk.Label(log_frame, text="Log:").pack(anchor="w")

        self.log_text = tk.Text(log_frame, wrap="word", width=60)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scroll = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.config(yscrollcommand=scroll.set)

    # --- Start generacji ---
    def start_generating_thread(self):
        if generator is None:
            messagebox.showerror(
                "Brak generate_labelled_database_v2.py",
                "Nie udało się zaimportować generate_labelled_database_v2.py.\n"
                "Upewnij się, że plik jest w tym samym katalogu co GuiGenerate.py."
            )
            return

        if self._generating_thread is not None and self._generating_thread.is_alive():
            messagebox.showwarning("Praca w toku", "Pliki się właśnie generują.")
            return

        out = self.folder_name.get().strip()

        if not out:
            messagebox.showerror("Błąd", "Podaj nazwę/ścieżkę pliku modelu (.pt).")
            return

        try:
            n = int(self.scenes_var.get())
            p_target = float(self.p_target_var.get())
            amp_min = float(self.amp_min_var.get())
            amp_max = float(self.amp_max_var.get())
        except Exception as e:
            messagebox.showerror("Błąd parametrów", f"Niepoprawne wartości parametrów:\n{e}")
            return

        # uruchomienie w wątku
        self._generating_thread = threading.Thread(
            target=self._start_generating,
            args=(out, n, p_target, amp_min, amp_max),
            daemon=True,
        )
        self._generating_thread.start()

    # --- Generacja plików ---
    def _start_generating(self, out, n, p_target, amp_min, amp_max):
        redirector = TextRedirector(self.log_text)
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = redirector, redirector

        try:
            self.log_text.after(0, lambda: self.log_text.insert(
                tk.END,
                f"Nazwa folderu: {out}\n"
                f"liczba etykiet={n}, p-target={p_target}, minimalna amplituda={amp_min}, maksymalna amplituda={amp_max}\n"
            ))

            ap = argparse.ArgumentParser()
            ap.add_argument("--out", type=str, default=self.folder_name.get())
            ap.add_argument("--n", type=int, default=self.scenes_var.get())
            ap.add_argument("--p-target", type=float, default=self.p_target_var.get())
            ap.add_argument("--amp-min", type=float, default=self.amp_min_var.get())
            ap.add_argument("--amp-max", type=float, default=self.amp_max_var.get())
            ap.add_argument("--seed", type=int, default=1234)
            args = ap.parse_args()

            rng = np.random.default_rng(args.seed)

            out_root = Path(args.out)
            out_root.mkdir(parents=True, exist_ok=True)

            for i in range(args.n):
                kind = "target" if rng.random() < args.p_target else "bg"
                amp = float(rng.uniform(args.amp_min, args.amp_max))
                outdir = out_root / f"scene_{i:04d}"
                generator.generate_scene_v2(outdir, kind=kind, amp_target=amp, rng=rng)
                print(f"[{i+1}/{args.n}] {kind} amp={amp:.3f}")

            print("Gotowe. Dane zapisane w:", out_root)

            print("\n=== Generacja zakończona ===\n")
            self.log_text.after(0, lambda: messagebox.showinfo(
                "Koniec generacji",
                f"Generacja etykiet zakończona.\nSceny zapisane w folderze:\n{out}\n"
            ))
        except Exception as e:
            print(f"\n[ERROR] Błąd podczas generacji: {e}\n")
            self.log_text.after(0, lambda: messagebox.showerror(
                "Błąd generacji", f"Wystąpił błąd podczas generacji:\n{e}"
            ))
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr
            self.train_button.after(0, lambda: self.train_button.config(state=tk.NORMAL))

    # --- Callback GUI po każdej epoce ---
    # Callback function called after each training epoch to update GUI with new metrics
    def _on_epoch_end_gui(self, n, p_target, amp_min, amp_max):
        # Append the current epoch and metrics to the history dictionary
        self.history["n"].append(n)
        self.history["p-target"].append(p_target)
        self.history["amp_min"].append(amp_min)
        self.history["amp_max"].append(amp_max)
        # Update the log text widget with the latest metrics
        self.log_text.insert(tk.END, f"Epoch {len(self.history['n'])}: n={n}, p-target={p_target}, amp_min={amp_min}, amp_max={amp_max}\n")
        self.log_text.see(tk.END)


if __name__ == "__main__":
    app = GenerateApp()
    app.mainloop()
''