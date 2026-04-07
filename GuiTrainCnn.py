#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GuiTrainCnn.py

GUI do treningu detektora (train_detector_cnn.py) na wygenerowanych scenach.

Funkcje:
- wybór katalogu z danymi
- ustawianie: epoki, batch, learning rate, plik modelu
- ustawianie: okno [s] (WIN_S), krok [s] (HOP_S)
- wybór architektury: cnn / crnn / resnet
- live wykres:
    górny: Val Accuracy [%] vs epoch
    dolny: Train/Val loss vs epoch
- log treningu w oknie tekstowym

UWAGA:
Plik musi leżeć w tym samym katalogu co train_detector_cnn.py.
"""

import threading
import sys
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

try:
    import train_detection_cnn as trainer
except ImportError as e:
    trainer = None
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


class TrainApp(tk.Frame):
    def __init__(self, parent, *args, **kwargs):
        tk.Frame.__init__(self, parent, *args, **kwargs)

        if trainer is None:
            messagebox.showerror(
                "Błąd importu",
                f"Nie można zaimportować train_detector_cnn.py\n\n{_IMPORT_ERR}"
            )

        self.history = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "val_acc": [],
            "val_auroc": [],
        }

        self._build_widgets()
        self._training_thread = None

    def _build_widgets(self):
        # --- Górny panel: parametry ---
        top = ttk.Frame(self)
        top.pack(side=tk.TOP, fill=tk.X, padx=8, pady=6)

        ttk.Label(top, text="Trenowanie modelu CNN.\nNależy podać katalog z danymi o nazwie scene_<numer> i nazwać plik modelu.\nWykres z treningu wyświetli się obok logu.").grid(row=0, column=3, sticky="w")

        ttk.Label(top, text="Katalog wszystkich danych:").grid(row=1, column=0, sticky="w")
        self.data_entry = ttk.Entry(top, width=60)
        self.data_entry.grid(row=1, column=1, padx=4)
        ttk.Button(top, text=". . .", command=self.browse_data).grid(row=1, column=2, padx=4)

        ttk.Label(top, text="Plik modelu (nazwa.pt):").grid(row=2, column=0, sticky="w")
        self.model_entry = ttk.Entry(top, width=60)
        self.model_entry.insert(0, "cnn.pt")
        self.model_entry.grid(row=2, column=1, padx=4)
        ttk.Button(top, text=". . .", command=self.browse_model_out).grid(row=2, column=2, padx=4)

        params = ttk.Frame(top)
        params.grid(row=3, column=0, columnspan=3, sticky="w", pady=4)

        ttk.Label(params, text="Epoki:").grid(row=0, column=0, sticky="w")
        self.epochs_var = tk.IntVar(value=25)
        ttk.Entry(params, width=6, textvariable=self.epochs_var).grid(row=0, column=1, padx=4)

        ttk.Label(params, text="Serie:").grid(row=0, column=2, sticky="w")
        self.batch_var = tk.IntVar(value=256)
        ttk.Entry(params, width=6, textvariable=self.batch_var).grid(row=0, column=3, padx=4)

        ttk.Label(params, text="LR:").grid(row=0, column=4, sticky="w")
        self.lr_var = tk.DoubleVar(value=8e-4)
        ttk.Entry(params, width=10, textvariable=self.lr_var).grid(row=0, column=5, padx=4)

        dsp = ttk.Frame(top)
        dsp.grid(row=4, column=0, columnspan=3, sticky="w", pady=4)

        ttk.Label(dsp, text="Okno [s]:").grid(row=0, column=0, sticky="w")
        self.win_s_var = tk.DoubleVar(value=0.10)
        ttk.Entry(dsp, width=8, textvariable=self.win_s_var).grid(row=0, column=1, padx=4)

        ttk.Label(dsp, text="Krok [s]:").grid(row=0, column=2, sticky="w")
        self.hop_s_var = tk.DoubleVar(value=0.05)
        ttk.Entry(dsp, width=8, textvariable=self.hop_s_var).grid(row=0, column=3, padx=4)

        ttk.Label(dsp, text="Wybierz wartości dla STFT").grid(
            row=0, column=4, sticky="w", padx=8
        )

        btns = ttk.Frame(top)
        btns.grid(row=5, column=0, columnspan=3, sticky="w", pady=4)

        self.train_button = ttk.Button(btns, text="Rospocznij trening", command=self.start_training_thread)
        self.train_button.grid(row=0, column=0, padx=4)

        # --- Dolny panel: log i wykresy ---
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

        # Wykresy
        plot_frame = ttk.Frame(bottom)
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(4, 0))

        ttk.Label(plot_frame, text="Wykresy treningu:").pack(anchor="w")

        self.fig = Figure(figsize=(5, 4), dpi=100)
        self.ax_acc = self.fig.add_subplot(2, 1, 1)
        self.ax_loss = self.fig.add_subplot(2, 1, 2, sharex=self.ax_acc)

        self.ax_acc.set_ylabel("Accuracy [%]")
        self.ax_loss.set_ylabel("Loss")
        self.ax_loss.set_xlabel("Epoch")

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    # --- Browsers ---
    def browse_data(self):
        p = filedialog.askdirectory(title="Wybierz katalog z danymi")
        if p:
            self.data_entry.delete(0, tk.END)
            self.data_entry.insert(0, p)

    def browse_model_out(self):
        p = filedialog.asksaveasfilename(
            title="Wgraj istniejący plik modelu",
            defaultextension=".pt",
            filetypes=[("PyTorch model", "*.pt"), ("All files", "*.*")]
        )
        if p:
            self.model_entry.delete(0, tk.END)
            self.model_entry.insert(0, p)

    # --- Start treningu ---
    def start_training_thread(self):
        if trainer is None:
            messagebox.showerror(
                "Brak train_detection_cnn.py",
                "Nie udało się zaimportować train_detection_cnn.py.\n"
                "Upewnij się, że plik jest w tym samym katalogu co GuiTrainCnn.py."
            )
            return

        if self._training_thread is not None and self._training_thread.is_alive():
            messagebox.showwarning("Trwa trening", "Trening już jest uruchomiony.")
            return

        data_dir = self.data_entry.get().strip()
        out_model = self.model_entry.get().strip()

        if not data_dir or not Path(data_dir).exists():
            messagebox.showerror("Błąd", "Podaj poprawny katalog z danymi.")
            return
        if not out_model:
            messagebox.showerror("Błąd", "Podaj nazwę pliku modelu (.pt).")
            return

        try:
            epochs = int(self.epochs_var.get())
            batch = int(self.batch_var.get())
            lr = float(self.lr_var.get())
            win_s = float(self.win_s_var.get())
            hop_s = float(self.hop_s_var.get())
            arch  = "cnn"
        except Exception as e:
            messagebox.showerror("Błąd parametrów", f"Niepoprawne wartości parametrów:\n{e}")
            return

        # Wyczyść log i wykres
        self.log_text.delete("1.0", tk.END)
        self.log_text.insert(tk.END, "=== Start treningu ===\n")

        self.history = {k: [] for k in self.history}  # reset historii
        self._redraw_plot()

        self.train_button.config(state=tk.DISABLED)

        # uruchomienie w wątku
        self._training_thread = threading.Thread(
            target=self._run_training,
            args=(data_dir, out_model, epochs, batch, lr, win_s, hop_s, arch),
            daemon=True,
        )
        self._training_thread.start()

    # --- Właściwy trening (w wątku) ---
    def _run_training(self, data_dir, out_model, epochs, batch, lr, win_s, hop_s, arch):
        redirector = TextRedirector(self.log_text)
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = redirector, redirector

        try:
            self.log_text.after(0, lambda: self.log_text.insert(
                tk.END,
                f"Użycie danych z: {data_dir}\n"
                f"Model wyjściowy: {out_model}\n"
                f"Architektura: {arch}\n"
                f"Epoki={epochs}, Batch={batch}, LR={lr}\n"
                f"WIN_S={win_s}, HOP_S={hop_s}\n\n"
            ))

            # Ustaw parametry DSP w module trainer
            try:
                trainer.WIN_S = float(win_s)
                trainer.HOP_S = float(hop_s)
            except Exception as e:
                print(f"[WARN] Nie udało się ustawić WIN_S/HOP_S w trainer: {e}")

            # zbuduj Args
            class Args:
                def __init__(self, data, epochs, batch, lr, out, model):
                    self.data = data
                    self.epochs = epochs
                    self.batch = batch
                    self.lr = lr
                    self.out = out
                    self.log_csv = ""
                    self.model = model

            args = Args(
                data=data_dir,
                epochs=epochs,
                batch=batch,
                lr=lr,
                out=out_model,
                model=arch,
            )

            # callback z treningu
            def cb(ep, tr_loss, va_loss, va_acc, va_auc):
                self.after(0, self._on_epoch_end_gui, ep, tr_loss, va_loss, va_acc, va_auc)

            if hasattr(trainer, "train"):
                trainer.train(args, cb=cb)
            else:
                print("Błąd: plik train_detector_cnn.py nie ma funkcji train(args, cb=None).")

            print("\n=== Trening zakończony ===\n")
            self.log_text.after(0, lambda: messagebox.showinfo(
                "Koniec treningu",
                f"Trening zakończony.\nModel zapisany jako:\n{out_model}\n"
                f"Log CSV i wykres PNG zapisane obok modelu.\n"
                f"Architektura: {arch}"
            ))
        except Exception as e:
            print(f"\n[ERROR] Błąd podczas treningu: {e}\n")
            self.log_text.after(0, lambda: messagebox.showerror(
                "Błąd treningu", f"Wystąpił błąd podczas treningu:\n{e}"
            ))
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr
            self.train_button.after(0, lambda: self.train_button.config(state=tk.NORMAL))

    # --- Callback GUI po każdej epoce ---
    def _on_epoch_end_gui(self, ep, tr_loss, va_loss, va_acc, va_auc):
        self.history["epoch"].append(ep)
        self.history["train_loss"].append(tr_loss)
        self.history["val_loss"].append(va_loss)
        self.history["val_acc"].append(va_acc)
        self.history["val_auroc"].append(va_auc)
        self._redraw_plot()

    def _redraw_plot(self):
        self.ax_acc.cla()
        self.ax_loss.cla()

        epochs = self.history["epoch"]
        if epochs:
            # Accuracy
            self.ax_acc.plot(epochs, [a*100.0 for a in self.history["val_acc"]], marker="o", linestyle="-")
            self.ax_acc.set_ylabel("Val Accuracy [%]")
            self.ax_acc.grid(True, alpha=0.3)

            # Loss
            self.ax_loss.plot(epochs, self.history["train_loss"], label="Train loss")
            self.ax_loss.plot(epochs, self.history["val_loss"], label="Val loss")
            self.ax_loss.set_xlabel("Epoch")
            self.ax_loss.set_ylabel("Loss")
            self.ax_loss.grid(True, alpha=0.3)
            self.ax_loss.legend(loc="upper right")
        else:
            self.ax_acc.set_ylabel("Val Accuracy [%]")
            self.ax_loss.set_ylabel("Loss")
            self.ax_loss.set_xlabel("Epoch")

        self.fig.tight_layout()
        self.canvas.draw()


if __name__ == "__main__":
    app = TrainApp()
    app.mainloop()