'''Use the script directory when building module path, then import.
Keep all files in one place, and use the same directory for all modules. This way, the GUI can be run from any location without worrying about relative paths.

python'''
import tkinter as tk
from tkinter import ttk
import os
from GuiTrainCnn import *
from GuiDetectCnn import *
from GuiGenerate import *

class CNNApp:
    def __init__(self, root):
        self.root = root
        self.root.title("CNN GUI")
        self.root.geometry("1500x950")
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.generate_frame = GenerateApp(self.notebook)
        self.notebook.add(self.generate_frame, text="Generate")

        self.train_frame = TrainApp(self.notebook)
        self.notebook.add(self.train_frame, text="Train")

        self.detect_frame = App(self.notebook)
        self.notebook.add(self.detect_frame, text="Detect")

if __name__ == "__main__":
    root = tk.Tk()
    app = CNNApp(root)
    root.mainloop()
'''

To run:
python3 GUICNN.py
'''