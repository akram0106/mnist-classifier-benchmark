import tkinter as tk
from tkinter import font as tkfont
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import joblib, torch, torch.nn as nn


# ── Load saved models ────────────────────────────────────────────────
pca   = joblib.load('saved_models/pca.pkl')
bayes = joblib.load('saved_models/bayes.pkl')
svm   = joblib.load('saved_models/svm.pkl')
lda   = joblib.load('saved_models/lda.pkl')

class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 64),        nn.ReLU(),
            nn.Linear(64, 10))
    def forward(self, x): return self.net(x)

mlp = MLP(pca.n_components_)
mlp.load_state_dict(torch.load('saved_models/mlp.pth', map_location='cpu'))
mlp.eval()

# ── GUI ───────────────────────────────────────────────────────────────
class DigitApp:
    def __init__(self, root):
        self.root = root
        root.title("Digit Recognizer — Pattern Recognition Project")
        root.configure(bg='#1a1a2e')
        root.resizable(False, False)

        self.canvas_size = 280
        self.brush_size  = 18
        self.image       = Image.new('L', (self.canvas_size, self.canvas_size), 0)
        self.draw        = ImageDraw.Draw(self.image)

        # Title
        tk.Label(root, text="✏  Draw a Digit", bg='#1a1a2e', fg='#e0e0e0',
                 font=('Courier', 16, 'bold')).pack(pady=(15,5))

        # Canvas
        self.canvas = tk.Canvas(root, width=self.canvas_size,
                                height=self.canvas_size,
                                bg='black', cursor='crosshair',
                                highlightthickness=2,
                                highlightbackground='#4f46e5')
        self.canvas.pack(padx=20)
        self.canvas.bind('<B1-Motion>', self.paint)

        # Buttons
        btn_frame = tk.Frame(root, bg='#1a1a2e')
        btn_frame.pack(pady=10)
        tk.Button(btn_frame, text='Predict', command=self.predict,
                  bg='#4f46e5', fg='white', font=('Courier',11,'bold'),
                  relief='flat', padx=18, pady=6).pack(side='left', padx=6)
        tk.Button(btn_frame, text='Clear', command=self.clear,
                  bg="#374151", fg='white', font=('Courier',11,'bold'),
                  relief='flat', padx=18, pady=6).pack(side='left', padx=6)

        # Results panel
        results_frame = tk.Frame(root, bg='#16213e', pady=12, padx=16)
        results_frame.pack(fill='x', padx=20, pady=(0,15))

        tk.Label(results_frame, text="MODEL PREDICTIONS",
                 bg='#16213e', fg='#6366f1',
                 font=('Courier', 9, 'bold')).grid(row=0, column=0,
                 columnspan=2, sticky='w', pady=(0,8))

        self.labels = {}
        self.bars   = {}
        models = ['Bayes', 'LDA', 'SVM', 'MLP']
        colors = ['#f59e0b','#10b981','#3b82f6','#ec4899']

        for i, (name, color) in enumerate(zip(models, colors)):
            tk.Label(results_frame, text=f"{name:<6}", bg='#16213e',
                     fg=color, font=('Courier', 11, 'bold')).grid(
                     row=i+1, column=0, sticky='w', pady=3)

            # Bar background
            bar_bg = tk.Canvas(results_frame, width=160, height=22,
                               bg='#0f172a', highlightthickness=0)
            bar_bg.grid(row=i+1, column=1, padx=(8,8), pady=3)
            bar_bg.create_rectangle(0,0,160,22, fill='#1e293b', outline='')
            self.bars[name] = (bar_bg, color)

            self.labels[name] = tk.Label(results_frame, text="—",
                bg='#16213e', fg='white', font=('Courier', 13, 'bold'),
                width=3)
            self.labels[name].grid(row=i+1, column=2, padx=(0,4))

        # Big prediction display
        self.big_label = tk.Label(root, text="?", bg='#1a1a2e',
            fg='#4f46e5', font=('Courier', 72, 'bold'))
        self.big_label.pack(pady=(0,15))

    def paint(self, event):
        x, y = event.x, event.y
        r = self.brush_size
        self.canvas.create_oval(x-r, y-r, x+r, y+r,
                                fill='white', outline='white')
        self.draw.ellipse([x-r, y-r, x+r, y+r], fill=255)

    def preprocess(self):
        # Smooth, resize to 28x28, normalize
        img = self.image.filter(ImageFilter.GaussianBlur(radius=2))
        img = img.resize((28, 28), Image.LANCZOS)
        arr = np.array(img).astype(np.float32) / 255.0
        return arr.flatten().reshape(1, -1)

    def predict(self):
        x_raw = self.preprocess()
        if x_raw.max() < 0.05:
            return  # canvas is empty

        x_pca = pca.transform(x_raw)
        x_t   = torch.tensor(x_pca, dtype=torch.float32)

        results = {
            'Bayes': int(bayes.predict(x_pca)[0]),
            'LDA':   int(lda.predict(x_raw)[0]),
            'SVM':   int(svm.predict(x_pca)[0]),
            'MLP':   int(mlp(x_t).argmax(dim=1).item())
        }

        # MLP probabilities for bar chart
        with torch.no_grad():
            probs = torch.softmax(mlp(x_t), dim=1).numpy()[0]

        mlp_pred = results['MLP']
        self.big_label.config(text=str(mlp_pred))

        for name, pred in results.items():
            self.labels[name].config(text=str(pred))
            canvas_bar, color = self.bars[name]
            canvas_bar.delete('bar')
            conf = float(probs[pred])
            w = int(conf * 160)
            canvas_bar.create_rectangle(0, 0, w, 22,
                fill=color, outline='', tags='bar')
            canvas_bar.create_text(w + 4 if w < 130 else w - 4, 11,
                text=f"{conf*100:.0f}%",
                fill='white' if w > 40 else color,
                anchor='w' if w < 130 else 'e',
                font=('Courier', 9), tags='bar')

    def clear(self):
        self.canvas.delete('all')
        self.image = Image.new('L', (self.canvas_size, self.canvas_size), 0)
        self.draw  = ImageDraw.Draw(self.image)
        self.big_label.config(text='?')
        for name in self.labels:
            self.labels[name].config(text='—')
            canvas_bar, _ = self.bars[name]
            canvas_bar.delete('bar')

root = tk.Tk()
app  = DigitApp(root)
root.mainloop()