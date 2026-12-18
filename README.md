# DNN vs CNN — Hands-On Playground 🧠🔍

A beginner-friendly, side-by-side learning repo comparing **Deep Neural Networks (DNN)** and **Convolutional Neural Networks (CNN)** with two doable, real-world mini-projects.

---

## 🎯 Why Two Different Examples?

- **DNN (`01_dnn_tabular_starter.py`) → Flat Numbers (Tabular Data)**
  - **Task:** Classify **Iris flowers** (4 numbers: sepal length, sepal width, petal length, petal width).
  - **Why DNN?** Every input is an independent number—order doesn't form a 2D picture, so connecting every neuron to every input (`Linear` / `Dense` layers) works great.

- **CNN (`02_cnn_vision_starter.py`) → 2D Pictures (Image Data)**
  - **Task:** Classify **MNIST handwritten digits (0–9)** (28×28 grayscale images).
  - **Why CNN?** Neighboring pixels form edges, loops, and curves. A CNN slides small **magnifying-glass filters (`Conv2d`)** across the image to spot patterns anywhere, using far fewer parameters than a giant DNN.

---

## 🚀 Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## ✅ Your Coding Checklist (Fill in the `# TODO`s)

1. **Run & complete `01_dnn_tabular_starter.py`:**
   - Build a 3-layer `nn.Sequential` DNN (`Linear -> ReLU -> Linear -> ReLU -> Linear`).
   - Train for 50–100 epochs, print test accuracy, and save the loss curve to `results/dnn_loss.png`.
2. **Run & complete `02_cnn_vision_starter.py`:**
   - Build a 2-block CNN (`Conv2d -> ReLU -> MaxPool2d` × 2, then `Flatten -> Linear`).
   - Train for 3–5 epochs on MNIST, print test accuracy, and save a sample prediction grid to `results/cnn_predictions.png`.
3. **Compare & Document:**
   - Record both **parameter counts** and **test accuracies** below before pushing to GitHub and posting on LinkedIn!

| Model | Dataset | Parameters | Test Accuracy |
| :--- | :--- | :---: | :---: |
| **DNN** | Iris (Tabular, 4 features) | `403` | **`96.67%`** |
| **CNN** | MNIST (28×28 Images, 3 epochs) | `206,922` | **`99.04%`** |

### 📊 Outputs
- `results/dnn_loss.png` — DNN cross-entropy loss curve over 80 epochs
- `results/cnn_predictions.png` — Sample MNIST digit predictions from the trained CNN
