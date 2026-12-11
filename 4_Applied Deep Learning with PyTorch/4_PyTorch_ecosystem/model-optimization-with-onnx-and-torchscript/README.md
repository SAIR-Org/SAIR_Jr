<div align="center">

# ⚡ Model Optimization with ONNX & TorchScript

### **From Eager PyTorch Research Models to Edge-Ready Production Graphs**

*Part of the [Sudanese Artificial Intelligence Research (SAIR)](https://github.com/silvaxxx1/SAIR) Initiative — Module 4: Applied Deep Learning with PyTorch*

<br/>

[![Created by Abdelhadi Osama](https://img.shields.io/badge/Created_by-Abdelhadi_Osama-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/abdelhadi-osama)
[![SAIR Track](https://img.shields.io/badge/SAIR_Jr._Track-Module_4-0088CC?style=for-the-badge&logo=telegram&logoColor=white)](https://github.com/silvaxxx1/SAIR)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/Managed_with-uv-DE5FE9?style=for-the-badge&logo=uv&logoColor=white)](https://docs.astral.sh/uv/)

[![PyTorch](https://img.shields.io/badge/PyTorch_2.6-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/ONNX_1.18-005CED?style=flat-square&logo=onnx&logoColor=white)](https://onnx.ai/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime_1.22-0078D4?style=flat-square&logo=microsoft&logoColor=white)](https://onnxruntime.ai/)
[![HuggingFace](https://img.shields.io/badge/Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/)
[![Netron](https://img.shields.io/badge/Visualizer-Netron-4CAF50?style=flat-square)](https://netron.app/)

<br/>

**Author:** [Abdelhadi Osama](https://github.com/abdelhadi-osama) *(SAIR Student & Curriculum Contributor)*  
**Parent Track:** `4_Applied Deep Learning with PyTorch / 4_PyTorch_ecosystem`

</div>

---

## 🧭 Overview & Context

Training a deep learning model in PyTorch is only half the engineering battle. Real-world deployment runs straight into **framework lock-in**, **hardware fragmentation**, **Python GIL bottlenecks**, and **strict memory/latency budgets on edge devices**.

Created by **[Abdelhadi Osama](https://github.com/abdelhadi-osama)** as an educational contribution to the **SAIR (Sudanese Artificial Intelligence Research)** ecosystem, this repository follows the core SAIR engineering ethos — *depth-first, bottom-up mastery*. Instead of treating export and optimization APIs as black boxes, these notebooks unpack **what happens under the hood** when you compile, simplify, quantize, and trace neural networks for production.

<div align="center">
<table>
<tr>
<td width="33%" align="center" valign="top">
<h3>🔓 Interoperability</h3>
<p>Break free from framework and Python runtime lock-in with <strong>ONNX</strong> and <strong>TorchScript</strong> intermediate representations.</p>
</td>
<td width="33%" align="center" valign="top">
<h3>⚙️ Graph Optimization</h3>
<p>Understand algebraic rewrites — constant folding, operator fusion, and dead-node elimination — visually with <strong>Netron</strong>.</p>
</td>
<td width="34%" align="center" valign="top">
<h3>🪶 Edge Compression</h3>
<p>Shrink transformer footprint and accelerate CPU inference via <strong>Static &amp; Dynamic INT8 Quantization</strong>.</p>
</td>
</tr>
</table>
</div>

---

## 🗺️ Learning Roadmap: How to Read the Notebooks

The material is organized into **two progressive tracks** (**5 hands-on notebooks** in total). Each notebook pairs **visual first-principles theory** with **runnable PyTorch / ONNX code** — read them in the order below so each concept builds naturally on the previous one.

```mermaid
flowchart LR
    N1["1️⃣ 1_intro.ipynb<br/>ONNX Architecture & Runtime"] --> N2["2️⃣ 2_converting_to_onnx.ipynb<br/>Eager vs. Graph & Export"]
    N2 --> N3["3️⃣ 3_graph_optimization.ipynb<br/>Graph Rewrites on GPT-2"]
    N3 --> N4["4️⃣ 4_Quantization.ipynb<br/>Static & Dynamic INT8 on BERT"]
    N2 --> TS["5️⃣ 1_torchScript.ipynb<br/>JIT Tracing & C++ Ready Export"]
```

### 🧩 Track 1: The ONNX Ecosystem (`onnx-ecosystem/`)

| Order | Notebook | Core Theory Covered | Hands-On Build & Models |
| :---: | :--- | :--- | :--- |
| **01** | [`1_intro.ipynb`](onnx-ecosystem/1_intro.ipynb) | Deployment bottlenecks, Cloud vs. Edge computing, optimization taxonomy (pruning, distillation, graph optimization, quantization), and ONNX protobuf internals (`ModelProto`, `GraphProto`, `NodeProto`, `TensorProto`, `ValueInfoProto`). | Inspect **ResNet-18** in **Netron** and run end-to-end Top-5 ImageNet inference with **ONNX Runtime**. |
| **02** | [`2_converting_to_onnx.ipynb`](onnx-ecosystem/2_converting_to_onnx.ipynb) | Deep dive into PyTorch **Eager Execution** vs. ONNX **Computational Graph Execution**, and why `dummy_input` is required to trace tensor shapes and operations. | Build a custom PyTorch network and export it cleanly via `torch.onnx.export`. |
| **03** | [`3_graph_optimization.ipynb`](onnx-ecosystem/3_graph_optimization.ipynb) | The 5 core graph passes: **NoOp Removal**, **Constant Folding**, **Consecutive Node Removal**, **Operator Fusion**, and **Duplicate Constant Removal** in an iterative optimization loop. | Export **GPT-2** with `dynamic_axes` and benchmark **ONNX Simplifier** (`onnxsim`) against **ONNX Runtime** (`GraphOptimizationLevel`). |
| **04** | [`4_Quantization.ipynb`](onnx-ecosystem/4_Quantization.ipynb) | Scale & zero-point affine mapping math, Symmetric vs. Asymmetric ranges, PTQ vs. QAT, and when to choose **Static** (`quantize_static`) vs. **Dynamic** (`quantize_dynamic`) quantization. | Quantize **BERT** to INT8 for CPU text classification and compare model size & inference latency. |

### 🔥 Track 2: PyTorch Native Export (`torchscript-export/`)

| Order | Notebook | Core Theory Covered | Hands-On Build & Models |
| :---: | :--- | :--- | :--- |
| **05** | [`1_torchScript.ipynb`](torchscript-export/1_torchScript.ipynb) | Escaping the Python GIL, transitioning from eager mode to TorchScript IR, and decoupling models from Python for C++ / cross-language runtimes. | Trace a handwritten-digit **ConvNet** (`torch.jit.trace`), inspect `.graph` and `.code`, serialize to `.pt`, and reload for inference. |

### 💡 Study Tips Before You Start
1. **Read Theory Cells First:** Every notebook opens with custom diagrams (`img/`) explaining the *why* and the math before writing any code.
2. **Keep Netron Handy:** When studying [`1_intro.ipynb`](onnx-ecosystem/1_intro.ipynb) and [`3_graph_optimization.ipynb`](onnx-ecosystem/3_graph_optimization.ipynb), open the exported `.onnx` files in [Netron](https://netron.app/) (or the installed `netron` Python package) to visually compare graphs *before* and *after* optimization.
3. **Run Cells Top-to-Bottom:** Later cells benchmark artifacts exported by earlier cells in the same notebook.

---

## 🚀 Quick Start: Running the Code with `uv`

This repository uses **[`uv`](https://docs.astral.sh/uv/)** with a locked [`uv.lock`](uv.lock) and [`.python-version`](.python-version) (`3.10`) so you can reproduce the exact environment in one command.

### 1. Prerequisites — Install `uv`

If you don't have `uv` installed yet:

```bash
# Linux / macOS
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Navigate & Sync the Environment

From inside this directory, run **`uv sync`**. It automatically provisions **Python 3.10**, creates `.venv`, and installs all locked dependencies (`torch==2.6.0`, `onnx==1.18.0`, `onnxruntime==1.22.0`, `onnx-simplifier`, `netron`, `transformers`, etc.):

```bash
# If working inside the main SAIR monorepo:
cd "4_Applied Deep Learning with PyTorch/4_PyTorch_ecosystem/model-optimization-with-onnx-and-torchscript"

# Or if cloning this module standalone:
# git clone https://github.com/abdelhadi-osama/model-optimization-hub.git
# cd model-optimization-hub

# Install Python 3.10 + all locked dependencies into .venv
uv sync
```

### 3. Open & Execute the Notebooks

Choose whichever workflow you prefer:

#### 🖥️ Option A: VS Code / Cursor *(Recommended)*
1. Add the Jupyter kernel bridge once into the synced environment:
   ```bash
   uv pip install ipykernel
   ```
2. Open this folder in **VS Code** or **Cursor**.
3. Open [`onnx-ecosystem/1_intro.ipynb`](onnx-ecosystem/1_intro.ipynb), click **Select Kernel** (top-right), and choose **`.venv (Python 3.10)`**.
4. Run cells interactively with `Shift + Enter`.

#### 🌐 Option B: Jupyter Lab / Notebook in Your Browser
Launch Jupyter directly against the synced environment without permanently modifying `pyproject.toml`:

```bash
# Launch Jupyter Lab
uv run --with jupyter jupyter lab

# Or classic Jupyter Notebook
uv run --with jupyter jupyter notebook
```

#### 🔍 Bonus: Launch Netron Graph Visualizer Locally
Inspect any generated `.onnx` or `.pt` model graph interactively in your browser:

```bash
uv run netron path/to/your_model.onnx
```

> [!TIP]
> **Running on Google Colab?** You can open any `.ipynb` on Colab as well. Just make sure to upload the sibling asset files (`Photo_of_a_kitten.jpg`, `imagenet.json`, or `img/digit_image.jpg`) to the notebook's working directory so the inference cells find their sample inputs.

---

## 📂 Repository Structure

```text
model-optimization-with-onnx-and-torchscript/
├── onnx-ecosystem/
│   ├── 1_intro.ipynb                  # ONNX internals, Netron & ONNX Runtime on ResNet-18
│   ├── 2_converting_to_onnx.ipynb     # Eager vs. Graph execution & torch.onnx.export
│   ├── 3_graph_optimization.ipynb     # 5 graph optimization passes, onnxsim & ORT on GPT-2
│   ├── 4_Quantization.ipynb           # Static & Dynamic INT8 quantization theory + BERT demo
│   ├── Photo_of_a_kitten.jpg          # Sample input image for ResNet-18 inference
│   ├── imagenet.json                  # ImageNet class index mapping
│   └── img/                           # Architectural & optimization diagrams used in notebooks
│
├── torchscript-export/
│   ├── 1_torchScript.ipynb            # JIT tracing, graph/code inspection & serialization
│   └── img/
│       └── digit_image.jpg            # Sample handwritten digit for traced ConvNet inference
│
├── .python-version                    # Pins Python 3.10 for uv
├── pyproject.toml                     # Project dependencies & CUDA 11.8 wheel index
├── uv.lock                            # Exact reproducible dependency lockfile
└── README.md
```

---

## 🛠️ Locked Tech Stack

| Package | Version | Role in This Material |
| :--- | :---: | :--- |
| **PyTorch / TorchVision** | `2.6.0` / `0.21.0` | Source model authoring, `torch.onnx.export`, and `torch.jit.trace` |
| **ONNX** | `1.18.0` | Open standard graph representation & protobuf inspection |
| **ONNX Runtime** | `1.22.0` | Cross-platform graph execution engine, runtime passes & INT8 quantization |
| **ONNX Simplifier** | `0.4.36` | Offline constant folding and redundant-subgraph simplification (`onnxsim`) |
| **HuggingFace Transformers** | `4.53.2` | Pretrained **GPT-2** and **BERT** architectures for real-world benchmarks |
| **Netron** | `>=9.3.6` | Interactive visual inspection of neural network computational graphs |
| **OpenCV / Matplotlib / Pandas** | Locked | Image preprocessing, metric comparison tables, and visualization |

---

## ✍️ Author & SAIR Contribution

<div align="center">

<table>
<tr>
<td align="center" width="100%">
<h3>Created by <strong><a href="https://github.com/abdelhadi-osama">Abdelhadi Osama</a></strong></h3>
<p><em>Student &amp; Curriculum Contributor at <strong>SAIR (Sudanese Artificial Intelligence Research)</strong></em></p>
<p>
<a href="https://github.com/abdelhadi-osama">
<img src="https://img.shields.io/badge/GitHub-@abdelhadi--osama-181717?style=for-the-badge&logo=github&logoColor=white" alt="Abdelhadi Osama GitHub"/>
</a>
&nbsp;
<a href="https://github.com/silvaxxx1/SAIR">
<img src="https://img.shields.io/badge/Explore-SAIR_Jr._Track-0088CC?style=for-the-badge&logo=github&logoColor=white" alt="SAIR Repository"/>
</a>
</p>
</td>
</tr>
</table>

*Built with the SAIR mindset: understand the math and systems underneath, then ship models that run anywhere.* ⚡

</div>
