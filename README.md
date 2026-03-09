# 🧠 Brain Tumor Segmentation using Conditional Diffusion Models

This repository contains a full-stack AI medical imaging pipeline for automated brain tumor segmentation (Glioblastoma) from multi-modal MRI scans. Unlike standard discriminative classifiers (e.g., U-Net), this project frames segmentation as a generative reverse-diffusion problem using a **3D Conditional Denoising Diffusion Probabilistic Model (DDPM)**. 

The architecture features a custom 3D Conditional Noise Predictor with sinusoidal time embeddings. The inference engine is wrapped in a clinical-style **Django** web dashboard capable of processing raw `.nii` files and rendering dynamic multi-axial color overlays in real-time.

## 🚀 Key Features
* **Generative Diffusion Segmentation**: Uses a parameterized Markov-chain denoising process to reconstruct highly accurate tumor masks from pure Gaussian noise, strictly conditioned on patient MRI constraints.
* **Full-Stack Django Integration**: A ready-to-deploy web application allowing clinicians to upload raw NIfTI scans and immediately view color-coded Axial, Coronal, and Sagittal overlays.
* **Multi-Modal Support**: Processes 4-channel MRI volumes (T1, T1ce, T2, FLAIR) simultaneously.
* **Advanced Metrics Suite**: Automatically computes rigorous medical metrics against Ground Truths including Dice Scores (WT, TC, ET), Pixel Accuracy, PSNR, Intersection over Union (IoU), and MSE Loss.
* **Mathematical Visualizations**: Includes custom Python algorithms to physically simulate and render the step-by-step diffusion schedules for academic analysis.

## 📁 Repository Structure
```
├── app/                  # Django web application (Frontend + Views)
├── brain_tumor_web/      # Django core configuration
├── logic/
│   ├── conditional_diffusion_network.py # 3D U-Net architectural engine
│   ├── diffusion.py      # Core DDPM Beta/Alpha scheduling formulas
│   ├── dataset.py        # BraTS data loader & tensor transformations
│   ├── train.py          # Conditioning training loop & metric math
│   └── inference.py      # Runtime reverse-denoising engine
├── data/                 # Data directory for BraTS volumes (Empty via .gitignore)
├── evaluate_model.py     # Global test set benchmarking script
├── requirements.txt      # Python dependencies
└── manage.py             # Django entry point
```

## ⚙️ Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/brain-tumor-diffusion.git
   cd brain-tumor-diffusion
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Start the Web Application:**
   ```bash
   python manage.py runserver
   ```
   *Navigate to `http://127.0.0.1:8000/` in your browser.*

## 📊 Dataset & Model Weights
This project depends on the publicly available **BraTS 2020** dataset schema. Due to GitHub file size limits, the raw `.nii` MRI volumes and the `.pth` trained diffusion weights must be sourced independently and placed in the `/data` and root directories, respectively.

## 🔬 Evaluation Metrics
The model logic computes the following advanced verification numbers during global evaluation:
| Region / Metric | Score | Note |
|---|---|---|
| **WT Dice** | Whole Tumor | Volumetric intersection overlap (NCR + ED + ET) |
| **TC Dice** | Tumor Core | Clinical surgical target (NCR + ET) |
| **ET Dice** | Enhancing Tumor | GD-enhancing geometry (ET) |
| **IoU** | Overlap | General Intersection over Union (Jaccard Index) |
| **PSNR** | Clarity | Signal-to-noise ratio in decibels (dB) |

## 👨‍💻 Author
**Praveen Kumar**
*Full-Stack AI Engineer*
*(Built leveraging PyTorch, NumPy, Nibabel, and Django)*
