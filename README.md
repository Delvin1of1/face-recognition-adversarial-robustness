# UBRise Facial Recognition Adversarial Research

Understanding Adversarial Attacks and Defenses for Facial Recognition Systems
Delvin Addo
University of Bridgeport

## Project Overview

This research project demonstrates:
1. How adversarial attacks (FGSM) can fool facial recognition systems
2. How defense mechanisms (diffusion-based denoising) can mitigate these attacks
3. Quantitative results showing attack effectiveness and defense improvements

## Research Questions

1. **Attack Effectiveness:** How effective are FGSM adversarial attacks against pre-trained facial recognition systems?
2. **Defense Viability:** Can lightweight diffusion-based denoising defend against FGSM attacks?
3. **Trade-offs:** What are the security vs. usability trade-offs in adversarial defense?

## Project Structure

```
UBRise-FaceRec-Adversarial/
├── notebooks/              # Jupyter notebooks for each phase
│   ├── Phase0_Setup_Baseline.ipynb
│   ├── Phase1_FGSM_Attack.ipynb
│   ├── Phase2_Diffusion_Defense.ipynb
│   ├── Phase3_Analysis.ipynb
│   └── Demo_Presentation.ipynb
├── tests/                  # Pytest test suite
│   ├── conftest.py         # Shared fixtures (FaceNet, LFW data)
│   ├── denoiser.py         # Denoiser architecture module
│   └── test_phases.py      # Tests for all phases
├── models/                 # Trained models
│   └── denoiser.pth
├── data/                   # Datasets and results (auto-downloaded)
│   └── results/
├── figures/                # Visualizations
├── docs/                   # Documentation
│   └── RESULTS.md
├── requirements.txt        # Python dependencies (excludes torch)
└── README.md               # This file
```

## Setup Instructions

### 1. Create and activate virtual environment

```bash
cd Desktop/UBRise-FaceRec-Adversarial
python -m venv venv
```

**Windows:**

```bash
venv\Scripts\activate
```

**Mac/Linux:**

```bash
source venv/bin/activate
```

### 2. Install PyTorch CPU-only (must be done BEFORE requirements.txt)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 3. Install remaining dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `requirements.txt` intentionally excludes torch/torchvision to avoid
> overriding the CPU-only install from step 2.

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

## Quick Start

1. Follow setup instructions above
2. Open `notebooks/Phase0_Setup_Baseline.ipynb`
3. Run all cells to verify installation
4. Proceed through phases sequentially

## Timeline

- **Week 1 (Feb 7-13):** Phase 0 - Setup & Baseline
- **Weeks 2-3 (Feb 14-27):** Phase 1 - FGSM Attacks
- **Weeks 4-5 (Feb 28 - Mar 13):** Phase 2 - Defenses
- **Week 6 (Mar 14-20):** Phase 3 - Analysis
- **Week 7+ (Mar 21-30):** Phase 4 - Documentation & Presentation

## Key Technologies

- **FaceNet:** Pre-trained facial recognition model
- **MTCNN:** Face detection
- **FGSM:** Fast Gradient Sign Method (adversarial attack)
- **Diffusion Denoising:** Lightweight defense mechanism
- **LFW Dataset:** Labeled Faces in the Wild (public dataset)

## Expected Results

- **Attack Success Rate:** 50-80% at ε=0.1
- **Defense Improvement:** 30-50% reduction in ASR
- **Clean Accuracy:** >85% maintained after defense

## References

1. Goodfellow et al., "Explaining and Harnessing Adversarial Examples" (2015)
2. Schroff et al., "FaceNet: A Unified Embedding for Face Recognition" (2015)
3. Ho et al., "Denoising Diffusion Probabilistic Models" (2020)

## License

Academic use only - UBRise Research Project

## Contact