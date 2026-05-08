# Pancreas MRI GUI

This project provides a Napari-based GUI for pancreas MRI workflows.

## 1) Install Anaconda

1. Go to the official Anaconda download page: https://www.anaconda.com/download
2. Download the installer for your operating system.
3. Run the installer and complete installation.

After installation, open:
- **Anaconda Prompt** (Windows), or
- a terminal where `conda` is available (macOS/Linux).

## 2) Download parameters
Download trained segmentation model
https://drive.google.com/drive/folders/1SgN1fibckBIESo_kzn5wjRiLadzrPRcg?usp=sharing

## 3) Download parameters for segmentation models
Download nnUNet_results folder (trained segmentation model parameter)
- https://drive.google.com/drive/folders/1SgN1fibckBIESo_kzn5wjRiLadzrPRcg?usp=sharing

## 4) Create the environment from `environment.yml`

In the project root directory (where `environment.yml` exists), run:

```bash
conda env create -f environment.yml
conda activate pancreas_mri_gui
pip install pyradiomics==3.0.1 --no-build-isolation
```

## 5) Run the GUI

From the project root directory, run:

```bash
python gui_main.py
```
