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

## 3) Install Anaconda
Download nnUNet_results folder (trained segmentation model parameter)
- https://drive.google.com/drive/folders/1SgN1fibckBIESo_kzn5wjRiLadzrPRcg?usp=sharing

## 4) Create the environment from `environment.yml`

In the project root directory (where `environment.yml` exists), run:

```bash
conda env create -f environment.yml
```

If the environment already exists and you want to update it:

```bash
conda env update -f environment.yml --prune
```

## 5) Activate the environment

```bash
conda activate pancrea_mri_gui
```

## 6) Run the GUI

From the project root directory, run:

```bash
python napari_gui.py
```

The Napari GUI window should open.
