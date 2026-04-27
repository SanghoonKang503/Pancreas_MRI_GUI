# Pancreas MRI GUI

This project provides a local Napari-based GUI for pancreas MRI workflows.

## Prerequisites

- Windows, macOS, or Linux
- Internet connection to download packages

## 1) Install Anaconda

1. Go to the official Anaconda download page: https://www.anaconda.com/download
2. Download the installer for your operating system.
3. Run the installer and complete installation.

After installation, open:
- **Anaconda Prompt** (Windows), or
- a terminal where `conda` is available (macOS/Linux).

## 2) Create the environment from `environment.yml`

In the project root directory (where `environment.yml` exists), run:

```bash
conda env create -f environment.yml
```

If the environment already exists and you want to update it:

```bash
conda env update -f environment.yml --prune
```

## 3) Activate the environment

```bash
conda activate pancrea_mri_gui
```

## 4) Run the GUI

From the project root directory, run:

```bash
python napari_gui.py
```

The Napari GUI window should open.

## Troubleshooting

- If `conda` is not recognized, reopen your terminal (or use Anaconda Prompt).
- If environment creation fails, verify internet access and retry.
- If the GUI does not launch, confirm that the environment is activated before running `python napari_gui.py`.
