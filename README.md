# OCR Project

This repository contains handwritten OCR training and inference scripts.

## Project Layout

- `scripts/train/` training scripts
- `scripts/infer/` inference scripts
- `scripts/app/` Tkinter app scripts
- `models/` trained model files
- `data/datasets/` training datasets
- `data/samples/images/` sample prediction images

## Dataset Download Instructions

Your training scripts use two dataset groups:

1. A-Z handwritten alphabet dataset (CSV)
2. MNIST IDX gzip files (digits)

### 1) A-Z Handwritten Alphabet CSV

Download:
- Kaggle: `A-Z Handwritten Alphabets in CSV format`
- URL: `https://www.kaggle.com/datasets/sachinpatel21/az-handwritten-alphabets-in-csv-format`

After downloading, place:
- `A_Z Handwritten Data.csv`

into:
- `data/datasets/`

### 2) MNIST IDX gzip files

Download these 4 files:
- `train-images-idx3-ubyte.gz`
- `train-labels-idx1-ubyte.gz`
- `t10k-images-idx3-ubyte.gz`
- `t10k-labels-idx1-ubyte.gz`

You can get them from the official MNIST source page:
- `http://yann.lecun.com/exdb/mnist/`

After downloading, place all 4 files into:
- `data/datasets/`

## Data Setup Policy

- Datasets/models are intentionally not committed to Git (to keep repository size pushable to GitHub).
- Each user downloads and installs datasets locally into `data/datasets/`.

## Notes

- Some older scripts still reference historical absolute paths and may need path updates if used directly.
- Main app credentials:
  - `admin` / `123`
  - `user` / `123`
