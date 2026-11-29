# Deep Learning Image & Video Steganography

A TensorFlow/Keras deep learning steganography project for hiding and revealing secret images and videos inside cover media, configured to run locally in your IDE without Google Colab or Google Drive dependencies.

---

## Architecture Overview

The end-to-end model (`2,650,656` parameters, `224×224×3` RGB inputs) consists of four stages defined in [`steg_utils.py`](Deep-Learning-Projects/steg_utils.py):

1. **Prepare Network (`prep_*`)**: Multi-scale `3×3`, `4×4`, and `5×5` convolutional branches that extract features from the secret image.
2. **Hiding Network (`hide_*` → `hide_conv_f`)**: Concatenates the prepared secret features with the cover image to produce the stego/container image.
3. **Noise Layer**: `GaussianNoise(0.1)` during training to improve robustness of the hidden representation.
4. **Reveal Network (`revl_*` → `revl_conv_f`)**: Multi-scale `3×3`, `4×4`, and `5×5` convolutional branches that reconstruct the secret image from the container image.

- **Normalization**: Channel-wise ImageNet z-score normalization (`normalize_batch` / `denormalize_batch`).
- **Loss**: Weighted MSE (`1.0` for container vs. cover image, `0.75` for revealed vs. secret image).

---

## Project Structure

```text
DL_project/
├── .venv/                              # Python 3.11 virtual environment + Jupyter kernel
├── .vscode/
│   └── settings.json                   # Default IDE Python interpreter (.venv)
├── requirements.txt                    # Project Python dependencies
├── README.md                           # Project documentation (this file)
└── Deep-Learning-Projects/
    ├── steg_utils.py                   # Shared model, preprocessing, shuffling & data utilities
    ├── stegonography_model_training.ipynb  # Train the full Prepare+Hide+Reveal model
    ├── split_model.ipynb               # Split trained model into hide2.h5 & reveal2.h5
    ├── image_hide.ipynb                # Hide a secret image inside a cover image
    ├── reveal_image.ipynb              # Reveal a secret image from a container image
    ├── video_trimming.ipynb            # Trim cover & secret videos (ffmpeg or OpenCV)
    ├── video_hide.ipynb                # Frame-by-frame video hiding
    ├── video_reveal.ipynb              # Frame-by-frame video revealing
    ├── data/                           # Local images, .npz test sets, and sample videos
    ├── models/                         # Saved models (steg_model_*.h5, hide2.h5, reveal2.h5)
    └── outputs/                        # Generated container/revealed images, videos & logs
```

---

## Running in the IDE

1. Open any `.ipynb` notebook in `Deep-Learning-Projects/`.
2. Select the **`Python 3.11 (DL Steganography)`** kernel (`.venv/bin/python`) from the notebook kernel picker.
3. Click **Run All**.

### Recommended Execution Order

- **Image Steganography** (using existing `models/hide2.h5` and `models/reveal2.h5`):
  1. `Deep-Learning-Projects/image_hide.ipynb` → outputs `outputs/container3.png`
  2. `Deep-Learning-Projects/reveal_image.ipynb` → outputs `outputs/secretout3.png`

- **Video Steganography**:
  1. *(Optional)* `Deep-Learning-Projects/video_trimming.ipynb` → trims `data/cover_video.mp4` and `data/secret_video.mp4`
  2. `Deep-Learning-Projects/video_hide.ipynb` → outputs `outputs/container_video_out.mp4`
  3. `Deep-Learning-Projects/video_reveal.ipynb` → outputs `outputs/secret_video_out.mp4`

- **Training & Exporting Models**:
  1. `Deep-Learning-Projects/stegonography_model_training.ipynb` → trains and saves `models/steg_model_best.h5`, `models/steg_model_latest.h5`, and `outputs/model_history.csv`
  2. `Deep-Learning-Projects/split_model.ipynb` → exports `models/hide2.h5` (encoder) and `models/reveal2.h5` (decoder)

---

## Using Your Own Data

`ensure_sample_data()` in `steg_utils.py` auto-generates synthetic sample data if `data/` is empty. To use your own media:

- **Image inference**: Replace `Deep-Learning-Projects/data/sample_secret.png` and `data/sample_cover.jpg`.
- **Video inference**: Replace `Deep-Learning-Projects/data/secret_video.mp4` and `data/cover_video.mp4`.
- **Full training**: Place training/validation images in:
  - `data/cover_image/samples/` and `data/secret_image/samples/`
  - `data/cover_image_val/samples/` and `data/secret_image_val/samples/`
  - Increase `EPOCHS` (e.g., `50`–`100`) and `BATCH_SIZE` in `stegonography_model_training.ipynb`.

---

## Terminal / JupyterLab Setup (Manual)

If you want to recreate the environment or launch JupyterLab from a terminal:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name dl-steganography --display-name "Python 3.11 (DL Steganography)"

cd Deep-Learning-Projects
jupyter lab
```
