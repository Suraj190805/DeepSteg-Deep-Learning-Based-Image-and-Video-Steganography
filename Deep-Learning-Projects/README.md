# Steganography (Deep Learning Image & Video Steganography)

Deep Learning technique in steganography with multimedia network security, configured to run locally in this IDE.

## Local Setup (Already Configured)
- **Virtual Environment**: `.venv/` (Python 3.11 with TensorFlow, Keras, OpenCV, scikit-image, Pillow, Matplotlib, Jupyter)
- **Jupyter Kernel**: `Python 3.11 (DL Steganography)` (configured in `.vscode/settings.json`)
- **Local Directories** (auto-created with sample data if empty):
  - `Deep-Learning-Projects/data/` — training/validation images, `.npz` test arrays, sample images & videos
  - `Deep-Learning-Projects/models/` — trained model checkpoints (`steg_model_best.h5`, `steg_model_latest.h5`, `hide2.h5`, `reveal2.h5`)
  - `Deep-Learning-Projects/outputs/` — generated container/revealed images, videos, epoch previews, and `model_history.csv`

## Running in the IDE
Open any notebook in `Deep-Learning-Projects/` and select the **Python 3.11 (DL Steganography)** kernel (`.venv/bin/python`):
1. `stegonography_model_training.ipynb` — Train the Prepare + Hiding + Reveal CNN
2. `split_model.ipynb` — Split the trained model into `models/hide2.h5` and `models/reveal2.h5`
3. `image_hide.ipynb` — Embed a secret image into a cover image (`outputs/container3.png`)
4. `reveal_image.ipynb` — Extract the secret image from `outputs/container3.png` (`outputs/secretout3.png`)
5. `video_trimming.ipynb` — Trim cover and secret videos (uses `ffmpeg` if available, or OpenCV fallback)
6. `video_hide.ipynb` — Embed a secret video into a cover video (`outputs/container_video_out.mp4`)
7. `video_reveal.ipynb` — Extract the secret video (`outputs/secret_video_out.mp4`)
