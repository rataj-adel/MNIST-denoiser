# MNIST Image Denoiser — Streamlit demo

Interactive demo for the MNIST denoising autoencoder (Latent 32 / Latent 64).

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit app (the demo) |
| `model.py` | Autoencoder class (identical to the notebook) + inference helpers |
| `utils.py` | Noise, preprocessing, metrics (MSE/PSNR/SSIM), rendering |
| `train_model.py` | The notebook converted to a script (trains + saves weights) |
| `models/` | Put `model_32.pt` and `model_64.pt` here |
| `assets/notebook_history.json` | Training curves taken from the notebook output |

## 1) Get the weights
Your notebook already saves them (Section 7). Download `model_32.pt` and `model_64.pt`
from Colab and place them in `models/`.

No weights? Either run
```bash
python train_model.py            # 30 epochs, same as the notebook (writes models/*.pt)
```
or just open the app: it offers a "Train models now" button.

## 2) Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 3) Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repo (**include** `models/model_32.pt` and `models/model_64.pt`, ~2 MB each).
2. share.streamlit.io -> New app -> pick the repo -> main file: `app.py`.
3. Deploy. The MNIST test set is downloaded automatically on first run.
