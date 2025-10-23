# A U-Net Based Approach for Underwater Image Enhancement

This is the official code repository for the paper: "A U-Net Based Approach for Underwater Image Enhancement and a Comparative Analysis with Generative Adversarial Networks" by Bala Sathwik.

This project compares a standard U-Net model against the FUnIE-GAN model for underwater image enhancement.

## Results

Our U-Net model demonstrated the strongest performance across all standard metrics, confirming its stability and accuracy.

| Model | Avg. PSNR (dB) ↑ | Avg. SSIM ↑ | Avg. MSE ↓ |
| :--- | :---: | :---: | :---: |
| **U-Net (Ours)** | **19.34** | **0.7205** | **807.36** |
| FUnIE-GAN | 14.56 | 0.6319 | 2716.35 |

## How to Run

1.  **Clone this repository:**
    ```bash
    git clone [https://github.com/balasathwiknagothu/UIE_UNet_vs_GAN.git](https://github.com/balasathwiknagothu/UIE_UNet_vs_GAN.git)
    cd UIE_UNet_vs_GAN
    ```

2.  **Create environment and install dependencies:**
    ```bash
    python -m venv venv
    .\venv\Scripts\activate
    pip install -r requirements.txt
    ```

3.  **Download Model Weights:**
    You must download the pre-trained models and place them in the correct folders.

    * **U-Net (Ours):** Download `unet_final.pth` from:
        [**https://drive.google.com/file/d/1NHOUWsTICi7zPLlmEpmUke2Dc8xnIN4N/view?usp=sharing**]
        * Place this file in the main `UIE_UNet_vs_GAN` folder.

    * **FUnIE-GAN:** Download `gen_p.h5` and `gen_p.json` from:
        [**https://drive.google.com/file/d/1leJ3DYgXVLLu56maZDkztbvGRFno5U1A/view?usp=sharing**]
        [**https://drive.google.com/file/d/1JXoOeDftKOpVkFx7H3WLCL_IONzOnuAV/view?usp=sharing**]
        * Place these files inside the `TF_Keras/models/` folder.

4.  **Download Datasets:**
    * This project uses the **UIEB Dataset** ([link](https://www.kaggle.com/datasets/larjeck/uieb-dataset-raw)) and another test set.
    * Please download the data and place it according to the paths in `evaluate_all.py` (e.g., `data/UIEB/test/input/` and `data/test/A/`).

5.  **Run the evaluation:**
    ```bash
    python evaluate_all.py
    ```