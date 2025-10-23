import os
import cv2
import torch
import numpy as np
from tabulate import tabulate
from tensorflow.keras.models import model_from_json
import torch.nn as nn

# ========================================================================
# 1. U-NET MODEL ARCHITECTURE
# ========================================================================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.double_conv(x)

class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_channels, out_channels))
    def forward(self, x): return self.maxpool_conv(x)

class Up(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)
    def forward(self, x1, x2):
        x1 = self.up(x1)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    def forward(self, x): return self.conv(x)

class UNet(nn.Module):
    def __init__(self, n_channels=3, n_classes=3):
        super(UNet, self).__init__()
        self.inc = DoubleConv(n_channels, 64)
        self.down1, self.down2, self.down3, self.down4 = Down(64, 128), Down(128, 256), Down(256, 512), Down(512, 1024)
        self.up1, self.up2, self.up3, self.up4 = Up(1024, 512), Up(512, 256), Up(256, 128), Up(128, 64)
        self.outc = OutConv(64, n_classes)
    def forward(self, x):
        x1 = self.inc(x); x2 = self.down1(x1); x3 = self.down2(x2); x4 = self.down3(x3); x5 = self.down4(x4)
        x = self.up1(x5, x4); x = self.up2(x, x3); x = self.up3(x, x2); x = self.up4(x, x1)
        return torch.sigmoid(self.outc(x))

# ========================================================================
# 2. METRIC CALCULATION FUNCTIONS
# ========================================================================
def calculate_mse(img_in, img_out):
    """Calculates Mean Squared Error. A lower value is better."""
    err = np.sum((img_in.astype("float") - img_out.astype("float")) ** 2)
    err /= float(img_in.shape[0] * img_in.shape[1])
    return err

def uie_psnr(img_in, img_out):
    """Calculates Peak Signal-to-Noise Ratio. A higher value is better."""
    mse = np.mean((img_in.astype(np.float64) - img_out.astype(np.float64)) ** 2)
    if mse == 0: return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))

def uie_ssim(img1, img2):
    """Calculates Structural Similarity Index. A higher value is better."""
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    img1, img2 = img1.astype(np.float64), img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    ssim_val = 0
    for i in range(img1.shape[2]):
        mu1 = cv2.filter2D(img1[:,:,i], -1, window)[5:-5, 5:-5]
        mu2 = cv2.filter2D(img2[:,:,i], -1, window)[5:-5, 5:-5]
        mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2
        sigma1_sq = cv2.filter2D(img1[:,:,i] ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
        sigma2_sq = cv2.filter2D(img2[:,:,i] ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
        sigma12 = cv2.filter2D(img1[:,:,i] * img2[:,:,i], -1, window)[5:-5, 5:-5] - mu1_mu2
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        ssim_val += ssim_map.mean()
    return ssim_val / img1.shape[2]

# ========================================================================
# 3. MAIN EVALUATION FUNCTION
# ========================================================================
def run_evaluation(input_dir, reference_dir, dataset_name):
    print(f"\n\n--- Starting Evaluation on {dataset_name} ---")
    
    unet_output_dir = f'unet_output_{dataset_name}/'
    funie_output_dir = f'funie_gan_output_{dataset_name}/'
    
    # --- Generate U-Net Results ---
    print(f"--- Generating U-Net images for {dataset_name} ---")
    if not os.path.exists(unet_output_dir): os.makedirs(unet_output_dir)
    device = torch.device('cpu')
    unet_model = UNet().to(device)
    unet_model.load_state_dict(torch.load('unet_final.pth', map_location=device))
    unet_model.eval()
    for img_name in sorted(os.listdir(input_dir)):
        img = cv2.imread(os.path.join(input_dir, img_name), cv2.IMREAD_COLOR)
        if img is None: continue
        img_resized = cv2.resize(img, (256, 256))
        input_tensor = torch.from_numpy(cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        with torch.no_grad():
            output_tensor = unet_model(input_tensor.to(device))
        output_img = output_tensor.squeeze().permute(1, 2, 0).cpu().numpy() * 255.0
        output_img = cv2.cvtColor(output_img.astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(unet_output_dir, img_name), output_img)
    print("U-Net evaluation complete.")

    # --- Generate FUnIE-GAN Results ---
    print(f"\n--- Generating FUnIE-GAN images for {dataset_name} ---")
    from TF_Keras.utils.data_utils import getPaths, read_and_resize, preprocess, deprocess
    if not os.path.exists(funie_output_dir): os.makedirs(funie_output_dir)
    with open("TF_Keras/models/gen_p.json", "r") as json_file:
        funie_gan = model_from_json(json_file.read())
    funie_gan.load_weights("TF_Keras/models/gen_p.h5")
    for img_path in getPaths(input_dir):
        img = read_and_resize(img_path, (256, 256))
        if img is None: continue
        im = np.expand_dims(preprocess(img), axis=0)
        gen_img = deprocess(funie_gan.predict(im))[0].astype('uint8')
        cv2.imwrite(os.path.join(funie_output_dir, os.path.basename(img_path)), gen_img)
    print("FUnIE-GAN evaluation complete.")

    # --- Calculate and Compare Metrics ---
    print("\n--- Calculating final scores ---")
    results = []
    # UPDATED: Added MSE columns to the headers
    headers = ["Image", "PSNR (U-Net)", "PSNR (GAN)", "SSIM (U-Net)", "SSIM (GAN)", "MSE (U-Net)", "MSE (GAN)"]
    for img_name in sorted(os.listdir(unet_output_dir)):
        unet_img = cv2.imread(os.path.join(unet_output_dir, img_name), cv2.IMREAD_COLOR)
        funie_img = cv2.imread(os.path.join(funie_output_dir, img_name), cv2.IMREAD_COLOR)
        ref_img = cv2.imread(os.path.join(reference_dir, img_name), cv2.IMREAD_COLOR)
        if unet_img is None or funie_img is None or ref_img is None: continue

        ref_img_resized = cv2.resize(ref_img, (256, 256))
        
        # Calculate all metrics for both models
        psnr_unet = uie_psnr(unet_img, ref_img_resized)
        ssim_unet = uie_ssim(unet_img, ref_img_resized)
        mse_unet = calculate_mse(unet_img, ref_img_resized)
        
        psnr_gan = uie_psnr(funie_img, ref_img_resized)
        ssim_gan = uie_ssim(funie_img, ref_img_resized)
        mse_gan = calculate_mse(funie_img, ref_img_resized)
        
        # UPDATED: Added MSE values to the results list
        results.append([img_name,
                        f"{psnr_unet:.2f}", f"{psnr_gan:.2f}",
                        f"{ssim_unet:.4f}", f"{ssim_gan:.4f}",
                        f"{mse_unet:.2f}", f"{mse_gan:.2f}"
                        ])
    
    print(f"\n--- FINAL QUANTITATIVE COMPARISON ({dataset_name}) ---")
    print(tabulate(results, headers=headers, floatfmt=".4f"))
    print("\nNote: For PSNR/SSIM, higher is better. For MSE, lower is better.")


# ========================================================================
# 4. RUN BOTH EVALUATIONS
# ========================================================================
if __name__ == '__main__':
    run_evaluation(input_dir='data/UIEB/test/input/', 
                   reference_dir='data/UIEB/test/gt/', 
                   dataset_name='UIEB_Test_Set')
                   
    run_evaluation(input_dir='data/test/A/', 
                   reference_dir='data/test/GTr_A/', 
                   dataset_name='Original_Test_Set')