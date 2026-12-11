import os
import random
import numpy as np
import cv2
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

# ==========================================
# PART 1: CONFIGURATION
# ==========================================
CONFIG = {
    'DATA_DIR': './steel_data',
    'MODEL_SAVE_PATH': 'steel_brain.pth',
    'IMG_SIZE': 256,
    'EPOCHS': 15,
    'BATCH_SIZE': 4,
    'LR': 1e-3,
    'DEVICE': 'cuda' if torch.cuda.is_available() else 'cpu',
    'MICRONS_PER_PIXEL': 0.5,  # Calibration: 1 pixel = 0.5 microns
}

print(f"⚙️ REAL-STEEL AI SYSTEM INITIALIZED ON: {CONFIG['DEVICE'].upper()}")


# ==========================================
# PART 2: SMART DATA LOADER
# ==========================================
class RealSteelDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = Path(root_dir)
        self.images_dir = self.root_dir / 'images'
        self.masks_dir = self.root_dir / 'masks'

        self.image_files = sorted(
            [f for f in self.images_dir.iterdir() if f.is_file()],
            key=lambda x: x.stem
        )
        self.mask_files = sorted(
            [f for f in self.masks_dir.iterdir() if f.is_file()],
            key=lambda x: x.stem
        )

        if len(self.image_files) != len(self.mask_files):
            print(f"⚠️ WARNING: Found {len(self.image_files)} images but {len(self.mask_files)} masks.")

        if len(self.image_files) == 0:
            raise RuntimeError(f"No files found in {self.images_dir}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = str(self.image_files[idx])
        mask_path = str(self.mask_files[idx])

        # Load & Resize
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        img = cv2.resize(img, (CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE']))
        mask = cv2.resize(mask, (CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE']), interpolation=cv2.INTER_NEAREST)

        # Normalize
        img = img.astype(np.float32) / 255.0
        mask = mask.astype(np.float32) / 255.0

        # Binarize mask
        mask[mask > 0.5] = 1.0
        mask[mask <= 0.5] = 0.0

        # Add channel dims
        img = np.expand_dims(img, axis=0)
        mask = np.expand_dims(mask, axis=0)

        return torch.from_numpy(img), torch.from_numpy(mask)


# ==========================================
# PART 3: THE BRAIN (U-Net)
# ==========================================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, n_channels=1, n_classes=1):
        super(UNet, self).__init__()
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
        self.up1 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.conv_up1 = DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv_up2 = DoubleConv(256, 128)
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv_up3 = DoubleConv(128, 64)
        self.outc = nn.Conv2d(64, n_classes, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x = self.up1(x4)
        x = torch.cat([x, x3], dim=1)
        x = self.conv_up1(x)
        x = self.up2(x)
        x = torch.cat([x, x2], dim=1)
        x = self.conv_up2(x)
        x = self.up3(x)
        x = torch.cat([x, x1], dim=1)
        x = self.conv_up3(x)
        return self.outc(x)


# ==========================================
# PART 4: METALLURGIST LOGIC
# ==========================================
def calculate_astm_grain_size(mask_pred):
    """
    Takes a binary mask (256x256), counts grains, and applies ASTM E112 formula.
    """
    mask_uint8 = (mask_pred * 255).astype(np.uint8)

    # Invert to count grains (assuming boundaries are white, grains are black)
    # If your mask has grains as white, remove the _INV flag.
    _, binary = cv2.threshold(mask_uint8, 127, 255, cv2.THRESH_BINARY)

    # Morphological cleaning to separate touching grains slightly
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    # Count grains
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    num_grains = num_labels - 1  # Subtract background

    # Calculate Area
    img_area_pixels = mask_pred.shape[0] * mask_pred.shape[1]
    pixel_area_mm2 = (CONFIG['MICRONS_PER_PIXEL'] / 1000) ** 2
    img_area_mm2 = img_area_pixels * pixel_area_mm2

    if num_grains == 0 or img_area_mm2 == 0:
        return 0, 0

    # Calculate G
    N_A = num_grains / img_area_mm2  # Grains per mm^2
    if N_A > 0:
        G = (3.321928 * np.log10(N_A)) - 2.954
    else:
        G = 0

    return num_grains, round(G, 2)


# ==========================================
# PART 5: TRAINING ROUTINE
# ==========================================
def train_model():
    if not os.path.exists(CONFIG['DATA_DIR']):
        print(f"❌ ERROR: Data folder '{CONFIG['DATA_DIR']}' not found!")
        return

    print("\n🔬 LOADING DATASET...")
    dataset = RealSteelDataset(CONFIG['DATA_DIR'])

    # Simple split
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_ds, _ = torch.utils.data.random_split(dataset, [train_size, test_size])

    train_loader = DataLoader(train_ds, batch_size=CONFIG['BATCH_SIZE'], shuffle=True)

    model = UNet(n_channels=1, n_classes=1).to(CONFIG['DEVICE'])
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['LR'])
    criterion = nn.BCEWithLogitsLoss()

    print(f"🔥 Training on {train_size} images for {CONFIG['EPOCHS']} epochs...")
    model.train()

    for epoch in range(CONFIG['EPOCHS']):
        epoch_loss = 0
        for imgs, masks in train_loader:
            imgs = imgs.to(CONFIG['DEVICE'])
            masks = masks.to(CONFIG['DEVICE'])

            optimizer.zero_grad()
            preds = model(imgs)
            loss = criterion(preds, masks)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        print(f"   Epoch {epoch + 1}/{CONFIG['EPOCHS']} | Loss: {epoch_loss / len(train_loader):.4f}")

    # --- SAVE THE MODEL ---
    torch.save(model.state_dict(), CONFIG['MODEL_SAVE_PATH'])
    print(f"\n💾 SUCCESS: Brain saved to '{CONFIG['MODEL_SAVE_PATH']}'")
    print("   You can now run this script in 'predict' mode.")


# ==========================================
# PART 6: PREDICTION ROUTINE (THE NEW PART)
# ==========================================
def analyze_specific_image(image_path):
    """
    Loads the saved model and analyzes a single image file.
    """
    # 1. Validation
    if not os.path.exists(CONFIG['MODEL_SAVE_PATH']):
        print("❌ ERROR: No trained brain found. Please set MODE = 'train' first.")
        return
    if not os.path.exists(image_path):
        print(f"❌ ERROR: Image file '{image_path}' not found.")
        return

    # 2. Load Model
    print(f"\n🧠 Loading AI Brain from {CONFIG['MODEL_SAVE_PATH']}...")
    model = UNet(n_channels=1, n_classes=1).to(CONFIG['DEVICE'])
    model.load_state_dict(torch.load(CONFIG['MODEL_SAVE_PATH'], map_location=CONFIG['DEVICE']))
    model.eval()

    # 3. Process Image
    original_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if original_img is None:
        print("❌ Error reading image. Check file format.")
        return

    img_resized = cv2.resize(original_img, (CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE']))
    img_norm = img_resized.astype(np.float32) / 255.0

    # Add dimensions: (H, W) -> (1, 1, H, W)
    input_tensor = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0).to(CONFIG['DEVICE'])

    # 4. Predict
    with torch.no_grad():
        pred_logits = model(input_tensor)
        pred_mask = torch.sigmoid(pred_logits).cpu().numpy()[0][0]

    # 5. Interpret Results
    pred_binary = (pred_mask > 0.5).astype(np.uint8)
    grains, astm = calculate_astm_grain_size(pred_binary)

    print("-" * 40)
    print(f"📄 REPORT FOR: {os.path.basename(image_path)}")
    print("-" * 40)
    print(f"   • Detected Grains: {grains}")
    print(f"   • ASTM Grain Size: {astm}")
    print("-" * 40)

    # 6. Visualize Result (Optional)
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Original Image")
    plt.imshow(img_resized, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title(f"AI Prediction (ASTM G={astm})")
    plt.imshow(pred_binary, cmap='magma')
    plt.axis('off')

    out_name = "analysis_result.png"
    plt.savefig(out_name)
    print(f"🖼️  Visual report saved to '{out_name}'")


# ==========================================
# PART 7: MAIN ENTRY POINT
# ==========================================
if __name__ == '__main__':
    # !!! CHANGE THIS VARIABLE TO SWITCH MODES !!!
    # Options: 'train' (to learn) or 'predict' (to use)
    MODE = 'predict'

    # The image you want to test when in 'predict' mode
    TEST_IMAGE = './steel_data/images/RG1_1_1.jpg'

    if MODE == 'train':
        train_model()

    elif MODE == 'predict':
        analyze_specific_image(TEST_IMAGE)

    else:
        print("Unknown mode. Use 'train' or 'predict'.")