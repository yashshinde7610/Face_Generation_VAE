# compute_psnr.py
import os, pickle, random, csv
import torch
import torch.nn.functional as F
from torchvision import transforms
from torch.utils.data import DataLoader
from PIL import Image
import numpy as np

from net import VAE   # adjust import if path different

# Config (match values from your VAE.py)
im_size = 64
batch_size = 64
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
val_frac = 0.10

def normalize_to_neg1_1(tensor):
    return tensor * 2.0 - 1.0

transform_val = transforms.Compose([
    transforms.Resize((im_size, im_size)),
    transforms.CenterCrop(im_size),
    transforms.ToTensor(),
    transforms.Lambda(normalize_to_neg1_1)
])

class ListImageDataset(torch.utils.data.Dataset):
    def __init__(self, items, transform=None):
        self.items = list(items)
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        if isinstance(it, str) and os.path.exists(it):
            img = Image.open(it).convert('RGB')
        elif isinstance(it, (bytes, bytearray)):
            from io import BytesIO
            img = Image.open(BytesIO(it)).convert('RGB')
        elif isinstance(it, np.ndarray):
            arr = it
            if arr.dtype != np.uint8:
                if arr.max() <= 1.0 and arr.min() >= 0.0:
                    arr = (arr * 255.0).clip(0,255)
                elif arr.max() <= 1.0 and arr.min() >= -1.0:
                    arr = ((arr * 0.5 + 0.5) * 255.0).clip(0,255)
                arr = arr.astype(np.uint8)
            if arr.ndim == 3 and arr.shape[0] == 3:
                arr = np.transpose(arr, (1,2,0))
            img = Image.fromarray(arr)
        else:
            raise TypeError("Unsupported item type")
        if self.transform:
            return self.transform(img)
        else:
            arr = np.asarray(img, dtype=np.float32)
            arr = np.transpose(arr, (2,0,1))/127.5 - 1.0
            return torch.from_numpy(arr).float()

def batch_psnr(recon, target, data_range=1.0):
    # --- FIX: Resize recon to match target size ---
    if recon.shape[2:] != target.shape[2:]:
        recon = F.interpolate(recon, size=target.shape[2:], mode='bilinear', align_corners=False)

    recon01 = (recon + 1.0) * 0.5
    target01 = (target + 1.0) * 0.5

    mse_per_image = torch.mean((recon01 - target01).view(recon01.size(0), -1) ** 2, dim=1)
    mse_per_image = torch.clamp(mse_per_image, min=1e-10)
    psnr = 10.0 * torch.log10((data_range ** 2) / mse_per_image)
    return psnr

# load combined folds like your training script
all_items = []
for fold_idx in range(5):
    pkl_path = f"data_fold_{fold_idx}.pkl"
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"Missing fold: {pkl_path}")
    with open(pkl_path, 'rb') as f:
        fold_data = pickle.load(f)
        all_items.extend(fold_data)

random.shuffle(all_items)
n_val = max(1, int(len(all_items) * val_frac))
val_items = all_items[-n_val:]
val_dataset = ListImageDataset(val_items, transform=transform_val)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

# prepare model and weights
model = VAE(zsize=512, layer_count=5).to(device)
ckpt = None
for candidate in ("VAEmodel_best.pkl", "VAEmodel_final.pkl"):
    if os.path.exists(candidate):
        ckpt = candidate
        break
if ckpt is None:
    raise FileNotFoundError("No model checkpoint found (VAEmodel_best.pkl or VAEmodel_final.pkl)")

model.load_state_dict(torch.load(ckpt, map_location=device))
model.eval()

all_psnrs = []
with torch.no_grad():
    for xb in val_loader:
        if isinstance(xb, (list, tuple)):
            xb = xb[0]
        xb = xb.to(device)
        recon, mu, logvar = model(xb)
        psnrs = batch_psnr(recon, xb)    # returns tensor on device
        all_psnrs.extend(psnrs.cpu().tolist())

# summary
import statistics
mean_psnr = statistics.mean(all_psnrs)
median_psnr = statistics.median(all_psnrs)
min_psnr = min(all_psnrs)
max_psnr = max(all_psnrs)
print(f"Computed PSNR over {len(all_psnrs)} val images")
print(f"Mean PSNR: {mean_psnr:.3f} dB  Median: {median_psnr:.3f}  Min: {min_psnr:.3f}  Max: {max_psnr:.3f}")

# save per-image PSNRs
out_csv = "psnr_values_val.csv"
with open(out_csv, "w", newline="") as cf:
    writer = csv.writer(cf)
    writer.writerow(["image_index","psnr_db"])
    for i,p in enumerate(all_psnrs):
        writer.writerow([i, f"{p:.6f}"])
print(f"Saved per-image PSNRs -> {out_csv}")
