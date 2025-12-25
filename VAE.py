from __future__ import print_function
import os
import time
import random
import pickle
import io
import sys
import csv

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from torchvision.models import vgg16, VGG16_Weights

import torch.amp
from torch.optim.lr_scheduler import ReduceLROnPlateau

from net import *   # must define VAE(zsize=..., layer_count=...)

# -------------------- USER CONFIG (VRAM-friendly defaults) --------------------
im_size = 64                # input size
batch_size = 24             # reduced to fit ~4GB VRAM (tweak as needed)
z_size = 512
train_epochs = 8            # run 8 epochs by default
lr = 5e-5
weight_decay = 1e-5
num_workers = 0             # set 0 on Windows (safest)
val_frac = 0.10
patience = 4
kl_anneal_epochs = 20
report_every = 50
use_amp = True              # automatic mixed precision (saves memory)
edge_weight = 0.01
perceptual_weight = 0.15    # small perceptual weight (tune 0.05-0.35)
sample_n = 16               # generation sample size (smaller)
save_every_epoch = True     # save checkpoint each epoch
results_rec_dir = "results_rec"
results_gen_dir = "results_gen"
psnr_csv = "val_psnr_log.csv"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Turn off cudnn.benchmark to avoid small extra VRAM spikes
torch.backends.cudnn.benchmark = False
# -----------------------------------------------------------------------------


def normalize_to_neg1_1(tensor):
    return tensor * 2.0 - 1.0


# ---------- Transforms ----------
def get_transform(im_size):
    return transforms.Compose([
        transforms.Resize((im_size, im_size)),
        transforms.CenterCrop(im_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Lambda(normalize_to_neg1_1)
    ])


def get_transform_val(im_size):
    return transforms.Compose([
        transforms.Resize((im_size, im_size)),
        transforms.CenterCrop(im_size),
        transforms.ToTensor(),
        transforms.Lambda(normalize_to_neg1_1)
    ])


# ---------- Dataset wrapper ----------can load in
#File paths (strings): It loads the image from the disk (Image.open(it)).

# Raw bytes: Useful if images are loaded from a stream or a compressed archive.

# NumPy arrays
class ListImageDataset(Dataset):
    def __init__(self, items, transform=None):
        self.items = list(items)
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def _np_to_pil(self, arr):
        if arr.dtype != np.uint8:
            if arr.max() <= 1.0 and arr.min() >= 0.0:
                arr = (arr * 255.0).clip(0, 255)
            elif arr.max() <= 1.0 and arr.min() >= -1.0:
                arr = ((arr * 0.5 + 0.5) * 255.0).clip(0, 255)
            arr = arr.astype(np.uint8)
        if arr.ndim == 3 and arr.shape[0] == 3:
            arr = np.transpose(arr, (1, 2, 0))
        return Image.fromarray(arr)

    def __getitem__(self, idx):
        it = self.items[idx]
        if isinstance(it, str) and os.path.exists(it):
            img = Image.open(it).convert('RGB')
        elif isinstance(it, (bytes, bytearray)):
            img = Image.open(io.BytesIO(it)).convert('RGB')
        elif isinstance(it, np.ndarray):
            img = self._np_to_pil(it)
        else:
            if isinstance(it, str):
                raise FileNotFoundError(f"Image path not found: {it}")
            else:
                raise TypeError(f"Unsupported data item type: {type(it)}")

        if self.transform is not None:
            return self.transform(img)

        arr = np.asarray(img, dtype=np.float32)
        arr = np.transpose(arr, (2, 0, 1)) / 127.5 - 1.0
        return torch.from_numpy(arr).float()


# ---------- Loss ----------
def loss_function(recon_x, x, mu, logvar, kl_weight=1.0):
    if recon_x.shape[2:] != x.shape[2:]:
        recon_x = F.interpolate(recon_x, size=x.shape[2:], mode='bilinear', align_corners=False)
    rec_loss = torch.mean((recon_x - x) ** 2)
    kld = -0.5 * torch.mean(torch.mean(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
    return rec_loss, kld * 0.1 * kl_weight


# ---------- Edge loss (Sobel) ----------
_sobel_kernels = None


def _get_sobel_kernels(device_, dtype_):
    global _sobel_kernels
    if _sobel_kernels is not None:
        kx, ky, dev, dty = _sobel_kernels
        if dev == device_ and dty == dtype_:
            return kx, ky
    kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[-1, -2, -1],
                   [0, 0, 0],
                   [1, 2, 1]], dtype=np.float32)
    kx_t = torch.from_numpy(kx).view(1, 1, 3, 3).to(device=device_, dtype=dtype_)
    ky_t = torch.from_numpy(ky).view(1, 1, 3, 3).to(device=device_, dtype=dtype_)
    _sobel_kernels = (kx_t, ky_t, device_, dtype_)
    return kx_t, ky_t


def gradient_magnitude_gray(img):
    gray = 0.299 * img[:, 0:1, :, :] + 0.587 * img[:, 1:2, :, :] + 0.114 * img[:, 2:3, :, :]
    kx, ky = _get_sobel_kernels(gray.device, gray.dtype)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    grad = torch.sqrt(gx * gx + gy * gy + 1e-6)
    return grad


def edge_loss_fn(x, recon):
    if recon.shape[2:] != x.shape[2:]:
        recon = F.interpolate(recon, size=x.shape[2:], mode='bilinear', align_corners=False)
    gx = gradient_magnitude_gray(x)
    grec = gradient_magnitude_gray(recon)
    return torch.mean((grec - gx) ** 2)


# ---------- Utility: save image grid ----------
def save_reconstructions(x_orig, x_rec, epoch, step, out_dir=results_rec_dir):
    os.makedirs(out_dir, exist_ok=True)
    if x_rec.shape[2:] != x_orig.shape[2:]:
        x_rec = F.interpolate(x_rec, size=x_orig.shape[2:], mode='bilinear', align_corners=False)
    grid = torch.cat([x_orig, x_rec]) * 0.5 + 0.5
    save_image(grid.cpu(), os.path.join(out_dir, f'sample_{epoch}_{step}.png'))


def save_generations(decoder, sample_z, epoch, step, out_dir=results_gen_dir):
    os.makedirs(out_dir, exist_ok=True)
    with torch.no_grad():
        gen = decoder(sample_z)
        if gen.shape[2:] != (im_size, im_size):
            gen = F.interpolate(gen, size=(im_size, im_size), mode='bilinear', align_corners=False)
        gen = gen * 0.5 + 0.5
        save_image(gen.cpu(), os.path.join(out_dir, f'gen_{epoch}_{step}.png'))


# ---------- PSNR helper ----------
def batch_psnr(recon, target, data_range=1.0):
    # Resize recon to match target if needed
    if recon.shape[2:] != target.shape[2:]:
        recon = F.interpolate(recon, size=target.shape[2:], mode='bilinear', align_corners=False)

    # Normalize from [-1,1] to [0,1]
    recon01 = (recon + 1.0) * 0.5
    target01 = (target + 1.0) * 0.5

    mse_per_image = torch.mean((recon01 - target01).view(recon01.size(0), -1) ** 2, dim=1)
    mse_per_image = torch.clamp(mse_per_image, min=1e-10)
    psnr = 10.0 * torch.log10((data_range ** 2) / mse_per_image)
    return psnr

# ---------- Main ----------
def main():
    print("Device:", device)
    print("IM_SIZE:", im_size, "BATCH_SIZE:", batch_size, "EDGE_WEIGHT:", edge_weight, "PERCEPTUAL:", perceptual_weight)

    # prepare model (use lighter layer_count to save memory)
    vae = VAE(zsize=z_size, layer_count=5)
    vae.to(device)
    try:
        vae.weight_init(mean=0, std=0.02)
    except Exception:
        pass

    optimizer = optim.Adam(vae.parameters(), lr=lr, betas=(0.5, 0.999), weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=False)

    scaler = torch.amp.GradScaler() if use_amp else None

    # small sample for generation
    sample1 = torch.randn(sample_n, z_size).view(-1, z_size, 1, 1).to(device)

    transform_train = get_transform(im_size)
    transform_val = get_transform_val(im_size)

    persistent_workers = False  # safe default for Windows and low memory

    # ---------------- Perceptual (VGG) setup ----------------
    # clear cache before loading VGG to reduce peak mem
    #dot product between the filter's weights and the small region of the input it covers conv layer
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    #Feature Maps (or activation maps), which indicate where specific features were detected in the input. 
    #Each neuron in a fully connected layer is connected to every neuron in the previous layer.

    print("Loading VGG16 (first 9 layers) for perceptual loss (FP16 on GPU if available)...")
    vgg = vgg16(weights=VGG16_Weights.DEFAULT).features[:9]
    vgg.eval()
    # Move to device; use float16 on GPU to reduce VRAM usage
    if device.type == 'cuda':
        vgg = vgg.to(device=device, dtype=torch.float16)
    else:
        vgg = vgg.to(device=device)
    for p in vgg.parameters():
        p.requires_grad = False
#The perceptual loss drives the training network to produce an image whose high-level features (textures, structures, object parts) 
#are identical to the target image, rather than strictly matching every single pixel.
    def perceptual_loss(x, recon):
        if recon.shape[2:] != x.shape[2:]:
            recon = F.interpolate(recon, size=x.shape[2:], mode='bilinear', align_corners=False)
        # run vgg in fp16 if available
        if device.type == 'cuda':
            x_in = x.to(dtype=torch.float16)
            recon_in = recon.to(dtype=torch.float16)
            fx = vgg(x_in)
            frec = vgg(recon_in)
            return torch.mean((fx - frec) ** 2).float()
        else:
            fx = vgg(x)
            frec = vgg(recon)
            return torch.mean((fx - frec) ** 2)

# ------------------------------------------------------------------------------

    # prepare for epoch loop
    best_val_loss = float('inf')
    stale = 0

    # optionally create PSNR csv header
    if not os.path.exists(psnr_csv):
        with open(psnr_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "mean_psnr_db", "median_psnr_db", "min_psnr_db", "max_psnr_db", "val_loss"])

    # main epoch loop
    for epoch in range(train_epochs):
        if device.type == 'cuda':
            torch.cuda.empty_cache()

        vae.train()
        kl_weight = min(1.0, float(epoch + 1) / float(max(1, kl_anneal_epochs)))

        # Load and combine folds once (on epoch 0)
        if epoch == 0:
            all_items = []
            for fold_idx in range(5):
                pkl_path = f"data_fold_{fold_idx}.pkl"
                if not os.path.exists(pkl_path):
                    print(f"Missing {pkl_path} — please ensure all folds exist.")
                    return
                with open(pkl_path, 'rb') as f:
                    fold_data = pickle.load(f)
                    all_items.extend(fold_data)
            print(f"\n✅ Loaded all folds ({len(all_items)} total images).")
            random.shuffle(all_items)
            n_val = max(1, int(len(all_items) * val_frac))
            train_items = all_items[:-n_val]
            val_items = all_items[-n_val:]
            print(f"Training on full dataset: {len(train_items)} train, {len(val_items)} val")

        # create loaders
        train_dataset = ListImageDataset(train_items, transform=transform_train)
        val_dataset = ListImageDataset(val_items, transform=transform_val)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                  num_workers=num_workers, pin_memory=False,
                                  persistent_workers=persistent_workers)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                                num_workers=num_workers, pin_memory=False,
                                persistent_workers=persistent_workers)

        rec_loss_acc = 0.0
        kl_loss_acc = 0.0
        edge_loss_acc = 0.0
        iters = 0
        epoch_start = time.time()

        for step, xb in enumerate(train_loader, 1):
            if isinstance(xb, (list, tuple)):
                xb = xb[0]
            xb = xb.to(device, non_blocking=True)

            optimizer.zero_grad()

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                recon, mu, logvar = vae(xb)
                loss_re, loss_kl = loss_function(recon, xb, mu, logvar, kl_weight=kl_weight)
                loss_edge = edge_loss_fn(xb, recon) if edge_weight > 0.0 else torch.tensor(0.0, device=device)
                # small perceptual weight to avoid large time/VRAM increase
                loss_perc = perceptual_loss(xb, recon) if perceptual_weight > 0.0 else torch.tensor(0.0, device=device)
                loss = loss_re + loss_kl + edge_weight * loss_edge + perceptual_weight * loss_perc

            if use_amp and scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(vae.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(vae.parameters(), 5.0)
                optimizer.step()

            rec_loss_acc += loss_re.item()
            kl_loss_acc += loss_kl.item()
            edge_loss_acc += (loss_edge.item() if isinstance(loss_edge, torch.Tensor) else float(loss_edge))
            iters += 1

            if step % report_every == 0:
                per_epoch_time = time.time() - epoch_start
                avg_rec = rec_loss_acc / report_every
                avg_kl = kl_loss_acc / report_every
                avg_edge = edge_loss_acc / report_every
                print(f"[{epoch+1}/{train_epochs}] step {step} -- ptime: {per_epoch_time:.2f}s, rec: {avg_rec:.6f}, kl: {avg_kl:.6f}, edge: {avg_edge:.6f}")
                rec_loss_acc = 0.0
                kl_loss_acc = 0.0
                edge_loss_acc = 0.0

                # save small reconstructions to inspect
                with torch.no_grad():
                    vae.eval()
                    recon_batch, _, _ = vae(xb)
                    save_reconstructions(xb, recon_batch, epoch+1, step)
                    save_generations(vae.decode, sample1, epoch+1, step)
                    vae.train()

        # --- validation ---
        vae.eval()
        val_rec = 0.0
        val_kl = 0.0
        val_edge_sum = 0.0
        val_count = 0
        psnr_list = []

        with torch.no_grad():
            for xv in val_loader:
                if isinstance(xv, (list, tuple)):
                    xv = xv[0]
                xv = xv.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    recon_v, mu_v, logvar_v = vae(xv)
                    lrec, lkl = loss_function(recon_v, xv, mu_v, logvar_v, kl_weight=kl_weight)
                    ledge = edge_loss_fn(xv, recon_v) if edge_weight > 0.0 else torch.tensor(0.0, device=device)
                    lperc_val = perceptual_loss(xv, recon_v) if perceptual_weight > 0.0 else torch.tensor(0.0, device=device)

                # accumulate losses
                batch_n = xv.size(0)
                val_rec += lrec.item() * batch_n
                val_kl += lkl.item() * batch_n
                val_edge_sum += ledge.item() * batch_n
                val_count += batch_n

                # compute PSNR for this batch and append
                psnrs = batch_psnr(recon_v, xv)  # tensor on device
                psnr_list.extend(psnrs.cpu().tolist())

        # finalize validation metrics
        val_rec /= max(1, val_count)
        val_kl /= max(1, val_count)
        val_edge = val_edge_sum / max(1, val_count)
        val_loss = val_rec + val_kl + edge_weight * val_edge
        # PSNR stats
        if len(psnr_list) > 0:
            import statistics
            mean_psnr = statistics.mean(psnr_list)
            median_psnr = statistics.median(psnr_list)
            min_psnr = min(psnr_list)
            max_psnr = max(psnr_list)
        else:
            mean_psnr = median_psnr = min_psnr = max_psnr = 0.0

        print(f"Epoch {epoch+1} validation -- rec: {val_rec:.6f}, kl: {val_kl:.6f}, edge: {val_edge:.6f}, total: {val_loss:.6f}, PSNR_mean: {mean_psnr:.3f} dB")

        # save PSNR to CSV
        with open(psnr_csv, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch+1, f"{mean_psnr:.6f}", f"{median_psnr:.6f}", f"{min_psnr:.6f}", f"{max_psnr:.6f}", f"{val_loss:.6f}"])

        # scheduler step
        scheduler.step(val_loss)

        # save checkpoint (model + optimizer + scaler)
        if save_every_epoch:
            ckpt = {
                'epoch': epoch + 1,
                'model_state_dict': vae.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scaler_state_dict': scaler.state_dict() if scaler is not None else None
            }
            torch.save(ckpt, f"checkpoint_epoch{epoch+1}.pth")

        # checkpointing best model & early stopping
        nonlocal_best = False
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(vae.state_dict(), "VAEmodel_best.pkl")
            print(f"Saved best model (val loss {best_val_loss:.6f})")
            stal
            e = 0
            nonlocal_best = True
        else:
            stale += 1
            print(f"No improvement (stale={stale}/{patience})")
            if stale >= patience:
                print("Early stopping triggered.")
                break

        # cleanup for this epoch
        del train_loader, val_loader, train_dataset, val_dataset
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    # after training
    print("Training finished. Final save -> VAEmodel_final.pkl")
    torch.save(vae.state_dict(), "VAEmodel_final.pkl")


if __name__ == '__main__':
    main()
