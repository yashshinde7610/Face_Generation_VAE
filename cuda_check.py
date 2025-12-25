import torch

print("=" * 60)
print("🔍 Checking CUDA status from VS Code terminal...")
print("=" * 60)

# Check if CUDA is available
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"PyTorch built with CUDA: {torch.version.cuda}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")

    device = torch.cuda.current_device()
    print(f"Current Device Index: {device}")
    print(f"Device Name: {torch.cuda.get_device_name(device)}")

    total_mem = torch.cuda.get_device_properties(device).total_memory / (1024 ** 2)
    reserved = torch.cuda.memory_reserved(device) / (1024 ** 2)
    allocated = torch.cuda.memory_allocated(device) / (1024 ** 2)

    print(f"Total GPU Memory: {total_mem:.2f} MB")
    print(f"Reserved Memory : {reserved:.2f} MB")
    print(f"Allocated Memory: {allocated:.2f} MB")

    print("=" * 60)
    print("✅ CUDA is ACTIVE and running properly!")
else:
    print("❌ CUDA is NOT active. Your model will run on CPU.")
    print("➡️ To enable GPU, install CUDA-enabled PyTorch:")
    print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124")

print("=" * 60)
