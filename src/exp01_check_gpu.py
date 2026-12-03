import torch
import numpy as np

def check_environment():
    cuda_ok = torch.cuda.is_available()
    print(f"PyTorch version: {torch.__version__}")
    print(f"NumPy version:   {np.__version__}")
    print(f"CUDA available:  {cuda_ok}")
    if cuda_ok:
        gpu_name = torch.cuda.get_device_name(0)
        vram_mb = round(torch.cuda.get_device_properties(0).total_memory / 1024**2)
        print(f"Device:          {gpu_name}")
        print(f"Total VRAM:      {vram_mb} MB")

if __name__ == "__main__":
    check_environment()
