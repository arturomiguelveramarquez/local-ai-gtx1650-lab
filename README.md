# Local AI & Deep Learning Lab (GTX 1650 - 4 GB VRAM)

Laboratorio práctico de entrenamiento e inferencia de modelos de Inteligencia Artificial ejecutados localmente bajo restricción real de **4 GB de VRAM**.

## Hardware & Entorno Base
- **CPU:** Intel Core i5-10300H @ 2.50 GHz
- **RAM:** 16 GB DDR4 (15,8 GB utilizables)
- **GPU:** NVIDIA GeForce GTX 1650 (4096 MB VRAM dedicada)
- **Driver / CUDA:** NVIDIA 560.81 | CUDA 12.6
- **SO:** Windows 10 Pro (22H2) | Python 3.12 | PyTorch (cu124)

## Estructura del Proyecto
- src/exp01_check_gpu.py — Script de diagnóstico de aceleración CUDA y cálculo de VRAM disponible.
- equirements.txt — Dependencias exactas del entorno virtual (.venv).
- docs/ — Bitácora técnica, métricas y capturas de laboratorio.

## Bitácora de Experimentos
- [x] **Exp 01:** Configuración de entorno aislado (.venv), instalación de PyTorch + CUDA y validación de 4096 MB de VRAM en GTX 1650.
- [ ] **Exp 02:** Entrenamiento de red neuronal desde cero en PyTorch con monitoreo de consumo de VRAM.
- [ ] **Exp 03:** Despliegue local de LLMs cuantizados y pruebas de ajuste ligero.
