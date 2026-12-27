# Local AI & Deep Learning Lab (GTX 1650 - 4 GB VRAM)

Hands-on lab for training and inference of AI models running locally
under a real constraint: **4 GB of VRAM**.

## Hardware & Base Environment

- **CPU:** Intel Core i5-10300H @ 2.50 GHz
- **RAM:** 16 GB DDR4 (15.8 GB usable)
- **GPU:** NVIDIA GeForce GTX 1650 (4096 MB dedicated VRAM)
- **Driver / CUDA:** NVIDIA 560.81 | CUDA 12.6
- **OS:** Windows 10 Pro (22H2) | Python 3.12 | PyTorch (cu124)
- **Local LLM:** qwen2.5-coder:7b via Ollama

## Project Structure

- `src/exp01_check_gpu.py` — CUDA diagnostic and available VRAM check.
- `src/exp02_agent_loop_simulation.py` — Agent loop simulation without AI or internet.
- `src/exp03_web_search_agent.py` — Real agent: local Qwen with a `search_web` tool (Tavily).
- `requirements.txt` — Exact virtual environment (.venv) dependencies.
- `docs/` — Technical log, metrics and lab screenshots.

## Experiment Log

- **Exp 01:** Isolated environment (.venv), PyTorch + CUDA install, 4096 MB VRAM validated.
- **Exp 02:** Agent loop simulation without AI: message list, tool call, loop turns and break.
- **Exp 03:** Local Qwen agent with internet access through a `search_web` tool. API key stays in an environment variable, never in code.
