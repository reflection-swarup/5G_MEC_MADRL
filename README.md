# 5G-Enabled Digital Twin Edge Networks: MADRL vs. DITEN-GatMARL

This repository contains the official PyTorch implementation for the research paper:
**"Comparative Evaluation of Multi-Agent Reinforcement Learning Architectures for Computational Offloading and Service Caching in 5G-Enabled Digital Twin Edge Networks"**.

## 📌 Project Overview
This project implements and compares two Multi-Agent Reinforcement Learning (MARL) architectures for Mobile Edge Computing (MEC):

1.  [cite_start]**Model A (MADRL):** A queue-aware approach using **Double Deep Q-Networks (DDQN)** with **QMIX** mixing[cite: 33, 88]. It focuses on minimizing latency and energy.
2.  [cite_start]**Model B (DITEN-GatMARL):** A digital-twin assisted approach using **Graph Attention Networks (GAT)** for topology-aware decision making[cite: 35, 231]. It focuses on maximizing Quality of Experience (QoE) and robustness.

The environment simulates a 5G network with:
* [cite_start]**80 Mobile Users** and **20 Edge Nodes** (5 active servers)[cite: 168].
* **Dynamic Interference & Fading** (Rayleigh/Rician fading channels).
* [cite_start]**Cooperative Fallback Mechanism** (Algorithm 2) for handling congestion[cite: 256].

## 📂 Repository Structure

| File | Description |
| :--- | :--- |
| `config.py` | [cite_start]Global simulation parameters (bandwidth, power, user count) [cite: 50-58]. |
| `env.py` | The MEC Environment implementing **Algorithm 2** (Resource Allocation & Fallback). |
| `models.py` | PyTorch definitions for **DDQN**, **QMIX Mixer**, and **Graph Attention Layer**. |
| `utils.py` | Helper classes (Replay Buffer). |
| `train_model_a.py` | Training script for Model A (QMIX-DDQN). |
| `plot_model_a.py` | Generates Figures 2 & 3 (Convergence & Latency) for Model A. |
| `train_model_b.py` | Training script for Model B (DITEN-GatMARL). |
| `plot_model_b.py` | Generates Figures 5 & 6 (Reliability & Stability) for Model B. |

## 🚀 Getting Started

### Prerequisites
* Python 3.8+
* PyTorch (CPU or CUDA)
* NumPy, Matplotlib

### Installation
1.  Clone the repository:
    ```bash
    git clone [https://github.com/your-username/5G_MEC_MADRL.git](https://github.com/your-username/5G_MEC_MADRL.git)
    cd 5G_MEC_MADRL
    ```

2.  Install dependencies:
    ```bash
    pip install numpy torch matplotlib
    ```

