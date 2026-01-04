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

## 🏃‍♂️ Usage

### 1. Train Model A (QMIX-DDQN)
Run the training loop for the baseline MADRL model. This uses epsilon-greedy exploration and trains the mixing network.
```bash
python train_model_a.py


### **2. How to Run the Code (Step-by-Step)**

1.  **Create the Folder:**
    Create a new folder on your computer named `5G_MEC_MADRL`.
2.  **Save the Files:**
    Save all 8 files provided in our conversation (`config.py`, `env.py`, `models.py`, `utils.py`, `train_model_a.py`, `plot_model_a.py`, `train_model_b.py`, `plot_model_b.py`, `README.md`) inside this folder.
3.  **Open Terminal:**
    Open your command prompt (Windows) or Terminal (Mac/Linux) and navigate to the folder:
    ```bash
    cd path/to/5G_MEC_MADRL
    ```
4.  **Install Libraries:**
    Run the following command to ensure you have the required libraries:
    ```bash
    pip install numpy torch matplotlib
    ```
5.  **Execute Training:**
    Run Model A:
    ```bash
    python train_model_a.py
    ```
    *(Wait for it to finish and print "Training Complete")*
6.  **Visualize Results:**
    Run the plotting script:
    ```bash
    python plot_model_a.py
    ```
    *(Check the folder for the generated PNG images)*.

---

### **3. How to Push to GitHub**

Follow these exact steps to put your code online.

**Step 1: Initialize Git locally**
Inside your `5G_MEC_MADRL` folder, run:
```bash
git init