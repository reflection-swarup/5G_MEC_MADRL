# config.py
import torch

# System Constants
NUM_USERS = 80             # 
NUM_EDGE_NODES = 20        # 
NUM_SERVERS = 5            # Subset of nodes that are full servers
SERVER_CORES = 4           # 
BANDWIDTH = 100e6          # 100 MHz 
MAX_QUEUE_CAPACITY = 20    # K_max for Algo 2

# Task Constants
MIN_TASK_SIZE = 50 * 1024 * 8   # 50 KiB in bits 
MAX_TASK_SIZE = 50000 * 1024 * 8 # 50,000 KiB 
CYCLES_PER_BIT = 1000      # r_t

# Physics / Energy
CPU_FREQ_DEVICE = 1.0e9    # 1 GHz
CPU_FREQ_SERVER = 2.5e9    # 2.5 GHz
EFFECTIVE_CAPACITANCE = 1e-28
NOISE_POWER = 1e-13
TX_POWER = 0.5             # Watts

# Learning Hyperparameters
BATCH_SIZE = 64
GAMMA = 0.99
LR = 1e-4
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 2000
TARGET_UPDATE = 10         # Update target every 10 episodes

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")