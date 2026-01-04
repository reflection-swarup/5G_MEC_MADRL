# utils.py
import collections
import random
import numpy as np

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, global_state, next_global_state):
        self.buffer.append((state, action, reward, next_state, done, global_state, next_global_state))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        # Unzip batch data
        state, action, reward, next_state, done, g_state, next_g_state = zip(*batch)
        return state, action, reward, next_state, done, g_state, next_g_state

    def __len__(self):
        return len(self.buffer)