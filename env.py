# env.py
import numpy as np
import config

class MECEnvironment:
    def __init__(self):
        self.num_users = config.NUM_USERS
        self.num_servers = config.NUM_SERVERS
        self.observation_space = 5  # [task_size, cycles, local_freq, tx_rate, queue_len]
        self.action_space = self.num_servers + 1  # 0: Local, 1-N: Offload
        
        # State variables
        self.server_queues = np.zeros(self.num_servers)
        self.server_capacities = np.full(self.num_servers, config.CPU_FREQ_SERVER)

    def reset(self):
        """Resets environment for new episode"""
        self.server_queues = np.zeros(self.num_servers)
        # Generate random tasks for all users: (size, required_cycles)
        self.tasks = []
        for _ in range(self.num_users):
            size = np.random.uniform(config.MIN_TASK_SIZE, config.MAX_TASK_SIZE)
            self.tasks.append((size, config.CYCLES_PER_BIT))
        
        return self._get_observations()

    def _get_observations(self):
        """Returns local observations for all agents"""
        obs = []
        for i in range(self.num_users):
            # Simplified observation: Task Info + Avg Channel state + Avg Server Queue
            task_size, cycles = self.tasks[i]
            # Random channel gain for simulation
            h = np.random.exponential(1.0)
            rate = config.BANDWIDTH * np.log2(1 + (config.TX_POWER * h) / config.NOISE_POWER)
            avg_queue = np.mean(self.server_queues)
            
            obs.append(np.array([task_size, cycles, config.CPU_FREQ_DEVICE, rate, avg_queue]))
        return np.array(obs)

    def step(self, actions):
        """
        Implements Algorithm 2: Dynamic Resource Allocation and Cooperative Fallback
        
        """
        # --- Phase 1: Dynamic Resource Fluctuation [cite: 268] ---
        # Sample load factor eta ~ U[0.5, 1] (Simulating background load)
        load_factors = np.random.uniform(0.5, 1.0, self.num_servers)
        current_capacities = self.server_capacities * load_factors
        
        adjusted_actions = np.zeros(self.num_users, dtype=int)
        
        # Reset instantaneous queue counters for this slot
        slot_queues = np.copy(self.server_queues)

        # --- Phase 2: Explicit Cooperative Fallback [cite: 284] ---
        for i, action in enumerate(actions):
            if action == 0: # Local Execution
                adjusted_actions[i] = 0
            else:
                target_server = action - 1 # 0-indexed
                
                # Check Congestion
                if slot_queues[target_server] < config.MAX_QUEUE_CAPACITY:
                    # Accept
                    slot_queues[target_server] += 1
                    adjusted_actions[i] = action
                else:
                    # Congestion Detected! Attempt Re-route [cite: 310]
                    # Identify available servers
                    avail_servers = [s for s in range(self.num_servers) 
                                     if slot_queues[s] < config.MAX_QUEUE_CAPACITY]
                    
                    if avail_servers:
                        # Simple heuristic: pick one with least queue
                        best_alt = min(avail_servers, key=lambda s: slot_queues[s])
                        slot_queues[best_alt] += 1
                        adjusted_actions[i] = best_alt + 1
                    else:
                        # Failure: Force Local Execution [cite: 336]
                        adjusted_actions[i] = 0

        # --- Phase 3: Cost Calculation [cite: 361] ---
        latencies = []
        energies = []
        
        for i, act in enumerate(adjusted_actions):
            task_size, r_t = self.tasks[i]
            
            if act == 0: # Local
                # Eq (3): Local Latency
                t_loc = (task_size * r_t) / config.CPU_FREQ_DEVICE
                # Eq (4): Local Energy
                e_loc = config.EFFECTIVE_CAPACITANCE * (config.CPU_FREQ_DEVICE**3) * t_loc
                latencies.append(t_loc)
                energies.append(e_loc)
            else: # Remote
                server_idx = act - 1
                # Eq (5): Rate (Approximated fixed for simplicity here, dynamic in real)
                rate = 10e6 # 10 Mbps avg
                t_trans = task_size / rate
                # Eq (6): Exec + Queue
                t_exec = (task_size * r_t) / current_capacities[server_idx]
                t_queue = self.server_queues[server_idx] / current_capacities[server_idx]
                
                total_remote_t = t_trans + t_exec + t_queue
                e_trans = config.TX_POWER * t_trans
                
                latencies.append(total_remote_t)
                energies.append(e_trans)
                
                # Update persistent queue for next slot (simplified dynamics)
                self.server_queues[server_idx] = max(0, self.server_queues[server_idx] + 1 - 2) # Assume server processes 2 tasks/slot

        # Eq (7): Weighted Cost
        w1, w2 = 0.5, 0.5
        costs = w1 * np.array(latencies) + w2 * np.array(energies)
        global_reward = -np.sum(costs) # Reward is negative cost [cite: 361]
        
        next_obs = self.reset() # In this formulation, tasks regenerate every slot
        
        return next_obs, global_reward, False, {"latencies": latencies, "energies": energies}