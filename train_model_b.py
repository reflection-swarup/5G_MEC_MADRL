# train_model_b.py
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import config
from env import MECEnvironment
from models import QMixer, GATLayer
from utils import ReplayBuffer

class GatAgent(nn.Module):
    """
    Agent for Model B: Uses Graph Attention (GAT) to process Digital Twin state.
    """
    def __init__(self, input_dim, hidden_dim, action_dim):
        super(GatAgent, self).__init__()
        self.gat = GATLayer(input_dim, hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, 64)
        self.fc2 = nn.Linear(64, action_dim)

    def forward(self, x, adj):
        # x: (Batch, Num_Agents, Features)
        # adj: (Batch, Num_Agents, Num_Agents)
        
        batch_size = x.size(0)
        embeddings = []
        
        # Apply GAT to each batch item
        for i in range(batch_size):
            out = self.gat(x[i], adj[i]) 
            embeddings.append(out)
            
        h = torch.stack(embeddings) # (Batch, Num_Agents, Hidden)
        
        x_out = F.relu(self.fc1(h))
        q_values = self.fc2(x_out)
        return q_values

def get_adjacency_matrix(num_agents, distance_threshold=0.5):
    """Generates the Digital Twin topology graph."""
    pos = np.random.rand(num_agents, 2)
    adj = np.zeros((num_agents, num_agents))
    for i in range(num_agents):
        for j in range(num_agents):
            dist = np.linalg.norm(pos[i] - pos[j])
            if dist < distance_threshold:
                adj[i][j] = 1
                adj[j][i] = 1
    np.fill_diagonal(adj, 1) # Self-loops
    return torch.FloatTensor(adj).to(config.DEVICE)

def train_model_b():
    env = MECEnvironment()
    buffer = ReplayBuffer(5000)
    
    # Initialize GatMARL Agents (Parameter Sharing)
    agent_net = GatAgent(env.observation_space, 32, env.action_space).to(config.DEVICE)
    target_net = GatAgent(env.observation_space, 32, env.action_space).to(config.DEVICE)
    target_net.load_state_dict(agent_net.state_dict())
    
    # Initialize Mixer
    mixer = QMixer(config.NUM_USERS, config.NUM_USERS * env.observation_space).to(config.DEVICE)
    target_mixer = QMixer(config.NUM_USERS, config.NUM_USERS * env.observation_space).to(config.DEVICE)
    target_mixer.load_state_dict(mixer.state_dict())
    
    optimizer = optim.Adam(list(agent_net.parameters()) + list(mixer.parameters()), lr=config.LR)
    
    print("Starting Training for Model B (DITEN-GatMARL)...")
    
    # Static Adjacency for DITEN simulation
    adj_matrix = get_adjacency_matrix(config.NUM_USERS).unsqueeze(0) # (1, N, N)
    epsilon = config.EPSILON_START
    rewards_history = []
    
    for episode in range(1, 501):
        obs = env.reset()
        global_state = obs.flatten()
        
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(config.DEVICE)
        
        # Action Selection
        if np.random.rand() < epsilon:
            actions = [np.random.randint(env.action_space) for _ in range(config.NUM_USERS)]
        else:
            with torch.no_grad():
                q_vals = agent_net(obs_tensor, adj_matrix)
                actions = q_vals.squeeze(0).argmax(dim=1).cpu().numpy().tolist()
        
        next_obs, reward, done, info = env.step(actions)
        next_global_state = next_obs.flatten()
        
        buffer.push(obs, actions, reward, next_obs, done, global_state, next_global_state)
        
        # Training Update
        if len(buffer) > config.BATCH_SIZE:
            batch = buffer.sample(config.BATCH_SIZE)
            states_b, actions_b, rewards_b, next_states_b, _, g_states_b, next_g_states_b = batch
            
            states_b = torch.FloatTensor(np.array(states_b)).to(config.DEVICE)
            actions_b = torch.LongTensor(np.array(actions_b)).to(config.DEVICE).unsqueeze(-1)
            rewards_b = torch.FloatTensor(np.array(rewards_b)).to(config.DEVICE).unsqueeze(1)
            next_states_b = torch.FloatTensor(np.array(next_states_b)).to(config.DEVICE)
            g_states_b = torch.FloatTensor(np.array(g_states_b)).to(config.DEVICE)
            next_g_states_b = torch.FloatTensor(np.array(next_g_states_b)).to(config.DEVICE)
            
            batch_adj = adj_matrix.repeat(config.BATCH_SIZE, 1, 1)
            
            # GAT Forward
            all_q = agent_net(states_b, batch_adj)
            chosen_q = all_q.gather(2, actions_b).squeeze(2)
            q_tot = mixer(chosen_q, g_states_b)
            
            # Target Calculation
            with torch.no_grad():
                next_all_q = agent_net(next_states_b, batch_adj)
                max_actions = next_all_q.argmax(dim=2).unsqueeze(2)
                target_q_vals = target_net(next_states_b, batch_adj)
                target_chosen_q = target_q_vals.gather(2, max_actions).squeeze(2)
                target_q_tot = target_mixer(target_chosen_q, next_g_states_b)
            
            loss = F.mse_loss(q_tot, rewards_b + config.GAMMA * target_q_tot)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        rewards_history.append(reward)
        epsilon = max(config.EPSILON_END, epsilon * 0.995)
        
        if episode % config.TARGET_UPDATE == 0:
            target_net.load_state_dict(agent_net.state_dict())
            target_mixer.load_state_dict(mixer.state_dict())
            
        if episode % 10 == 0:
            print(f"Episode {episode} | Reward: {reward:.2f}")

    np.save("results_diten.npy", rewards_history)
    print("Model B Training Complete. Results saved to 'results_diten.npy'")

if __name__ == "__main__":
    train_model_b()