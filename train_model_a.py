# train_model_a.py
import torch
import torch.optim as optim
import numpy as np
import config
from env import MECEnvironment
from models import QNetwork, QMixer
from utils import ReplayBuffer

def train():
    env = MECEnvironment()
    buffer = ReplayBuffer(5000)
    
    # Initialize Networks
    agents = [QNetwork(env.observation_space, env.action_space).to(config.DEVICE) 
              for _ in range(config.NUM_USERS)]
    targets = [QNetwork(env.observation_space, env.action_space).to(config.DEVICE) 
               for _ in range(config.NUM_USERS)]
    for t, a in zip(targets, agents): t.load_state_dict(a.state_dict())
    
    mixer = QMixer(config.NUM_USERS, config.NUM_USERS * env.observation_space).to(config.DEVICE)
    target_mixer = QMixer(config.NUM_USERS, config.NUM_USERS * env.observation_space).to(config.DEVICE)
    target_mixer.load_state_dict(mixer.state_dict())
    
    optimizer = optim.Adam(
        list(mixer.parameters()) + [p for a in agents for p in a.parameters()], 
        lr=config.LR
    )
    
    rewards_history = []
    
    epsilon = config.EPSILON_START
    
    print("Starting Model A (QMIX-DDQN) Training...")
    
    for episode in range(1, 501): # Reduced for demo, paper uses 5000 [cite: 160]
        obs = env.reset()
        global_state = obs.flatten() # Simple concatenation for global state
        
        actions = []
        agent_indices = []
        
        # Step 1: Action Selection (Epsilon Greedy) [cite: 175]
        with torch.no_grad():
            for i, agent in enumerate(agents):
                if np.random.rand() < epsilon:
                    act = np.random.randint(env.action_space)
                else:
                    o_tensor = torch.FloatTensor(obs[i]).to(config.DEVICE)
                    q_vals = agent(o_tensor)
                    act = q_vals.argmax().item()
                actions.append(act)
        
        # Step 2: Execute Joint Action [cite: 176]
        next_obs, reward, done, info = env.step(actions)
        next_global_state = next_obs.flatten()
        
        # Store transition
        buffer.push(obs, actions, reward, next_obs, done, global_state, next_global_state)
        
        # Step 3: Training [cite: 178]
        if len(buffer) > config.BATCH_SIZE:
            batch = buffer.sample(config.BATCH_SIZE)
            states_b, actions_b, rewards_b, next_states_b, dones_b, g_states_b, next_g_states_b = batch
            
            # Convert to tensors
            states_b = torch.FloatTensor(np.array(states_b)).to(config.DEVICE)
            actions_b = torch.LongTensor(np.array(actions_b)).to(config.DEVICE).unsqueeze(-1)
            rewards_b = torch.FloatTensor(np.array(rewards_b)).to(config.DEVICE).unsqueeze(1)
            next_states_b = torch.FloatTensor(np.array(next_states_b)).to(config.DEVICE)
            g_states_b = torch.FloatTensor(np.array(g_states_b)).to(config.DEVICE)
            next_g_states_b = torch.FloatTensor(np.array(next_g_states_b)).to(config.DEVICE)
            
            # Calculate Q_tot
            curr_qs = []
            for i, agent in enumerate(agents):
                curr_qs.append(agent(states_b[:, i]).gather(1, actions_b[:, i].unsqueeze(1)))
            curr_qs = torch.cat(curr_qs, dim=1)
            q_tot = mixer(curr_qs, g_states_b)
            
            # Calculate Target Q_tot (DDQN) [cite: 181]
            next_qs = []
            for i, agent in enumerate(agents):
                # Double DQN: Select action with online, eval with target
                next_action = agent(next_states_b[:, i]).max(dim=1)[1].unsqueeze(1)
                target_q = targets[i](next_states_b[:, i]).gather(1, next_action)
                next_qs.append(target_q)
            next_qs = torch.cat(next_qs, dim=1)
            target_q_tot = target_mixer(next_qs, next_g_states_b)
            
            y = rewards_b + config.GAMMA * target_q_tot
            loss = F.mse_loss(q_tot, y.detach()) # [cite: 184]
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
        rewards_history.append(reward)
        epsilon = max(config.EPSILON_END, epsilon * 0.995)
        
        if episode % config.TARGET_UPDATE == 0:
            target_mixer.load_state_dict(mixer.state_dict())
            for t, a in zip(targets, agents): t.load_state_dict(a.state_dict())
            
        if episode % 10 == 0:
            print(f"Episode {episode}, Reward: {reward:.2f}, Epsilon: {epsilon:.2f}")

    # Save results for plotting
    np.save("results_madrl.npy", rewards_history)

if __name__ == "__main__":
    train()