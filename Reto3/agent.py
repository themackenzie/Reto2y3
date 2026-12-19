import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from networks import QNetwork, ReplayBuffer


class DQNAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        mode: str = "ddqn",  # "dqn" o "ddqn"
        hidden_dim: int = 128,
        lr: float = 1e-3,
        gamma: float = 0.99,
        batch_size: int = 64,
        buffer_capacity: int = 50000,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.02,
        epsilon_decay: float = 0.992,
        target_update_freq: int = 10,
        device: str = "cpu",
        seed: int | None = None,
    ):
        assert mode in ("dqn", "ddqn"), "mode debe ser 'dqn' o 'ddqn'"
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

        self.mode = mode
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.target_update_freq = target_update_freq
        self.device = torch.device(device)

        self.policy_net = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.criterion = nn.SmoothL1Loss()
        self.memory = ReplayBuffer(buffer_capacity)

    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_vals = self.policy_net(state_t)
        return int(torch.argmax(q_vals, dim=1).item())

    def predict_max_q(self, state):
        """Retorna el valor Q máximo predicho por policy_net para un estado."""
        state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_vals = self.policy_net(state_t)
        return float(torch.max(q_vals).item())

    def store(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)

    def update_step(self):
        if len(self.memory) < self.batch_size:
            return None

        s_b, a_b, r_b, ns_b, d_b = self.memory.sample(self.batch_size)
        s_b = s_b.to(self.device)
        a_b = a_b.to(self.device)
        r_b = r_b.to(self.device)
        ns_b = ns_b.to(self.device)
        d_b = d_b.to(self.device)

        current_q = self.policy_net(s_b).gather(1, a_b)

        with torch.no_grad():
            if self.mode == "dqn":
                # DQN estándar: max_a Q_target(s', a)
                next_q = self.target_net(ns_b).max(1, keepdim=True)[0]
            else:
                # Double DQN: a* = argmax_a Q_policy(s', a), valor = Q_target(s', a*)
                best_actions = self.policy_net(ns_b).argmax(1, keepdim=True)
                next_q = self.target_net(ns_b).gather(1, best_actions)

            target_q = r_b + self.gamma * next_q * (1.0 - d_b)

        loss = self.criterion(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def sync_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())