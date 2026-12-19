import numpy as np


class QLearningAgent:
    def __init__(
        self,
        n_bins,
        n_actions,
        alpha,
        gamma,
        epsilon,
        epsilon_min,
        epsilon_decay,
        alpha_min=0.02,
        alpha_decay=0.9996,
    ):
        self.n_actions = n_actions
        self.alpha = alpha
        self.alpha_min = alpha_min
        self.alpha_decay = alpha_decay
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.q_table = np.zeros(n_bins + (n_actions,), dtype=np.float32)
        self.visit_counts = np.zeros(n_bins + (n_actions,), dtype=np.int64)

    def select_action(self, discrete_state, greedy=False):
        if not greedy and np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.q_table[discrete_state]))

    def update(self, state_d, action, reward, next_state_d, terminated):
        best_next_q = 0.0 if terminated else float(np.max(self.q_table[next_state_d]))
        td_target = reward + self.gamma * best_next_q
        td_error = td_target - self.q_table[state_d + (action,)]
        self.q_table[state_d + (action,)] += self.alpha * td_error
        self.visit_counts[state_d + (action,)] += 1

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def decay_params(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.alpha = max(self.alpha_min, self.alpha * self.alpha_decay)

    def occupancy_ratio(self, min_visits=1):
        """Proporción de entradas (estado, acción) visitadas al menos min_visits veces."""
        if self.visit_counts.size == 0:
            return 0.0
        return float(np.count_nonzero(self.visit_counts >= min_visits) / self.visit_counts.size)

    def save(self, filepath):
        np.save(filepath, self.q_table)