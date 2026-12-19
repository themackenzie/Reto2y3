import numpy as np


class StateDiscretizer:
    def __init__(self, low, high, n_bins):
        self.low = low
        self.high = high
        self.n_bins = n_bins
        # Crear los límites de los intervalos para cada dimensión
        self.bins = [
            np.linspace(self.low[i], self.high[i], self.n_bins[i] - 1)
            for i in range(len(n_bins))
        ]

    def discretize(self, state):
        discrete_state = []
        for i in range(len(state)):
            idx = int(np.digitize(state[i], self.bins[i]))
            # Acotar dentro de [0, n_bins[i] - 1] por seguridad en bordes
            idx = max(0, min(self.n_bins[i] - 1, idx))
            discrete_state.append(idx)
        return tuple(discrete_state)


def compute_potential(state, mode="mechanical"):
    position, velocity = state
    if mode == "position_only":
        return float(position)
    if mode == "height_plus_abs_vel":
        return float(np.sin(3.0 * position) + 10.0 * abs(velocity))
    # Modo base: altura de la colina + impulso moderado de velocidad
    return np.sin(3.0 * position) + 5.0 * (velocity ** 2)


def shaped_reward(raw_reward, state, next_state, gamma, terminated, potential_mode="mechanical"):
    """
    Aplica reward shaping basado en diferencia de potencial:
    R' = R + gamma * Phi(s') - Phi(s)
    """
    if terminated and next_state[0] >= 0.5:
        # Bono claro al alcanzar la bandera
        return raw_reward + 10.0

    phi_s = compute_potential(state, mode=potential_mode)
    phi_next = compute_potential(next_state, mode=potential_mode)
    return raw_reward + (gamma * phi_next - phi_s)


def compute_q_occupancy(q_table, tol=1e-9):
    """Fracción de entradas de la tabla Q que han recibido actualizaciones no nulas."""
    if q_table.size == 0:
        return 0.0
    visited = np.count_nonzero(np.abs(q_table) > tol)
    return float(visited / q_table.size)