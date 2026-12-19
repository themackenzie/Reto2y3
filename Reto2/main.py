import os
import csv
import time
import tracemalloc
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

import config
from shaping import StateDiscretizer, shaped_reward, compute_q_occupancy
from agent import QLearningAgent


def train(seed=None, n_bins=None, potential_mode="mechanical", episodes=None):
    episodes = config.EPISODES if episodes is None else episodes
    n_bins = config.N_BINS if n_bins is None else n_bins

    if seed is not None:
        np.random.seed(seed)

    env = gym.make(config.ENV_NAME)

    discretizer = StateDiscretizer(
        low=env.observation_space.low,
        high=env.observation_space.high,
        n_bins=n_bins,
    )

    agent = QLearningAgent(
        n_bins=n_bins,
        n_actions=env.action_space.n,
        alpha=config.ALPHA,
        gamma=config.GAMMA,
        epsilon=config.EPSILON_START,
        epsilon_min=config.EPSILON_MIN,
        epsilon_decay=config.EPSILON_DECAY,
        alpha_min=getattr(config, "ALPHA_MIN", 0.02),
        alpha_decay=getattr(config, "ALPHA_DECAY", 0.9996),
    )

    raw_rewards_history = []
    shaped_rewards_history = []
    success_history = []

    best_avg_100 = -float("inf")
    best_q_table = agent.q_table.copy()
    total_steps = 0

    if getattr(config, "ENABLE_RESOURCE_LOG", True):
        tracemalloc.start()
    t_start = time.perf_counter()

    for ep in range(1, episodes + 1):
        state, _ = env.reset(seed=(seed + ep) if seed is not None else None)
        state_d = discretizer.discretize(state)
        done = False

        ep_raw_reward = 0.0
        ep_shaped_reward = 0.0
        reached_goal = False

        while not done:
            action = agent.select_action(state_d, greedy=False)
            next_state, raw_reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_steps += 1

            if terminated and next_state[0] >= config.GOAL_POSITION:
                reached_goal = True

            s_reward = shaped_reward(
                raw_reward,
                state,
                next_state,
                config.GAMMA,
                terminated,
                potential_mode=potential_mode,
            )
            next_state_d = discretizer.discretize(next_state)

            agent.update(state_d, action, s_reward, next_state_d, terminated)

            state = next_state
            state_d = next_state_d
            ep_raw_reward += raw_reward
            ep_shaped_reward += s_reward

        agent.decay_params()

        raw_rewards_history.append(ep_raw_reward)
        shaped_rewards_history.append(ep_shaped_reward)
        success_history.append(1 if reached_goal else 0)

        if len(raw_rewards_history) >= 100:
            current_avg_100 = float(np.mean(raw_rewards_history[-100:]))
            if current_avg_100 > best_avg_100:
                best_avg_100 = current_avg_100
                best_q_table = agent.q_table.copy()

        if ep % 500 == 0:
            avg_100 = np.mean(raw_rewards_history[-100:])
            sr_100 = np.mean(success_history[-100:]) * 100
            print(
                f"Episodio {ep:4d}/{episodes} | "
                f"Recompensa Original (últimos 100): {avg_100:7.2f} | "
                f"Éxito: {sr_100:5.1f}% | Epsilon: {agent.epsilon:.4f}"
            )

    elapsed_sec = time.perf_counter() - t_start
    peak_mem_mb = 0.0
    if tracemalloc.is_tracing():
        _, peak_bytes = tracemalloc.get_traced_memory()
        peak_mem_mb = peak_bytes / (1024 * 1024)
        tracemalloc.stop()

    agent.q_table = best_q_table
    env.close()
    agent.save(os.path.join(config.OUTPUT_DIR, "q_table_mountaincar.npy"))

    metrics = {
        "best_avg_100": best_avg_100,
        "elapsed_sec": elapsed_sec,
        "sec_per_episode": elapsed_sec / max(1, episodes),
        "steps_per_sec": total_steps / max(elapsed_sec, 1e-9),
        "peak_mem_mb": peak_mem_mb,
        "q_nonzero_occupancy": compute_q_occupancy(agent.q_table),
        "visit_occupancy_ge1": agent.occupancy_ratio(min_visits=1),
    }

    print(f"\nMejor promedio de 100 episodios durante entrenamiento: {best_avg_100:.2f}")
    print(
        f"Tiempo total: {elapsed_sec:.2f}s | {metrics['sec_per_episode']*1000:.2f} ms/ep | "
        f"{metrics['steps_per_sec']:.1f} pasos/s | Pico RAM: {peak_mem_mb:.2f} MB | "
        f"Ocupación Q (visitadas>=1): {metrics['visit_occupancy_ge1']*100:.2f}%"
    )
    return agent, discretizer, raw_rewards_history, shaped_rewards_history, success_history, metrics


def evaluate(agent, discretizer, n_episodes=100, seed=None):
    """
    Evaluación estricta sobre la recompensa ORIGINAL del entorno (sin shaping)
    y política puramente greedy (epsilon = 0).
    """
    env = gym.make(config.ENV_NAME)
    eval_rewards = []
    eval_steps = []
    successes = 0

    for i in range(n_episodes):
        state, _ = env.reset(seed=(seed + 10000 + i) if seed is not None else None)
        state_d = discretizer.discretize(state)
        done = False
        total_raw_reward = 0.0
        steps = 0

        while not done:
            action = agent.select_action(state_d, greedy=True)
            next_state, raw_reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            if terminated and next_state[0] >= config.GOAL_POSITION:
                successes += 1

            state_d = discretizer.discretize(next_state)
            total_raw_reward += raw_reward
            steps += 1

        eval_rewards.append(total_raw_reward)
        eval_steps.append(steps)

    env.close()
    return eval_rewards, eval_steps, successes


def moving_average(data, window=100):
    if len(data) < window:
        return np.array(data)
    return np.convolve(data, np.ones(window) / window, mode="valid")


def save_artifacts(raw_hist, shaped_hist, eval_rewards, eval_steps, successes, metrics=None):
    metrics = metrics or {}

    # 1. Guardar CSV de entrenamiento
    csv_path = os.path.join(config.OUTPUT_DIR, "historial_entrenamiento.csv")
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["episodio", "recompensa_original", "recompensa_moldeada"])
        for idx, (r_raw, r_shp) in enumerate(zip(raw_hist, shaped_hist), start=1):
            writer.writerow([idx, r_raw, round(r_shp, 4)])

    # 2. Gráfico de desarrollo del entrenamiento
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(raw_hist, color="lightsteelblue", alpha=0.5, label="Recompensa original por episodio")
    ma_raw = moving_average(raw_hist, window=100)
    axes[0].plot(range(100, len(raw_hist) + 1), ma_raw, color="navy", linewidth=2, label="Media móvil (100 ep.)")
    axes[0].axhline(config.TARGET_EVAL_REWARD, color="crimson", linestyle="--", label=f"Meta ({config.TARGET_EVAL_REWARD})")
    axes[0].set_ylabel("Recompensa Original")
    axes[0].set_title("Desarrollo del Entrenamiento Q-Learning en MountainCar-v0")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(shaped_hist, color="lightgreen", alpha=0.5, label="Recompensa moldeada (shaping)")
    ma_shp = moving_average(shaped_hist, window=100)
    axes[1].plot(range(100, len(shaped_hist) + 1), ma_shp, color="darkgreen", linewidth=2, label="Media móvil (100 ep.)")
    axes[1].set_xlabel("Episodio")
    axes[1].set_ylabel("Recompensa Moldeada")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, "entrenamiento_mountaincar.png"), dpi=150)
    plt.close()

    # 3. Gráfico de evaluación (100 episodios consecutivos)
    mean_eval = float(np.mean(eval_rewards))
    std_eval = float(np.std(eval_rewards))

    plt.figure(figsize=(10, 4.5))
    plt.plot(range(1, len(eval_rewards) + 1), eval_rewards, marker="o", markersize=3, color="teal", label="Recompensa por episodio")
    plt.axhline(mean_eval, color="darkorange", linewidth=2, label=f"Promedio obtenido: {mean_eval:.2f}")
    plt.axhline(config.TARGET_EVAL_REWARD, color="crimson", linestyle="--", linewidth=1.5, label=f"Criterio de éxito: {config.TARGET_EVAL_REWARD}")
    plt.title("Evaluación Greedy (100 Episodios Consecutivos - Recompensa Original)")
    plt.xlabel("Episodio de Evaluación")
    plt.ylabel("Recompensa Original")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, "evaluacion_100_episodios.png"), dpi=150)
    plt.close()

    # 4. Reporte de texto con la prueba solicitada
    passed = mean_eval > config.TARGET_EVAL_REWARD
    report_path = os.path.join(config.OUTPUT_DIR, "reporte_pruebas_reto2.txt")
    report_text = (
        "=== REPORTE DE PRUEBAS - RETO 2 (MountainCar-v0) ===\n"
        f"Bins utilizados (Posición, Velocidad): {config.N_BINS}\n"
        f"Episodios de entrenamiento: {config.EPISODES}\n"
        f"Hiperparámetros: alpha={config.ALPHA}, gamma={config.GAMMA}, "
        f"epsilon_decay={config.EPSILON_DECAY}\n\n"
        f"--- Resultados en {config.EVAL_EPISODES} episodios consecutivos (Greedy, sin shaping) ---\n"
        f"Recompensa original promedio: {mean_eval:.2f} +/- {std_eval:.2f}\n"
        f"Mejor episodio: {np.max(eval_rewards):.2f} | Peor episodio: {np.min(eval_rewards):.2f}\n"
        f"Pasos promedio hasta la meta: {np.mean(eval_steps):.2f}\n"
        f"Tasa de éxito (llegada a bandera x >= 0.5): {(successes / config.EVAL_EPISODES) * 100:.1f}%\n"
        f"Criterio requerido (> {config.TARGET_EVAL_REWARD}): {'APROBADO' if passed else 'NO ALCANZADO'}\n"
    )
    if metrics:
        report_text += (
            "\n--- Eficiencia y Ocupación ---\n"
            f"Tiempo total entrenamiento: {metrics.get('elapsed_sec', 0.0):.2f} s\n"
            f"Tiempo por episodio: {metrics.get('sec_per_episode', 0.0) * 1000:.2f} ms\n"
            f"Velocidad: {metrics.get('steps_per_sec', 0.0):.1f} pasos/s\n"
            f"Pico RAM (tracemalloc): {metrics.get('peak_mem_mb', 0.0):.2f} MB\n"
            f"Ocupación Q (visitadas >= 1): {metrics.get('visit_occupancy_ge1', 0.0) * 100:.2f}%\n"
        )
    with open(report_path, mode="w", encoding="utf-8") as f:
        f.write(report_text)

    print("\n" + report_text)


if __name__ == "__main__":
    seed = getattr(config, "BASE_SEED", None)
    agent, discretizer, raw_hist, shaped_hist, _, metrics = train(seed=seed)
    eval_rewards, eval_steps, successes = evaluate(
        agent, discretizer, n_episodes=config.EVAL_EPISODES, seed=seed
    )
    save_artifacts(raw_hist, shaped_hist, eval_rewards, eval_steps, successes, metrics=metrics)