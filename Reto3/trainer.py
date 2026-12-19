import time
import tracemalloc
import gymnasium as gym
import numpy as np
import torch

import config
from agent import DQNAgent


def run_training(mode: str, seed: int | None = None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    env = gym.make(config.ENV_NAME)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    run_seed = getattr(config, "BASE_SEED", None) if seed is None else seed

    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        mode=mode,
        hidden_dim=config.HIDDEN_DIM,
        lr=config.LR,
        gamma=config.GAMMA,
        batch_size=config.BATCH_SIZE,
        buffer_capacity=config.BUFFER_CAPACITY,
        epsilon_start=config.EPSILON_START,
        epsilon_min=config.EPSILON_MIN,
        epsilon_decay=config.EPSILON_DECAY,
        target_update_freq=config.TARGET_UPDATE_FREQ,
        device=device,
        seed=run_seed,
    )

    episode_rewards = []
    mean_q_per_episode = []
    losses_per_episode = []
    landings_history = []
    crashes_history = []
    fuel_steps_history = []
    final_vy_history = []

    total_steps = 0
    if getattr(config, "ENABLE_RESOURCE_LOG", True):
        tracemalloc.start()
    t_start = time.perf_counter()

    print(
        f"\n--- Iniciando entrenamiento [{mode.upper()}] en {config.ENV_NAME} "
        f"({config.EPISODES} ep.) en {device} ---"
    )

    for ep in range(1, config.EPISODES + 1):
        state, _ = env.reset(seed=(run_seed + ep) if run_seed is not None else None)
        done = False
        ep_reward = 0.0
        ep_q_values = []
        ep_losses = []
        engine_activations = 0
        last_state = state

        while not done:
            ep_q_values.append(agent.predict_max_q(state))
            action = agent.select_action(state)
            if action != 0:
                engine_activations += 1

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_steps += 1

            # En el objetivo TD usamos terminated para indicar estado terminal real
            agent.store(state, action, reward, next_state, float(terminated))
            loss = agent.update_step()
            if loss is not None:
                ep_losses.append(loss)

            state = next_state
            last_state = next_state
            ep_reward += reward

        agent.decay_epsilon()
        if ep % config.TARGET_UPDATE_FREQ == 0:
            agent.sync_target_network()

        avg_q = float(np.mean(ep_q_values)) if ep_q_values else 0.0
        avg_loss = float(np.mean(ep_losses)) if ep_losses else 0.0

        # Aproximación operativa basada en umbral estándar de LunarLander y contacto de patas
        legs_contact = bool(last_state[6] > 0.5 and last_state[7] > 0.5)
        is_landing = 1 if (terminated and ep_reward >= 200.0) else 0
        is_crash = 1 if (terminated and ep_reward < 0.0 and not legs_contact) else 0

        episode_rewards.append(ep_reward)
        mean_q_per_episode.append(avg_q)
        losses_per_episode.append(avg_loss)
        landings_history.append(is_landing)
        crashes_history.append(is_crash)
        fuel_steps_history.append(engine_activations)
        final_vy_history.append(float(last_state[3]))

        if ep % 100 == 0:
            r_last_100 = float(np.mean(episode_rewards[-100:]))
            q_last_100 = float(np.mean(mean_q_per_episode[-100:]))
            land_rate_100 = float(np.mean(landings_history[-100:])) * 100.0
            print(
                f"[{mode.upper()}] Ep {ep:3d}/{config.EPISODES} | "
                f"Recompensa (últ. 100): {r_last_100:7.2f} | "
                f"Q prom. (últ. 100): {q_last_100:6.2f} | "
                f"Aterrizajes: {land_rate_100:5.1f}% | Eps: {agent.epsilon:.3f}"
            )

    elapsed_sec = time.perf_counter() - t_start
    peak_mem_mb = 0.0
    if tracemalloc.is_tracing():
        _, peak_bytes = tracemalloc.get_traced_memory()
        peak_mem_mb = peak_bytes / (1024 * 1024)
        tracemalloc.stop()

    gpu_peak_mb = 0.0
    if device == "cuda":
        gpu_peak_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))

    env.close()
    return {
        "rewards": episode_rewards,
        "mean_q": mean_q_per_episode,
        "losses": losses_per_episode,
        "landings": landings_history,
        "crashes": crashes_history,
        "fuel_steps": fuel_steps_history,
        "final_vy": final_vy_history,
        "metrics": {
            "device": device,
            "elapsed_sec": elapsed_sec,
            "sec_per_episode": elapsed_sec / max(1, config.EPISODES),
            "steps_per_sec": total_steps / max(elapsed_sec, 1e-9),
            "peak_ram_mb": peak_mem_mb,
            "peak_gpu_mb": gpu_peak_mb,
            "landing_rate_global": float(np.mean(landings_history)) * 100.0,
            "landing_rate_last100": float(np.mean(landings_history[-100:])) * 100.0,
            "crash_rate_global": float(np.mean(crashes_history)) * 100.0,
            "avg_fuel_steps": float(np.mean(fuel_steps_history)),
            "avg_final_vy": float(np.mean(final_vy_history)),
        },
    }