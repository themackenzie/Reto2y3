import os
import csv
import numpy as np
import matplotlib.pyplot as plt

import config
from trainer import run_training


def moving_average(data, window=50):
    if len(data) < window:
        return np.array(data)
    return np.convolve(data, np.ones(window) / window, mode="valid")


def save_results(dqn_data, ddqn_data):
    # 1. Guardar CSV con métricas episodio a episodio (incluyendo métricas operativas)
    csv_path = os.path.join(config.OUTPUT_DIR, "metricas_reto3.csv")
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "episodio",
            "dqn_recompensa",
            "ddqn_recompensa",
            "dqn_q_promedio",
            "ddqn_q_promedio",
            "dqn_loss",
            "ddqn_loss",
            "dqn_aterrizaje",
            "ddqn_aterrizaje",
            "dqn_choque",
            "ddqn_choque",
            "dqn_pasos_motor",
            "ddqn_pasos_motor",
            "dqn_vy_final",
            "ddqn_vy_final",
        ])
        for i in range(config.EPISODES):
            writer.writerow([
                i + 1,
                round(dqn_data["rewards"][i], 3),
                round(ddqn_data["rewards"][i], 3),
                round(dqn_data["mean_q"][i], 4),
                round(ddqn_data["mean_q"][i], 4),
                round(dqn_data["losses"][i], 5),
                round(ddqn_data["losses"][i], 5),
                dqn_data["landings"][i],
                ddqn_data["landings"][i],
                dqn_data["crashes"][i],
                ddqn_data["crashes"][i],
                dqn_data["fuel_steps"][i],
                ddqn_data["fuel_steps"][i],
                round(dqn_data["final_vy"][i], 4),
                round(ddqn_data["final_vy"][i], 4),
            ])

    episodes_axis = np.arange(1, config.EPISODES + 1)

    # 2. Gráfico comparativo de valores Q promedio
    plt.figure(figsize=(10, 5))
    plt.plot(episodes_axis, dqn_data["mean_q"], color="salmon", alpha=0.35, label="DQN (Q prom. por ep.)")
    plt.plot(episodes_axis, ddqn_data["mean_q"], color="cornflowerblue", alpha=0.35, label="Double DQN (Q prom. por ep.)")

    ma_q_dqn = moving_average(dqn_data["mean_q"], window=30)
    ma_q_ddqn = moving_average(ddqn_data["mean_q"], window=30)
    x_ma_q = np.arange(30, config.EPISODES + 1)

    plt.plot(x_ma_q, ma_q_dqn, color="crimson", linewidth=2, label="DQN (Media móvil 30 ep.)")
    plt.plot(x_ma_q, ma_q_ddqn, color="navy", linewidth=2, label="Double DQN (Media móvil 30 ep.)")

    plt.title("Comparación de Valores Q Predichos: DQN vs. Double DQN (LunarLander-v3)")
    plt.xlabel("Episodio")
    plt.ylabel("Valor Q Promedio Predicho")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, "comparacion_q_valores.png"), dpi=150)
    plt.close()

    # 3. Gráfico comparativo de recompensas
    plt.figure(figsize=(10, 5))
    plt.plot(episodes_axis, dqn_data["rewards"], color="lightcoral", alpha=0.35, label="DQN (Recompensa ep.)")
    plt.plot(episodes_axis, ddqn_data["rewards"], color="lightblue", alpha=0.35, label="Double DQN (Recompensa ep.)")

    ma_r_dqn = moving_average(dqn_data["rewards"], window=50)
    ma_r_ddqn = moving_average(ddqn_data["rewards"], window=50)
    x_ma_r = np.arange(50, config.EPISODES + 1)

    plt.plot(x_ma_r, ma_r_dqn, color="darkred", linewidth=2, label="DQN (Media móvil 50 ep.)")
    plt.plot(x_ma_r, ma_r_ddqn, color="darkblue", linewidth=2, label="Double DQN (Media móvil 50 ep.)")

    plt.title("Recompensa por Episodio: DQN vs. Double DQN (600 Episodios)")
    plt.xlabel("Episodio")
    plt.ylabel("Recompensa Acumulada")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(config.OUTPUT_DIR, "comparacion_recompensas.png"), dpi=150)
    plt.close()

    # 4. Reporte consolidado
    dqn_q_global = float(np.mean(dqn_data["mean_q"]))
    ddqn_q_global = float(np.mean(ddqn_data["mean_q"]))
    dqn_r_global = float(np.mean(dqn_data["rewards"]))
    ddqn_r_global = float(np.mean(ddqn_data["rewards"]))
    dqn_r_last100 = float(np.mean(dqn_data["rewards"][-100:]))
    ddqn_r_last100 = float(np.mean(ddqn_data["rewards"][-100:]))

    dqn_m = dqn_data.get("metrics", {})
    ddqn_m = ddqn_data.get("metrics", {})

    report_text = (
        "=== REPORTE DE PRUEBAS - RETO 3 (LunarLander-v3: DQN vs. Double DQN) ===\n"
        f"Episodios entrenados por modelo: {config.EPISODES}\n"
        f"Hiperparámetros: lr={config.LR}, gamma={config.GAMMA}, batch_size={config.BATCH_SIZE}, "
        f"target_update_freq={config.TARGET_UPDATE_FREQ}\n\n"
        "--- Valores Q Promedio Predichos ---\n"
        f"DQN promedio global (600 ep.):        {dqn_q_global:.4f}\n"
        f"Double DQN promedio global (600 ep.): {ddqn_q_global:.4f}\n"
        f"Diferencia (DDQN - DQN):              {ddqn_q_global - dqn_q_global:+.4f}\n\n"
        "--- Recompensas Obtenidas ---\n"
        f"DQN recompensa promedio (600 ep.):        {dqn_r_global:.2f} | Últimos 100 ep.: {dqn_r_last100:.2f}\n"
        f"Double DQN recompensa promedio (600 ep.): {ddqn_r_global:.2f} | Últimos 100 ep.: {ddqn_r_last100:.2f}\n\n"
        "--- Métricas Operativas (Aproximación) ---\n"
        f"DQN aterrizajes (global / ult.100):        "
        f"{dqn_m.get('landing_rate_global', 0.0):.1f}% / {dqn_m.get('landing_rate_last100', 0.0):.1f}% | "
        f"Choques: {dqn_m.get('crash_rate_global', 0.0):.1f}% | "
        f"Pasos motor prom.: {dqn_m.get('avg_fuel_steps', 0.0):.1f} | "
        f"vy final prom.: {dqn_m.get('avg_final_vy', 0.0):.3f}\n"
        f"DDQN aterrizajes (global / ult.100):       "
        f"{ddqn_m.get('landing_rate_global', 0.0):.1f}% / {ddqn_m.get('landing_rate_last100', 0.0):.1f}% | "
        f"Choques: {ddqn_m.get('crash_rate_global', 0.0):.1f}% | "
        f"Pasos motor prom.: {ddqn_m.get('avg_fuel_steps', 0.0):.1f} | "
        f"vy final prom.: {ddqn_m.get('avg_final_vy', 0.0):.3f}\n\n"
        "--- Eficiencia Computacional ---\n"
        f"DQN ({dqn_m.get('device', 'cpu')}):  {dqn_m.get('elapsed_sec', 0.0):.2f} s | "
        f"{dqn_m.get('sec_per_episode', 0.0)*1000:.1f} ms/ep | "
        f"{dqn_m.get('steps_per_sec', 0.0):.1f} pasos/s | "
        f"Pico RAM: {dqn_m.get('peak_ram_mb', 0.0):.2f} MB\n"
        f"DDQN ({ddqn_m.get('device', 'cpu')}): {ddqn_m.get('elapsed_sec', 0.0):.2f} s | "
        f"{ddqn_m.get('sec_per_episode', 0.0)*1000:.1f} ms/ep | "
        f"{ddqn_m.get('steps_per_sec', 0.0):.1f} pasos/s | "
        f"Pico RAM: {ddqn_m.get('peak_ram_mb', 0.0):.2f} MB\n"
    )

    report_path = os.path.join(config.OUTPUT_DIR, "reporte_pruebas_reto3.txt")
    with open(report_path, mode="w", encoding="utf-8") as f:
        f.write(report_text)

    print("\n" + report_text)


if __name__ == "__main__":
    seed = getattr(config, "BASE_SEED", None)
    dqn_results = run_training("dqn", seed=seed)
    ddqn_results = run_training("ddqn", seed=seed)
    save_results(dqn_results, ddqn_results)