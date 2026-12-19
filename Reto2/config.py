import os

# Entorno y criterios del Reto 2
ENV_NAME = "MountainCar-v0"
GOAL_POSITION = 0.5
TARGET_EVAL_REWARD = -130.0
EVAL_EPISODES = 100

# Discretización unificada (bins para [posición, velocidad])
N_BINS = (24, 24)
GRID_CANDIDATES = ((10, 10), (24, 24), (36, 36))  # Para barridos opcionales sin alterar la corrida base

# Hiperparámetros de Q-Learning
EPISODES = 10000
ALPHA = 0.20              # Tasa de aprendizaje
ALPHA_MIN = 0.05          # Reducir alpha al final evita que la tabla Q oscile
ALPHA_DECAY = 0.9998
GAMMA = 0.99              # Factor de descuento
EPSILON_START = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.9994

# Reproducibilidad y eficiencia (opcionales / no intrusivas)
BASE_SEED = 42
EVAL_SEEDS = (42,)        # Ampliable a p.ej. (42, 123, 2026) para análisis multisemilla
ENABLE_RESOURCE_LOG = True

# Carpeta para guardar gráficos, tabla Q y resultados de pruebas
OUTPUT_DIR = "resultados_reto2"
os.makedirs(OUTPUT_DIR, exist_ok=True)