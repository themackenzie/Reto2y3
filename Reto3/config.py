import os

ENV_NAME = "LunarLander-v3"
EPISODES = 600

# Arquitectura y optimización (partiendo de Práctica B)
HIDDEN_DIM = 128
LR = 1e-3
GAMMA = 0.99
BATCH_SIZE = 64
BUFFER_CAPACITY = 50000

# Exploración epsilon-greedy
EPSILON_START = 1.0
EPSILON_MIN = 0.02
EPSILON_DECAY = 0.992

# Sincronización de red objetivo
TARGET_UPDATE_FREQ = 10

# Reproducibilidad, evaluación física y eficiencia (opcionales)
BASE_SEED = 42
EVAL_EPISODES = 100
ENABLE_RESOURCE_LOG = True

# Directorio para gráficos, métricas y reportes
OUTPUT_DIR = "resultados_reto3"
os.makedirs(OUTPUT_DIR, exist_ok=True)