"""Shared settings for preprocessing, training and evaluation."""

# Signal and windowing
SAMPLING_RATE = 200   # Hz
WINDOW_MS = 200
STEP_MS = 100
WINDOW_SIZE = int(SAMPLING_RATE * WINDOW_MS / 1000)   # 40 samples
STEP_SIZE = int(SAMPLING_RATE * STEP_MS / 1000)       # 20 samples
CUTOFF_FREQ = 1.0     # Hz, low-pass cutoff for the EMG envelope
NUM_CHANNELS = 16
NUM_CLASSES = 52

# Training
BATCH_SIZE = 128
EPOCHS = 500
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
SEED = 42

# Attacks
ATTACK_EPSILON = 0.02
ATTACK_ALPHA = 0.002
ATTACK_ITERATIONS = 10
UAP_ITERATIONS = 50
REPLAY_SHIFT = 0.2
BANDLIMITED_CUTOFF = 5.0   # Hz

# Confidence gate (CCRM)
MAX_CLEAN_REJECTION = 0.05

# Trained weights on Hugging Face
HF_REPO = "Brad4321/mtech-emg-robust-model"
HF_BASE_MODEL = "base_model/base_model_acc_0.9706.keras"
HF_ROBUST_MODEL = "robust_model2/robust_model_acc_0.9568.keras"
