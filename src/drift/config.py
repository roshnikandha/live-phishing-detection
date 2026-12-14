
# Drift detection configuration

# Number of predictions in each monitoring window
WINDOW_SIZE = 100

# Relative importance of the two drift metrics
LATENT_WEIGHT = 0.6
CONFIDENCE_WEIGHT = 0.4

# Combined drift score threshold
DRIFT_THRESHOLD = 0.5

# Consecutive drift windows required to trigger retraining
SUSTAINED_DRIFT_WINDOWS = 3

# Numerical stability
EPSILON = 1e-8

# Selective retraining parameters
RETRAIN_EPOCHS = 5
RETRAIN_LEARNING_RATE = 0.0001
RETRAIN_BATCH_SIZE = 32
