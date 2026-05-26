Melhor modelo até agora: best_dqn_20260521_184121_ep0250_eval76_30.pth

config-dqn.ini usado:
[training]
episodes = 4000
max_steps_per_episode = 2500
render_training = false
visual_fps = 60
turbo_fps = 360
checkpoint_dir = models
best_checkpoint_prefix = best_dqn
final_checkpoint_prefix = final_dqn
manual_checkpoint_prefix = manual_checkpoint
stop_file_path = STOP_TRAINING
seed = 42
learning_starts = 1000
train_frequency = 1
clip_rewards = false

[dqn]
gamma = 0.99
learning_rate = 0.0001
batch_size = 128
memory_size = 100000
hidden_size = 128
target_update_freq = 1000
epsilon_start = 1.0
epsilon_min = 0.05
epsilon_decay_steps = 2500000
double_dqn = true
dueling = true

[evaluation]
evaluate_every = 25
episodes = 20
final_episodes = 100
random_baseline_episodes = 50
epsilon = 0.0

[logging]
metrics_path = logs/training_metrics.csv
evaluation_scores_path = logs/evaluation_scores.csv
random_baseline_scores_path = logs/random_baseline_scores.csv
plot_dir = plots
