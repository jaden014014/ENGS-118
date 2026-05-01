from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from env_voltage_control import VoltageControlEnv

# Create the environment
env = VoltageControlEnv()

# Create the PPO agent
model = PPO(
    "MlpPolicy",  # simple neural network policy
    env,
    learning_rate=3e-4,
    n_steps=288,
    batch_size=64,
    verbose=1
)

# Train for 100,000 steps
model.learn(total_timesteps=100_000) 

# Save the trained policy
model.save("ppo_voltage_control")
print("Training done. Policy saved.")