import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandapower as pp
import pandapower.networks as pn

class VoltageControlEnv(gym.Env):

    def __init__(self):
        super().__init__()
        
        # Load the network
        self.net = pn.case33bw()
        
        # Tap settings
        self.tap_pos = 0
        self.tap_min = -10
        self.tap_max = 10
        
        # Action space: 0 = tap down, 1 = stay, 2 = tap up
        self.action_space = spaces.Discrete(3)
        
        # Observation space: bus voltages (33 buses)
        self.observation_space = spaces.Box(
            low=0.8, high=1.2, shape=(33,), dtype=np.float32
        )
        
    def _apply_tap(self):
        self.net.ext_grid["vm_pu"] = 1.0 + self.tap_pos * 0.005
        pp.runpp(self.net, verbose=False)
        return self.net.res_bus.vm_pu.values.astype(np.float32)
    
    def reset(self, seed=None, options=None):
        self.tap_pos = 0
        obs = self._apply_tap()
        return obs, {}
    
    def step(self, action):
        # Apply action
        if action == 0:
            self.tap_pos = max(self.tap_min, self.tap_pos - 1)
        elif action == 2:
            self.tap_pos = min(self.tap_max, self.tap_pos + 1)
        
        # Get new voltages
        obs = self._apply_tap()
        
        # Calculate reward
        violations = np.sum((obs < 0.95) | (obs > 1.05))
        tap_penalty = 0.001 * abs(action - 1) #made smaller
        reward = -float(violations) - tap_penalty
        
        # Episode never ends (we'll set max steps in training)
        terminated = False
        truncated = False
        
        return obs, reward, terminated, truncated, {}
    
    def render(self):
        print(f"Tap: {self.tap_pos:+d} | Min V: {self.net.res_bus.vm_pu.min():.4f} | Max V: {self.net.res_bus.vm_pu.max():.4f}")