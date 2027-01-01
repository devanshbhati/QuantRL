import numpy as np
import gymnasium as gym
from gymnasium import spaces
from inventory_config import *


class InventoryEnv(gym.Env):
    """Single-item inventory control. State = stock on the shelf, action = items to order."""

    def __init__(self, cap=CAP, lam=LAMBDA, horizon=HORIZON):
        super().__init__()
        self.cap, self.lam, self.horizon = cap, lam, horizon
        self.observation_space = spaces.Discrete(cap + 1)
        self.action_space = spaces.Discrete(cap + 1)
        self.stock = START_STOCK
        self.t = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.stock = START_STOCK
        self.t = 0
        return int(self.stock), {}

    def step(self, action):
        units = min(int(action), self.cap - self.stock)
        stock = self.stock + units
        demand = int(self.np_random.poisson(self.lam))
        sales = min(stock, demand)
        unmet = demand - sales
        left = stock - sales
        reward = float(PRICE * sales - COST * units - HOLD * left - STOCKOUT * unmet)
        self.stock = int(left)
        self.t += 1
        terminated = False
        truncated = self.t >= self.horizon
        return self.stock, reward, terminated, truncated, {"demand": demand}
