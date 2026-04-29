"""
Replay buffers for DQN-style agents.
"""

import torch
from collections import deque
import random
import numpy as np

class expReplay():
	def __init__(self, batch_size, device):
		self.memory = deque(maxlen=100000)
		self.batch_size = batch_size
		self.device = device

	def store(self, obs, action, next_obs, reward, done):
		# Store as numpy arrays to avoid tensor creation overhead on every step
		state = np.moveaxis(obs, 2, 0).astype(np.float32)
		next_state = np.moveaxis(next_obs, 2, 0).astype(np.float32)
		self.memory.append((state, action, next_state, reward, float(done)))

	def sample(self):
		if len(self.memory) >= self.batch_size:
			batch = random.sample(self.memory, self.batch_size)
		else:
			batch = list(self.memory)
		states, actions, next_states, rewards, dones = zip(*batch)

		# Batch convert: stack as numpy first, then single tensor conversion
		# Use contiguous() to ensure memory layout is compatible with view() operations
		states = torch.from_numpy(np.stack(states)).to(self.device).contiguous()
		next_states = torch.from_numpy(np.stack(next_states)).to(self.device).contiguous()
		actions = torch.tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
		rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
		dones = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

		return states, actions, next_states, rewards, dones

	def size(self):
		return len(self.memory)

	def delete(self):
		self.memory.clear()

class expReplay_PM():
	def __init__(self, max_size, batch_size, device):
		self.memory = deque(maxlen=max_size)
		self.batch_size = batch_size
		self.device = device

	def store(self, obs, action, val_p):
		# Store as numpy arrays to avoid tensor creation overhead on every step
		state = np.moveaxis(obs, 2, 0).astype(np.float32)
		self.memory.append((state, action, val_p))

	def sample(self):
		if len(self.memory) >= self.batch_size:
			batch = random.sample(self.memory, self.batch_size)
		else:
			batch = list(self.memory)
		states, actions, val_ps = zip(*batch)

		# Batch convert: stack as numpy first, then single tensor conversion
		# Use contiguous() to ensure memory layout is compatible with view() operations
		states = torch.from_numpy(np.stack(states)).to(self.device).contiguous()
		actions = torch.tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
		val_ps = torch.tensor(val_ps, dtype=torch.float32, device=self.device).unsqueeze(1)

		return states, actions, val_ps

	def size(self):
		return len(self.memory)

	def delete(self):
		self.memory.clear()