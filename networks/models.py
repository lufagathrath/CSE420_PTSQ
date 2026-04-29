"""
CNN architectures for MinAtar agents.
"""

import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
	def __init__(self, in_channels, num_actions):
		super().__init__()

		self.conv = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1)

		def size_linear_unit(size, kernel_size=3, stride=1):
			return (size - (kernel_size - 1) - 1) // stride + 1
		num_linear_units = size_linear_unit(10) * size_linear_unit(10) * 32
		self.fc_hidden = nn.Linear(in_features=num_linear_units, out_features=256)
		self.output = nn.Linear(in_features=256, out_features=num_actions)

	def forward(self, x):
		x = F.relu(self.conv(x))
		x = F.relu(self.fc_hidden(x.view(x.size(0), -1)))
		return self.output(x)



class CNN_half(nn.Module):
	def __init__(self, in_channels, num_actions):
		super().__init__()

		self.conv = nn.Conv2d(in_channels, 16, kernel_size=3, stride=1)

		def size_linear_unit(size, kernel_size=3, stride=1):
			return (size - (kernel_size - 1) - 1) // stride + 1
		num_linear_units = size_linear_unit(10) * size_linear_unit(10) * 16
		self.fc_hidden = nn.Linear(in_features=num_linear_units, out_features=128)
		self.output = nn.Linear(in_features=128, out_features=num_actions)

	def forward(self, x):
		x = F.relu(self.conv(x))
		x = F.relu(self.fc_hidden(x.view(x.size(0), -1)))
		return self.output(x)


class LayerNormalization(nn.Module):
    """
    Layer normalization over spatial and channel dimensions per sample.

    Used by Stream-Q for activation normalization. Normalizes over (C, H, W)
    dimensions only, NOT the batch dimension, to ensure consistent feature
    representations between streaming (single sample) and batch modes.

    Reference: Stream-Q paper Section 3.3
    """
    def __init__(self):
        super().__init__()

    def forward(self, x):
        if x.dim() == 4:  # Batch mode (B, C, H, W)
            return F.layer_norm(x, x.size()[1:])  # Normalize over (C, H, W) only
        else:  # Single sample (C, H, W) or other shapes
            return F.layer_norm(x, x.size())

    def extra_repr(self) -> str:
        return "Layer Normalization (all dimensions)"


class CNN_StreamQ(nn.Module):
	def __init__(self, in_channels, num_actions, hidden_size=128):
		super().__init__()

		self.conv = nn.Conv2d(in_channels, 16, kernel_size=3, stride=1)
		self.conv_norm = LayerNormalization()
		self.fc_hidden = nn.Linear(1024, hidden_size)
		self.fc_norm = LayerNormalization()
		self.output = nn.Linear(hidden_size, num_actions)

	def q(self, x):
		return self.forward(x)

	def forward(self, x):
		x = F.leaky_relu(self.conv_norm(self.conv(x)))
		x = F.leaky_relu(self.fc_norm(self.fc_hidden(x.flatten(start_dim=0))))
		return self.output(x)


class CNN_StreamQ_half(nn.Module):
	def __init__(self, in_channels, num_actions, hidden_size=64):
		super().__init__()

		self.conv = nn.Conv2d(in_channels, 8, kernel_size=3, stride=1)
		self.conv_norm = LayerNormalization()
		self.fc_hidden = nn.Linear(512, hidden_size)
		self.fc_norm = LayerNormalization()
		self.output = nn.Linear(hidden_size, num_actions)

	def forward_single(self, x):
		x = F.leaky_relu(self.conv_norm(self.conv(x)))
		x = F.leaky_relu(self.fc_norm(self.fc_hidden(x.flatten(start_dim=0))))
		return self.output(x)

	def forward_batch(self, x):
		x = F.leaky_relu(self.conv_norm(self.conv(x)))
		x = F.leaky_relu(self.fc_norm(self.fc_hidden(x.flatten(start_dim=1))))
		return self.output(x)

	def forward(self, x):
		if x.dim() == 3:
			return self.forward_single(x)
		else:
			return self.forward_batch(x)


class CNN_StreamQ_half_large(nn.Module):
	def __init__(self, in_channels, num_actions, hidden_size=128):
		super().__init__()

		self.conv = nn.Conv2d(in_channels, 16, kernel_size=3, stride=1)
		self.conv_norm = LayerNormalization()
		self.fc_hidden = nn.Linear(1024, hidden_size)
		self.fc_norm = LayerNormalization()
		self.output = nn.Linear(hidden_size, num_actions)

	def forward_single(self, x):
		x = F.leaky_relu(self.conv_norm(self.conv(x)))
		x = F.leaky_relu(self.fc_norm(self.fc_hidden(x.flatten(start_dim=0))))
		return self.output(x)

	def forward_batch(self, x):
		x = F.leaky_relu(self.conv_norm(self.conv(x)))
		x = F.leaky_relu(self.fc_norm(self.fc_hidden(x.flatten(start_dim=1))))
		return self.output(x)

	def forward(self, x):
		if x.dim() == 3:
			return self.forward_single(x)
		else:
			return self.forward_batch(x)