
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque


# ==========================================
# 1. DEEP Q NETWORK (NEURAL NETWORK)
# ==========================================

class DQN(nn.Module):

    def __init__(self, state_size, action_size):

        super(DQN, self).__init__()

        self.network = nn.Sequential(

            nn.Linear(state_size, 64),
            nn.ReLU(),

            nn.Linear(64, 64),
            nn.ReLU(),

            nn.Linear(64, action_size)
        )

    def forward(self, state):

        return self.network(state)


# ==========================================
# 2. DQN AGENT
# ==========================================

class DQNAgent:

    def __init__(self, state_size, action_size):

        self.state_size = state_size
        self.action_size = action_size

        # Hyperparameters
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995
        self.learning_rate = 0.001

        self.batch_size = 64

        # Replay Memory
        self.memory = deque(maxlen=10000)

        # Online Network
        self.model = DQN(state_size, action_size)

        # Target Network
        self.target_model = DQN(state_size, action_size)

        self.target_model.load_state_dict(
            self.model.state_dict()
        )

        self.target_model.eval()

        # Optimizer and Loss
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate
        )

        self.loss_function = nn.SmoothL1Loss()

        self.update_counter = 0
        self.target_update_frequency = 200

    # ======================================
    # 3. STATE ENCODING
    # ======================================

    def encode_state(self, state):

        encoded = np.zeros(
            self.state_size,
            dtype=np.float32
        )

        encoded[state] = 1.0

        return encoded

    # ======================================
    # 4. ACTION SELECTION
    # ======================================

    def select_action(self, state, training=True):

        # Exploration
        if training and random.random() < self.epsilon:

            return random.randrange(self.action_size)

        # Exploitation
        state_tensor = torch.FloatTensor(
            self.encode_state(state)
        ).unsqueeze(0)

        with torch.no_grad():

            q_values = self.model(state_tensor)

        return torch.argmax(q_values).item()

    # ======================================
    # 5. STORE EXPERIENCE
    # ======================================

    def remember(self, state, action, reward, next_state, done):

        self.memory.append(
            (state, action, reward, next_state, done)
        )

    # ======================================
    # 6. TRAIN THE NETWORK
    # ======================================

    def train(self):

        if len(self.memory) < self.batch_size:

            return None

        # Sample random experiences
        batch = random.sample(
            self.memory,
            self.batch_size
        )

        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []

        for state, action, reward, next_state, done in batch:

            states.append(self.encode_state(state))
            actions.append(action)
            rewards.append(reward)
            next_states.append(self.encode_state(next_state))
            dones.append(done)

        # Convert to PyTorch tensors
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones)

        # Calculate current Q values
        current_q = self.model(states)

        current_q = current_q.gather(
            1,
            actions.unsqueeze(1)
        ).squeeze(1)

        # Calculate target Q values
        with torch.no_grad():

            next_q = self.target_model(next_states)

            max_next_q = next_q.max(1)[0]

            target_q = (
                rewards
                + self.gamma * max_next_q * (1 - dones)
            )

        # Calculate loss
        loss = self.loss_function(
            current_q,
            target_q
        )

        # Backpropagation
        self.optimizer.zero_grad()

        loss.backward()

        self.optimizer.step()

        # Update target network periodically
        self.update_counter += 1

        if self.update_counter % self.target_update_frequency == 0:

            self.target_model.load_state_dict(
                self.model.state_dict()
            )

        return loss.item()

    # ======================================
    # 7. EPSILON DECAY
    # ======================================

    def decay_epsilon(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )
