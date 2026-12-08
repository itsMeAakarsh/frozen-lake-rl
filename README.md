# Frozen Lake DQN

This project implements a Deep Q-Network (DQN) agent that learns to navigate the 4x4 `FrozenLake-v1` environment from Gymnasium. The lake is non-slippery, so each movement action has a deterministic result.

The project includes scripts for testing environment interactions, training the agent, saving the trained model, plotting training metrics, and visualizing episodes with Pygame.

## Features

- Double Q-learning implementation using an online and target PyTorch network
- Epsilon-greedy exploration with epsilon decay
- Experience replay memory
- Target-network updates every 200 training steps
- Training progress for reward, success rate, and loss
- Pygame visualization of the trained agent

## Project Structure

| File | Description |
| --- | --- |
| `environment.py` | Gymnasium wrapper for the 4x4 Frozen Lake environment |
| `dqn_agent.py` | DQN neural network and reinforcement-learning agent |
| `replay_buffer.py` | Standalone experience replay buffer |
| `train.py` | Main training script |
| `main.py` | Short script demonstrating one action and basic training |
| `visualization.py` | Pygame visualization of the trained agent |
| `dqn_frozenlake.pth` | Saved model weights |
| `requirements.txt` | Python dependencies |

## Environment

The agent operates on a 4x4 grid:

```text
S F F F
F H F H
F F F H
H F F G
```

- `S`: Starting position
- `F`: Frozen tile
- `H`: Hole
- `G`: Goal

The agent receives:

- `1.0` for reaching the goal
- `0.0` for every other transition
- A terminal state for falling into a hole or reaching the goal

Available actions are left, down, right, and up.

## Requirements

- Python 3.9 or newer
- PyTorch
- Gymnasium
- NumPy
- Matplotlib
- Pygame

## Installation

From Windows PowerShell, create and activate a virtual environment:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install torch gymnasium numpy matplotlib pygame
```

If the virtual environment activation policy blocks the activation script, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## Usage

### Train the DQN Agent

```powershell
python train.py
```

The training script runs for 1,000 episodes and displays progress every 100 episodes. It saves the trained model to `dqn_frozenlake.pth` and opens Matplotlib windows for:

- Episode reward
- Success rate
- Training loss

### Run the Demonstration

```powershell
python main.py
```

This script performs an environment step, stores experiences, runs a training update when enough memory is available, and prints the resulting state and training information.

### Visualize the Trained Agent

After training, launch the Pygame visualization:

```powershell
python visualization.py
```

Close the Pygame window to stop the visualization.

## Training Configuration

The default DQN settings are defined in `dqn_agent.py` and `train.py`:

| Setting | Default |
| --- | --- |
| Episodes | 1,000 |
| Maximum steps per episode | 100 |
| Replay memory size | 10,000 |
| Batch size | 64 |
| Learning rate | 0.001 |
| Discount factor | 0.99 |
| Initial epsilon | 1.0 |
| Minimum epsilon | 0.05 |
| Epsilon decay | 0.995 |
| Target-network update frequency | 200 training steps |

To experiment, adjust these values in `dqn_agent.py` or `train.py`.
