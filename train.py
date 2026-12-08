import torch
from environment import FrozenLakeEnvironment
from dqn_agent import DQNAgent

import matplotlib.pyplot as plt


# ==================================
# 1. CREATE ENVIRONMENT AND AGENT
# ==================================

game = FrozenLakeEnvironment()

agent = DQNAgent(
    game.state_size,
    game.action_size
)


# ==================================
# 2. TRAINING SETTINGS
# ==================================

episodes = 1000
max_steps = 100

rewards_history = []
success_history = []
loss_history = []


# ==================================
# 3. TRAINING LOOP
# ==================================

for episode in range(episodes):

    state = game.reset()

    total_reward = 0
    episode_losses = []

    for step in range(max_steps):

        # Select action using epsilon-greedy
        action = agent.select_action(state)

        # Perform action in environment
        next_state, reward, done = game.step(action)

        # Store experience in replay memory
        agent.remember(
            state,
            action,
            reward,
            next_state,
            done
        )

        # Train DQN
        loss = agent.train()

        if loss is not None:
            episode_losses.append(loss)

        # Move to next state
        state = next_state

        total_reward += reward

        # End episode if goal or hole is reached
        if done:
            break

    # ==================================
    # 4. UPDATE EPSILON
    # ==================================

    agent.decay_epsilon()

    # ==================================
    # 5. STORE TRAINING RESULTS
    # ==================================

    rewards_history.append(total_reward)

    success_history.append(
        1 if total_reward > 0 else 0
    )

    average_loss = (
        sum(episode_losses) / len(episode_losses)
        if episode_losses else 0
    )

    loss_history.append(average_loss)

    # ==================================
    # 6. DISPLAY PROGRESS EVERY 100 EPISODES
    # ==================================

    if (episode + 1) % 100 == 0:

        success_rate = (
            sum(success_history[-100:]) / 100
        ) * 100

        print(
            f"Episode: {episode + 1}/{episodes} | "
            f"Reward: {total_reward} | "
            f"Epsilon: {agent.epsilon:.3f} | "
            f"Success Rate: {success_rate:.2f}% | "
            f"Loss: {average_loss:.4f}"
        )


# ==================================
# 7. CLOSE ENVIRONMENT
# ==================================

# Save trained DQN model
torch.save(
    agent.model.state_dict(),
    "dqn_frozenlake.pth"
)

print("Trained model saved successfully!")

game.close()


# ==================================
# 8. REWARD GRAPH
# ==================================

plt.figure(figsize=(10, 5))

plt.plot(rewards_history)

plt.title("DQN Training Rewards")
plt.xlabel("Episode")
plt.ylabel("Total Reward")

plt.grid(True)

plt.tight_layout()
plt.show()


# ==================================
# 9. SUCCESS RATE GRAPH
# ==================================

window = 100

success_rates = []

for i in range(len(success_history)):

    recent = success_history[max(0, i - window + 1):i + 1]

    rate = sum(recent) / len(recent) * 100

    success_rates.append(rate)


plt.figure(figsize=(10, 5))

plt.plot(success_rates)

plt.title("DQN Success Rate")
plt.xlabel("Episode")
plt.ylabel("Success Rate (%)")

plt.ylim(0, 100)
plt.grid(True)

plt.tight_layout()
plt.show()


# ==================================
# 10. TRAINING LOSS GRAPH
# ==================================

plt.figure(figsize=(10, 5))

plt.plot(loss_history)

plt.title("DQN Training Loss")
plt.xlabel("Episode")
plt.ylabel("Average Loss")

plt.grid(True)

plt.tight_layout()
plt.show()


# ==================================
# 11. FINAL RESULTS
# ==================================

total_success = sum(success_history)

overall_success_rate = (
    total_success / episodes
) * 100

print("\n========== TRAINING COMPLETED ==========")

print("Total Episodes:", episodes)

print("Successful Episodes:", total_success)

print(f"Overall Success Rate: {overall_success_rate:.2f}%")

print(f"Final Epsilon: {agent.epsilon:.4f}")

print("========================================")
