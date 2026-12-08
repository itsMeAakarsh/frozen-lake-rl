
from environment import FrozenLakeEnvironment
from dqn_agent import DQNAgent


game = FrozenLakeEnvironment()

agent = DQNAgent(
    game.state_size,
    game.action_size
)

state = game.reset()

action = agent.select_action(state)

next_state, reward, done = game.step(action)

agent.remember(
    state,
    action,
    reward,
    next_state,
    done
)

print("Current State:", state)
print("Selected Action:", action)
print("Next State:", next_state)
print("Reward:", reward)
print("Replay Memory:", len(agent.memory))

# Add more experiences to test training
for i in range(70):

    state = game.reset()

    for j in range(20):

        action = agent.select_action(state)

        next_state, reward, done = game.step(action)

        agent.remember(
            state,
            action,
            reward,
            next_state,
            done
        )

        state = next_state

        if done:
            break

loss = agent.train()

print("Training Loss:", loss)
print("Current Epsilon:", agent.epsilon)

game.close()
