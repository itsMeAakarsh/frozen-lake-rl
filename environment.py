
import gymnasium as gym


class FrozenLakeEnvironment:

    def __init__(self):

        self.env = gym.make(
            "FrozenLake-v1",
            map_name="4x4",
            is_slippery=False
        )

        self.state_size = self.env.observation_space.n
        self.action_size = self.env.action_space.n

    def reset(self):

        state, info = self.env.reset()
        return state

    def step(self, action):

        next_state, reward, terminated, truncated, info = self.env.step(action)

        done = terminated or truncated

        return next_state, reward, done

    def close(self):
        self.env.close()
