from math import e
import matplotlib.pyplot as plt
import gymnasium as gym
import numpy as np
import torch
from torch.nn import Linear, ReLU, Module, Sequential
from torch.optim import SGD


class NaivePolicy:
    def __init__(self):
        pass
    
    def __call__(self, observation, possible_actions, epsilon=None):
        pole_angle = observation[2]
        if pole_angle == 0:
            return possible_actions.sample(np.array([1, 1], dtype=np.int8))
        return possible_actions.sample(np.array([1, 0], dtype=np.int8)) if pole_angle < 0 else possible_actions.sample(np.array([0, 1], dtype=np.int8))

class QLearnPolicy:
    def __init__(self, value_network, rng=np.random.default_rng()):
        self.value_network = value_network
        self.rng = rng
        self.loss_history = []
    
    def __call__(self, observation, possible_actions, epsilon):
        num_actions = possible_actions.n
        if self.rng.random() < epsilon:
            return possible_actions.sample(np.ones((num_actions,), dtype=np.int8))
        
        # evaluate q_value of each possible action and take argmax
        actions = np.arange(num_actions).reshape(-1, 1)
        # print('possible actions: ', possible_actions)
        # print('observation before reshape: ', observation)
        observation = np.repeat(observation.reshape((1, -1)), num_actions, axis=0)
        
        # print('actions: ', actions)
        # print('observation: ', observation)
        x = np.concatenate((observation, actions), axis=1)
        
        action_values = self.value_network(torch.from_numpy(x).to(torch.float32))
        
        selected_actions = np.zeros((num_actions,), dtype=np.int8)
        selected_actions[torch.argmax(action_values)] = 1
        print('selected action: ', selected_actions)
        return possible_actions.sample(selected_actions)

    def train(self, experience_replay_buf_x, experience_replay_buf_y, num_train_iterations, log_level=0):
        learning_rate = 0.001
        optimizer = SGD(self.value_network.parameters(), lr=learning_rate)

        target = torch.from_numpy(experience_replay_buf_y).to(torch.float32)
        for train_iter in range(num_train_iterations):
            if log_level >= 1:
                print(f'policy_eval: training QNetwork ({train_iter}/{num_train_iterations})')
            
            pred = self.value_network(torch.from_numpy(experience_replay_buf_x).to(torch.float32))
            loss = 1/pred.shape[0] * torch.sum(torch.square(pred - target))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            self.loss_history.append(loss.detach().numpy())

class QNetwork(Module):
    # network that approximates the q-value(s, a), predicting the expected
    # return of the state-action pair
    def __init__(self, num_intermediate_layers, num_actions, num_states):
        super().__init__()
        self.layers = []
        self.layers.append(Linear(num_actions + num_states, 128))
        self.layers.append(ReLU())
        for _ in range(num_intermediate_layers):
            self.layers.append(Linear(128, 128))
            self.layers.append(ReLU())
        self.layers.append(Linear(128, 1, bias=True))
        self.network = Sequential(*self.layers)
    
    def forward(self, x):
        return self.network(x)

def min_max_normalize(v):
    v_min, v_max = np.min(v), np.max(v)
    return (v - v_min) / (v_max - v_min)

def log_transform(v):
    if v == 0:
        return 0
    sign = -1 if v < 0 else 1
    return sign * np.log(np.abs(v))

# Monte Carlo training
class MonteCarloTrainer:
    # Monte Carlo trainer that trains the QNetwork with options to 
    # do experience replay and fixed Q-targets
    def __init__(self, env, policy, num_eval_episodes, num_train_iterations, batch_size=1, epsilon_start=1.0, epsilon_end=0.0, epsilon_decay_steps=1000, gamma=0.9, log_level=0):
        self.env = env
        self.policy = policy
        self.num_eval_episodes = num_eval_episodes
        self.num_train_iterations = num_train_iterations
        self.batch_size = batch_size
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.epsilon = epsilon_start
        self.gamma = gamma # reward decay
        self.log_level = log_level
        # change to dim(observation_space) + dim(action_space)
        self.experience_replay_buf_x = np.empty((0, 5)) 
        self.experience_replay_buf_y = np.empty((0, 1))
        self.current_step = 0
    
    @staticmethod
    def transform_data(x):
        vectorized_log_transform = np.vectorize(log_transform)
        # do preprocessing on input data
        x[:, 1] = vectorized_log_transform(x[:, 1])
        x[:, 3] = vectorized_log_transform(x[:, 3])
        
        
        return x
        
    def train(self):
        for episode in range(self.num_eval_episodes):
            if self.log_level >= 1:
                print(f'policy_eval: running episode {episode}')
            observation, info = self.env.reset(seed=42)
            episode_trajectory = []
            rewards = []
            
            terminated = False
            while not terminated:
                action = self.policy(observation, self.env.action_space, self.epsilon)
                # print('observation: ', observation)
                # print('action: ', action)
                episode_trajectory.append(np.concatenate((observation, [action])))

                observation, reward, terminated, truncated, info = self.env.step(action)
                
                if terminated:
                    traj_len = len(episode_trajectory)
                    rewards = [self.gamma**(traj_len - 1 - i) * reward for i in range(traj_len)]
            assert(len(episode_trajectory) == len(rewards))

            self.experience_replay_buf_x = np.concatenate((self.experience_replay_buf_x, np.array(episode_trajectory)), axis=0)
            self.experience_replay_buf_y = np.concatenate((self.experience_replay_buf_y, np.expand_dims(np.array(rewards), axis=1)), axis=0)
            
            self.epsilon = max(self.epsilon_end, self.epsilon_start - (self.epsilon_start - self.epsilon_end) * (self.current_step / self.epsilon_decay_steps))

        # train value network on experience replay buffer
        np.random.shuffle(self.experience_replay_buf_x)
        np.random.shuffle(self.experience_replay_buf_y)
       
        self.experience_replay_buf_x = MonteCarloTrainer.transform_data(self.experience_replay_buf_x)
        print('experience replay x: ', self.experience_replay_buf_x)
        self.policy.train(self.experience_replay_buf_x, self.experience_replay_buf_y, self.num_train_iterations, log_level=self.log_level)
        

def main():
    env = gym.make("CartPole-v1", render_mode="human")
    observation, info = env.reset(seed=42)
   
    cached = False
    train = False
    cache_path = "weights.pth"
    value_network = QNetwork(3, env.observation_space.shape[0], 1)
    if not cached:
        policy = QLearnPolicy(value_network)
        trainer = MonteCarloTrainer(env, policy, 200, 100, 1, epsilon_decay_steps=2000, log_level=1)
        for i in range(10):
            trainer.train()
            
        plt.plot(policy.loss_history)
        plt.title("loss history")
        plt.show()
    else:
        value_network.load_state_dict(torch.load(cache_path))
        policy = QLearnPolicy(value_network)
        trainer = MonteCarloTrainer(env, policy, 200, 30, 1, epsilon_decay_steps=2000, log_level=1)
        
        if train:
            for i in range(10):
                trainer.train()
            
            plt.plot(policy.loss_history)
            plt.title("loss history")
            plt.show()
    
    observation, info = env.reset(seed=42)


    for _ in range(10000):
        observation = MonteCarloTrainer.transform_data(observation.reshape(1, -1))
        action = policy(observation, env.action_space, 0)
        observation, reward, terminated, truncated, info = env.step(action)

        #print('observation: ', observation)
        if terminated or truncated:
            observation, info = env.reset()
            print('game over!')
    env.close()
    
    if not cached:
        torch.save(value_network.state_dict(), cache_path)

if __name__ == "__main__":
    main()
