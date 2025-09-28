from math import e
from torch.nn import Linear, ReLU, Module, Sequential
from torch.optim import SGD

import argparse
import copy
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch

parser = argparse.ArgumentParser(
    description='Q-learning implementation'
)
parser.add_argument(
    '--cached_path',
    type=str,
    help='Path to the cached model from previous run',
    default=None
)
parser.add_argument(
    '--train_model',
    action='store_true',
    help='Wheter to perform training or just inference'
)
parser.add_argument(
    '--freeze_weights',
    action='store_true',
    help='Whether to freeze network weights' 
)
parser.add_argument(
    'trainer_type',
    type=str,
    help='Type of traininer (MonteCarlo or Qlearn)' 
)
parser.add_argument(
    '--verbose',
    default=False,
    action='store_true',
    help='Whether to print debug message'
)

parser.add_argument(
    '--num_episodes',
    default=200,
    help='number of episodes to run in every train iteration'
)
parser.add_argument(
    '--num_train_iterations',
    default=3,
    help='number of training iterations to update network weight at the end of every train iteration'
)
parser.add_argument(
    '--num_train_loop',
    default=10,
    help='number of times to run the training loop'
)
args = parser.parse_args()
class NaivePolicy:
    def __init__(self):
        pass
    
    def __call__(self, observation, possible_actions, epsilon=None):
        pole_angle = observation[2]
        if pole_angle == 0:
            return possible_actions.sample(np.array([1, 1], dtype=np.int8))
        return possible_actions.sample(np.array([1, 0], dtype=np.int8)) if pole_angle < 0 else possible_actions.sample(np.array([0, 1], dtype=np.int8))

def debug_print(msg, verbose=False):
    if not verbose:
        return
    print(msg)
class Policy:
    def __init__(self, value_network, rng=np.random.default_rng()):
        self.value_network = value_network
        self.delayed_value_network = copy.deepcopy(self.value_network)
        self.rng = rng
        self.loss_history = []
    
    def __call__(self, state, possible_actions, action_mask, epsilon):
        num_actions = len(action_mask)
        if epsilon != 0 and self.rng.random() < epsilon:
            return possible_actions.sample(np.ones((num_actions,), dtype=np.int8))
        
        action_values = self.evaluate_q(state, action_mask)
        
        selected_actions = np.zeros_like(action_values.detach().numpy(), dtype=np.int8)
        selected_actions[torch.argmax(action_values)] = 1
        return possible_actions.sample(selected_actions)

    def evaluate_q(self, state, action_mask):
        num_actions = len(action_mask)
        
        # evaluate q_value of each possible action and take argmax
        actions = np.arange(num_actions).reshape(-1, 1)
        state = np.repeat(state.reshape((1, -1)), num_actions, axis=0)
        
        x = np.concatenate((state, actions), axis=1)
        
        value_network = self.delayed_value_network if args.freeze_weights else self.value_network 
        action_values = value_network(torch.from_numpy(x).to(torch.float32))
        return action_values.flatten()
    
    def train(self, experience_replay_buf_x, experience_replay_buf_y, num_train_iterations, log_level=0, sample_eval_episodes=0.2):
        debug_print('running policy train()', args.verbose)
        learning_rate = 0.003

        optimizer = SGD(self.value_network.parameters(), lr=learning_rate, momentum=0.5)
        scheduler1 = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            num_train_iterations
        )

        for train_iter in range(num_train_iterations):
            if log_level >= 1:
                debug_print(f'policy_eval: training QNetwork ({train_iter}/{num_train_iterations})', args.verbose)
            
            sample_idxs = np.random.choice(len(experience_replay_buf_x), int(len(experience_replay_buf_x) * sample_eval_episodes))
            sample_experience_replay_buf_x = experience_replay_buf_x[sample_idxs] 
            sample_experience_replay_buf_y = experience_replay_buf_y[sample_idxs]
            target = torch.from_numpy(sample_experience_replay_buf_y).to(torch.float32)

            
            pred = self.value_network(torch.from_numpy(sample_experience_replay_buf_x).to(torch.float32))
            loss = 1/pred.shape[0] * torch.sum(torch.square(pred - target))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            self.loss_history.append(loss.detach().numpy())
            scheduler1.step()
    
    def swap_network(self):
        state_dict = self.value_network.state_dict()
        self.delayed_value_network.load_state_dict(state_dict)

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
        self.layers.append(Linear(128, 1, bias=False))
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

class Trainer:
    def __init__(self, env, policy, num_eval_episodes, num_train_iterations, **kwargs):
        self.env = env
        self.policy = policy
        self.num_eval_episodes = num_eval_episodes
        self.num_train_iterations = num_train_iterations
        self.sample_eval_episodes = getattr(kwargs, 'sample_eval_episodes',  0.2)
        self.batch_size = getattr(kwargs, 'batch_size',  1)
        self.epsilon_start = getattr(kwargs, 'epsilon_start',  1.0)
        self.epsilon_end = getattr(kwargs, 'epsilon_end',  0.0)
        self.epsilon_decay_steps = getattr(kwargs, 'epsilon_decay_steps',  1000)
        self.epsilon = self.epsilon_start
        self.gamma = getattr(kwargs, 'gamma',  0.9) # reward decay
        self.log_level = getattr(kwargs, 'log_level',  0)
    
        # change to dim(observation_space) + dim(action_space)
        self.experience_replay_buf_x = np.empty((0, 3)) 
        self.experience_replay_buf_y = np.empty((0, 1))
        self.current_step = 0
    
    @staticmethod
    def transform_data(x):
        vectorized_log_transform = np.vectorize(log_transform)
        # do preprocessing on input data
        x = vectorized_log_transform(x)
        
        return x

    def run_episode(self):
        NotImplementedError('not implemented')

    def train(self):
        debug_print('running trainer train()', args.verbose)
        for episode in range(self.num_eval_episodes):
            debug_print(f'episode {episode}', args.verbose)
            if self.log_level >= 1:
                debug_print(f'policy_eval: running episode {episode}', args.verbose)
            
            episode_trajectory, rewards = self.run_episode()
            debug_print(f'rewards: {rewards}', args.verbose)

            self.experience_replay_buf_x = np.concatenate((self.experience_replay_buf_x, np.array(episode_trajectory)), axis=0)
            self.experience_replay_buf_y = np.concatenate((self.experience_replay_buf_y, np.expand_dims(np.array(rewards), axis=1)), axis=0)
            
            self.epsilon = max(self.epsilon_end, self.epsilon_start - (self.epsilon_start - self.epsilon_end) * (self.current_step / self.epsilon_decay_steps))

        # train value network on experience replay buffer
        np.random.shuffle(self.experience_replay_buf_x)
        np.random.shuffle(self.experience_replay_buf_y)
    
        self.policy.train(self.experience_replay_buf_x, self.experience_replay_buf_y, self.num_train_iterations, log_level=self.log_level, sample_eval_episodes=self.sample_eval_episodes)
        
        # self.policy.swap_network()
        
    
# Monte Carlo training
class MonteCarloTrainer(Trainer):
    # Monte Carlo trainer that trains the QNetwork with experience replay
    def __init__(self, env, policy, num_eval_episodes, num_train_iterations, **kwargs):
        super().__init__(env, policy, num_eval_episodes, num_train_iterations, **kwargs)

    def run_episode(self):
        terminated = False
        episode_trajectory = []
        rewards = []
        observation, info = self.env.reset(seed=42)
        
        while not terminated:
            action = self.policy(observation, self.env.action_space, [1, 1], self.epsilon)
            observation, reward, terminated, truncated, info = self.env.step(action)
            observation = observation[[1, 3]]
            episode_trajectory.append(np.concatenate((observation, [action])))

            if terminated:
                traj_len = len(episode_trajectory)
                rewards = [self.gamma**(traj_len - 1 - i) * reward for i in range(traj_len)]
        assert(len(episode_trajectory) == len(rewards))
        return episode_trajectory, rewards

class QLearningTrainer(Trainer):
    def __init__(self, env, policy, num_eval_episodes, num_train_iterations, **kwargs):
        super().__init__(env, policy, num_eval_episodes, num_train_iterations, **kwargs)

    def run_episode(self):
        terminated = False
        episode_trajectory = []
        rewards = []
        observation, info = self.env.reset(seed=42)
        
        while not terminated:
            action = self.policy(observation, self.env.action_space, [1, 1], self.epsilon)

            observation, reward, terminated, truncated, info = self.env.step(action)
            observation = observation[[1, 3]]
            debug_print(f'observation: {observation}', args.verbose)
            # print('action: ', action)
            episode_trajectory.append(np.concatenate((observation, [action])))
            
            observation = Trainer.transform_data(observation).reshape(1, -1)
            
            debug_print(f'observation2: {observation}', args.verbose)
            future_qs = self.policy.evaluate_q(observation, [1, 1]).reshape(-1).detach().numpy()
            rewards.append(reward + self.gamma * np.max(future_qs))

        assert(len(episode_trajectory) == len(rewards))
        return episode_trajectory, rewards
    
def main():
    env = gym.make('CartPole-v1', render_mode='human')
    observation, info = env.reset(seed=42)

    # Options
    # cache: whether to use cache model or not
    # train: whether to train model or not
    # enable delayed network: whether to use delayed network commonly 
    #   use in Q-learning
    trainer_type = args.trainer_type
    cache_path = args.cached_path
    train_model = args.train_model
    verbose = args.verbose
    # print('env.observation_space.shape[0]: ', env.observation_space.shape[0])
    value_network = QNetwork(4, 1, 2)
    Trainer = QLearningTrainer if trainer_type == 'qlearn' else MonteCarloTrainer
    num_episodes = args.num_episodes 
    num_train_iterations = args.num_train_iterations
    num_train_loop = args.num_train_loop
    train_params = {
        'epsilon_decay_steps': num_episodes*num_train_loop,
        'sample_eval_episodes': 0.2,
        'log_level': 1,
        'swap_network_interval': num_episodes,
        'epsilon_start': 0.9,
        'epsilon_end': 0.0,
        'gamma': 0.9 # reward decay
    }
    if not cache_path:
        policy = Policy(value_network)
        trainer = Trainer(env, policy, num_episodes, num_train_iterations, **train_params)
        for i in range(num_train_loop):
            trainer.train()
        
        debug_print(policy.loss_history, args.verbose) 
        plt.plot(policy.loss_history)
        plt.title('loss history')
        plt.show()
    else:
        value_network.load_state_dict(torch.load(cache_path))
        policy = Policy(value_network)
        trainer = Trainer(env, policy, num_episodes, num_train_iterations,  **train_params)
        
        if train_model:
            for i in range(num_train_loop):
                trainer.train()
            
            plt.plot(policy.loss_history)
            plt.title('loss history')
            plt.show()
    
    observation, info = env.reset(seed=42)

    for _ in range(10000):
        observation = MonteCarloTrainer.transform_data(observation[[1, 3]].reshape(1, -1))
        
        action = policy(observation, env.action_space, [1, 1], 0)
        debug_print(f'action: {action}', args.verbose)
        observation, reward, terminated, truncated, info = env.step(action)

        #print('observation: ', observation)
        if terminated or truncated:
            observation, info = env.reset()
            print('game over!')
    env.close()
    
    if not cache_path:
        torch.save(value_network.state_dict(), cache_path)

if __name__ == '__main__':
    main()
