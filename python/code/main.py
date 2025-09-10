import gym
import torch
import numpy as np
import threading
from PPOv1 import PPO
import os
import matplotlib.pyplot as plt
from rc_env_v1 import *
import re

def extract_numbers(s):
    # 使用正则表达式找到所有的数字，包括小数
    numbers = re.findall(r'\d+\.\d+|\d+', s)
    # 将数字字符串转换为浮点数
    numbers = [float(num) for num in numbers]
    # 将列表转换为NumPy数组
    return np.array(numbers)

agent, env, num_simulations = None, None, None
def init():
  global agent, env, num_simulations
  register_rc_env_1()
  model_path = '/home/rc/Projects/yolov8/yolov8/python/code/models/'
  env = gym.make('rc_env-v1')
  state_dim = env.observation_space.shape[0]
  action_dim = env.action_space.n
  device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
  num_simulations = 50
  hidden_dim = 128
  rnn_hidden_dim = 128
  num_heads = 8
  num_layers = 4
  n_layers = 2
  agent = PPO(state_dim, hidden_dim, action_dim, 0, 0, 0, 0, 0, 0, device, rnn_hidden_dim, 0, num_heads, num_layers, n_layers)
  agent.actor.load_state_dict(torch.load(os.path.join(model_path, 'ppo_actor.pt'), map_location=device))
  agent.critic.load_state_dict(torch.load(os.path.join(model_path, 'ppo_critic.pt'), map_location=device))

def run(state):
  global agent, env, num_simulations
  if isinstance(state, str):
    state = extract_numbers(state)
  action = agent.take_action_mcts(state, env, num_simulations=num_simulations)
  return action
