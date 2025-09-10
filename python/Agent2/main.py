import gym
import torch
import numpy as np
from PPOpro import PPO
import os
from rc_env_v2 import *
import re

def extract_numbers(s):
    # 使用正则表达式找到所有的数字，包括小数
    numbers = re.findall(r'\d+\.\d+|\d+', s)
    # 将数字字符串转换为浮点数
    numbers = [float(num) for num in numbers]
    # 将列表转换为NumPy数组
    return np.array(numbers)

def x0():
    register_rc_env_2()
    model_path = f'/home/rc/Projects/yolov8/yolov8/python/Agent2/models/'
    env = gym.make('rc_env-v2')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    hidden_dim = 128
    agent = PPO(state_dim, action_dim, hidden_dim, 0, 0, 0,
                0, 0, 0, 0, device)
    agent.actor.load_state_dict(torch.load(os.path.join(model_path, 'ppo_actor.pt'), map_location=device))
    agent.critic.load_state_dict(torch.load(os.path.join(model_path, 'ppo_critic.pt'), map_location=device))
    return agent

def x1(state):
  if isinstance(state, str):
    state = extract_numbers(state)
  agent = x0()
  action = agent.take_action_spy(state)
  return action