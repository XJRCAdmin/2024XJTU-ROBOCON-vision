import gym
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import os
from torch import nn
import datetime
import argparse
from torch.nn.utils import weight_norm
from torch.distributions.categorical import Categorical

import RL2
from RL1 import *
from RL2 import *
from rc_env_v1 import *
from MCTS import MCTS
from RL5 import *
import RL5

mp={}
maxn = 759375

class ValueNet(nn.Module):
    def __init__(self, state_dim, hidden_dim):
        super(ValueNet ,self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)
    
class E_ValueNet(nn.Module):
    def __init__(self, state_dim, hidden_dim, num_heads, num_layers):
        super(E_ValueNet, self).__init__()
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=state_dim, nhead=num_heads)
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=num_layers)
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.beta = nn.Parameter(torch.ones(1))  # Swish 参数
        self.fc2 = nn.Linear(hidden_dim, 1)
        self.fc_adjust = nn.Linear(24, hidden_dim)  # 假设 x 的当前维度为 24

    def forward(self, x):
        x = x.unsqueeze(0)  # 适应Transformer输入维度
        x_res = x  # 保存输入作为残差连接
        x = self.transformer_encoder(x)
        x = x.squeeze(0)
        x_res = x_res.squeeze(0).expand_as(x)
        x = x + x_res
        x = self.fc_adjust(x)
        x = F.relu(x)  # 使用 ReLU 激活函数
        return self.fc2(x)
    

class GEValueNet(nn.Module):
    def __init__(self, state_dim, hidden_dim, num_heads, num_layers, gru_hidden_dim):
        super(GEValueNet, self).__init__()
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=state_dim, nhead=num_heads)
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=num_layers)
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.gru = nn.GRU(hidden_dim, gru_hidden_dim, batch_first=True)  # GRU层
        self.fc_adjust = nn.Linear(gru_hidden_dim, hidden_dim)  # 调整维度到hidden_dim
        self.beta = nn.Parameter(torch.ones(1))  # Swish参数
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = x.unsqueeze(0)  # 适应Transformer输入维度
        x = self.transformer_encoder(x)
        x = x.squeeze(0)
        x = self.fc1(x)  # 应用fc1层调整维度
        x = x.unsqueeze(1)  # 调整形状以适配GRU层的输入
        x, _ = self.gru(x)  # 通过GRU层
        x = self.fc_adjust(x[:, -1, :])  # 取GRU的最后输出
        x = F.relu(x)  # 应用ReLU激活函数
        return self.fc2(x)

class RNNPolicyNet(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim, rnn_hidden_dim, n_layers, device):
        super(RNNPolicyNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.rnn = nn.LSTM(hidden_dim, rnn_hidden_dim, num_layers=n_layers, batch_first=True)
        self.fc2 = nn.Linear(rnn_hidden_dim, action_dim)
        self.rnn_hidden_dim = rnn_hidden_dim
        self.n_layers = n_layers 
        self.device = device

    def forward(self, x, hidden_state=None):
        x = F.relu(self.fc1(x))
        x = x.view(len(x), 1, -1)
        if hidden_state is None:
            hidden_state = self.init_hidden(x.size(0))
        x, hidden_state = self.rnn(x, hidden_state)

        logits = self.fc2(x[:, -1, :])  
        logits = logits - torch.max(logits) 
        x = F.softmax(logits, dim=1)
        return x, hidden_state

    def init_hidden(self, batch_size):
        # 初始化隐藏状态考虑层数
        hidden_state = (torch.zeros(self.n_layers, batch_size, self.rnn_hidden_dim).to(self.device),
                        torch.zeros(self.n_layers, batch_size, self.rnn_hidden_dim).to(self.device))
        return hidden_state
    
class TransformerRNNPolicyNet(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim, rnn_hidden_dim, n_layers, num_heads, num_layers, device):
        super(TransformerRNNPolicyNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.rnn = nn.LSTM(hidden_dim, rnn_hidden_dim, num_layers=n_layers, batch_first=True)
        self.transformer_encoder_layer = nn.TransformerEncoderLayer(d_model=rnn_hidden_dim, nhead=num_heads)
        self.transformer_encoder = nn.TransformerEncoder(self.transformer_encoder_layer, num_layers=num_layers)
        self.attention = nn.MultiheadAttention(rnn_hidden_dim, num_heads)
        self.fc2 = nn.Linear(rnn_hidden_dim, action_dim)
        self.rnn_hidden_dim = rnn_hidden_dim
        self.n_layers = n_layers
        self.device = device

    def forward(self, x, hidden_state=None):
        x = F.relu(self.fc1(x))
        x = x.view(len(x), 1, -1)
        if hidden_state is None:
            hidden_state = self.init_hidden(x.size(0))
        x, hidden_state = self.rnn(x, hidden_state)
        
        x_res = x
        x = self.transformer_encoder(x)
        x = x + x_res  # 残差连接
        
        x = x.transpose(0, 1)
        x, _ = self.attention(x, x, x)
        x = x.transpose(0, 1)

        x = F.relu(x)  # 使用 ReLU 激活函数
        logits = self.fc2(x[:, -1, :])
        x = F.softmax(logits, dim=1)
        return x, hidden_state

    def init_hidden(self, batch_size):
        hidden_state = (torch.zeros(self.n_layers, batch_size, self.rnn_hidden_dim).to(self.device),
                        torch.zeros(self.n_layers, batch_size, self.rnn_hidden_dim).to(self.device))
        return hidden_state


class PPO:
  def __init__(self, state_dim, hidden_dim, action_dim, actor_lr, critic_lr,
                 lmbda, epochs, eps, gamma, device, rnn_hidden_dim, entropy_coef, num_heads, num_layers, n_layers):
      #self.actor = RNNPolicyNet(
      #state_dim, hidden_dim, action_dim, rnn_hidden_dim=128, n_layers=2, device=device).to(device)
      self.actor = TransformerRNNPolicyNet(state_dim, hidden_dim, action_dim, rnn_hidden_dim, n_layers, num_heads, 
                                        num_layers, device=device).to(device)
      #n_layers属于LSTM
      #self.critic = ValueNet(state_dim, hidden_dim).to(device)
      self.critic = GEValueNet(state_dim, hidden_dim, num_heads, num_layers, gru_hidden_dim=rnn_hidden_dim).to(device)
      self.actor_optimizer = torch.optim.RMSprop(self.actor.parameters(), lr=actor_lr, weight_decay=2e-5) #weight_decay过大会使模型过度简化损失重要的学习特征，而过小可能不足以防止过拟合
      self.critic_optimizer = torch.optim.AdamW(self.critic.parameters(), lr=critic_lr, weight_decay=1e-5)
      self.actor_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.actor_optimizer, mode='max', factor=0.1, patience=3, verbose=False, 
                                                threshold=0.0001, threshold_mode='rel', cooldown=0, min_lr=1e-9, eps=1e-08)
      self.critic_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.critic_optimizer, mode='max', factor=0.1, patience=3, verbose=False, 
                                                threshold=0.0001, threshold_mode='rel', cooldown=0, min_lr=1e-9, eps=1e-08)
      self.gamma = gamma
      self.lmbda = lmbda
      self.epochs = epochs  # 一条序列的数据用来训练轮数
      self.eps = eps  # PPO中截断范围的参数
      self.device = device
      self.rnn_hidden_dim = rnn_hidden_dim
      self.hidden_dim = rnn_hidden_dim #添加 RNN 
      self.hidden_state = None
      self.entropy_coef = entropy_coef

  def init_hidden(self):
    return (torch.zeros(self.actor.n_layers, 1, self.rnn_hidden_dim).to(self.device),
            torch.zeros(self.actor.n_layers, 1, self.rnn_hidden_dim).to(self.device))
    
  def is_stacks_full(self, state):
      stacks_full_idx = []
    
        # 将状态分为5组
      
      state_groups = [state[i:i+3] for i in range(0, 15, 3)]

      #else:
          #print("State content:",state)
    
      for group_idx, group in enumerate(state_groups):
          if all(item != 0 for item in group):
            stacks_full_idx.append(group_idx)
    
      return stacks_full_idx
  
  def take_action_mcts(self, state, env, num_simulations):
    mcts = MCTS(self.actor, self.critic, state, self.hidden_state, self.device, env, num_simulations=num_simulations)
    selected_action, updated_hidden_state = mcts.run()

    # 更新 agent 的 hidden_state
    self.hidden_state = updated_hidden_state

    return selected_action
  
  def take_action(self, state):
    stacks_full_idx = self.is_stacks_full(state)

    state = np.array([state])  # 先转成数组再转tensor更高效
    state = torch.tensor(state, dtype=torch.float).to(self.device)
    dist = self.actor(state)
    if isinstance(dist, tuple):
        dist = dist[0]  # 假设分布对象是元组中的第一个元素
    
    if isinstance(dist, torch.Tensor):
        # 假设dist直接表示概率
        action_probs = dist.cpu().detach().numpy()  # 确保先将其转换为numpy数组

    # 将stacks_full_idx中的动作概率设置为0
    for idx in stacks_full_idx:
        action_probs[idx] = 0

    # 重新归一化概率
    action_probs /= action_probs.sum()

    # 创建一个带有修改后概率的Categorical分布
    modified_dist = Categorical(torch.tensor(action_probs))

    action = modified_dist.sample()

    return action.item()
  

  def update(self, transition_dict):
        states = torch.tensor(transition_dict['states'],
                              dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions']).view(-1, 1).to(
            self.device)
        rewards = torch.tensor(transition_dict['rewards'],
                               dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(transition_dict['next_states'],
                                   dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'],
                             dtype=torch.float).view(-1, 1).to(self.device)
        td_target = rewards + self.gamma * self.critic(next_states) * (1 -
                                                                       dones)
        td_delta = td_target - self.critic(states)
        advantage = RL2.compute_advantage(self.gamma, self.lmbda,
                                               td_delta.cpu()).to(self.device)
        # breakpoint()
        train_hidden_state = self.actor.init_hidden(states.size(0))
        old_probs, _ = self.actor(states, train_hidden_state)
        old_log_probs = torch.log(old_probs.gather(1,
                                                   actions)).detach()

        for _ in range(self.epochs):
            probs, _ = self.actor(states, train_hidden_state)
            dist = torch.distributions.Categorical(probs)
            log_probs = torch.log(probs.gather(1, actions))
            entropy_loss = dist.entropy().mean()  # 计算熵损失
            ratio = torch.exp(log_probs - old_log_probs)
            surr1 = ratio * advantage
            surr2 = torch.clamp(ratio, 1 - self.eps,
                                1 + self.eps) * advantage  # 截断
            actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy_loss
            critic_loss = torch.mean(
                F.mse_loss(self.critic(states), td_target.detach()))
            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            actor_loss.backward()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=0.5)
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=0.5)
            self.actor_optimizer.step()
            self.critic_optimizer.step()

  def save_model(self, path):
    Path(path).mkdir(parents=True, exist_ok=True)
    actor_checkpoint = os.path.join(path, 'ppo_actor.pt')
    critic_checkpoint = os.path.join(path, 'ppo_critic.pt')
    torch.save(self.actor.state_dict(), actor_checkpoint)
    torch.save(self.critic.state_dict(), critic_checkpoint)


if __name__ == '__main__':
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
    curr_path = os.path.dirname(os.path.abspath(__file__))
    curr_time = datetime.datetime.now().strftime("%Y_%m_%d-%H_%M_%S")
    parser = argparse.ArgumentParser(description="hyper parameters")
    parser.add_argument('--env_name', default='rc_env', type=str, help="name of environment")
    args = parser.parse_args()
    default_args = {'result_path': f"{curr_path}/outputs/{args.env_name}/{curr_time}/results/",
                    'model_path': f"{curr_path}/outputs/{args.env_name}/{curr_time}/models/",
                    }
    arg_dict = {**vars(args), **default_args}
    print("算法参数字典:", arg_dict)
    actor_lr = 8e-4
    critic_lr = 1e-4
    num_episodes = 400
    hidden_dim = 128
    gamma = 0.98
    lmbda = 0.94
    epochs = 10
    eps = 0.2
    device = torch.device("cuda:3") if torch.cuda.is_available() else torch.device(
      "cpu")
    rnn_hidden_dim = 128
    entropy_coef = 0.01
    num_heads = 8
    num_layers = 4
    n_layers = 2

    register_rc_env_1()
    env_name='rc_env-v1'
    env = gym.make(env_name)
    env.seed(0)
    torch.manual_seed(0)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    model_path = 'c:/Users/twilight vesper/Desktop/败率为0的Agent-v0/models/'
    agent = PPO(state_dim, hidden_dim, action_dim, actor_lr, critic_lr, lmbda,
            epochs, eps, gamma, device, rnn_hidden_dim, entropy_coef, num_heads, num_layers, n_layers)
    agent_clone = PPO(state_dim, hidden_dim, action_dim, 0, 0, 0, 0, 0, 0, device, rnn_hidden_dim, 0, num_heads, num_layers, n_layers)
    agent_clone.actor.load_state_dict(torch.load(os.path.join(model_path, 'ppo_actor.pt'), map_location=device))
    agent_clone.critic.load_state_dict(torch.load(os.path.join(model_path, 'ppo_critic.pt'), map_location=device))
    
    return_list = RL5.train_rc2024(env, agent, num_episodes, use_mcts=True)
    # return_list = RL5.train_rc2025(env, agent, agent_clone, num_episodes, use_mcts=True)
    agent.save_model(path=arg_dict['model_path'])
    os.makedirs("saved_plots", exist_ok=True)
    episodes_list = list(range(len(return_list)))
    plt.plot(episodes_list, return_list)
    plt.xlabel('Episodes')
    plt.ylabel('Returns')
    plt.title('PPO on {}'.format(env_name))
    plt.savefig("saved_plots/return_plot_{}.png".format(env_name))
    plt.close()

    mv_return = RL2.moving_average(return_list, 9)
    plt.plot(episodes_list, mv_return)
    plt.xlabel('Episodes')
    plt.ylabel('Returns')
    plt.title('PPO on {}'.format(env_name))
    plt.savefig("saved_plots/mv_return_plot_{}.png".format(env_name))
    plt.close()