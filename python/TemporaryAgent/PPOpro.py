import gym
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import os
import gym
from torch import nn
import datetime
import argparse
from torch.distributions.categorical import Categorical
from pathlib import Path
import threading

from rc_env_v2 import *
import utils_CAD
import utils_t
from SPY import *

import numpy as np

class PPOMemory:
    def __init__(self, capacity, batch_size):
        self.capacity = capacity
        self.batch_size = batch_size
        self.clear()

    def push(self, state, action, prob, reward, done):
        if len(self.states) >= self.capacity:
            self.states.pop(0)
            self.actions.pop(0)
            self.probs.pop(0)
            self.rewards.pop(0)
            self.dones.pop(0)
        self.states.append(state)
        self.actions.append(action)
        self.probs.append(prob)
        self.rewards.append(reward)
        self.dones.append(done)

    def sample(self):
        indices = np.arange(len(self.states))
        np.random.shuffle(indices)
        batch_step = np.arange(0, len(self.states), self.batch_size)
        batches = [indices[i:i + self.batch_size] for i in batch_step]
        return np.array(self.states), np.array(self.actions), np.array(self.probs), \
               np.array(self.rewards), np.array(self.dones), batches

    def clear(self):
        self.states = []
        self.actions = []
        self.probs = []
        self.rewards = []
        self.dones = []


class LSTMPolicyNet(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim, rnn_hidden_dim, n_layers, device):
        super(LSTMPolicyNet, self).__init__()
        self.device = device  # Store the device for later use
        self.fc1 = nn.Linear(state_dim, hidden_dim).to(device)  # Move the first fully connected layer to device
        # 取名是rnn, 本质是LSTM, 强调一下怕犯错误。
        self.rnn = nn.LSTM(hidden_dim, rnn_hidden_dim, num_layers=n_layers, batch_first=True).to(device)  # Move LSTM to device
        self.fc2 = nn.Linear(rnn_hidden_dim, action_dim).to(device)  # Move the second fully connected layer to device
        self.rnn_hidden_dim = rnn_hidden_dim
        self.n_layers = n_layers 

    # 之前犯过一个错误，主要是这里的
    def forward(self, x, hidden_state=None):
        x = x.to(self.device)  # Ensure that input x is on the correct device
        x = F.relu(self.fc1(x))
        x = x.view(len(x), 1, -1)
        if hidden_state is None:
            hidden_state = self.init_hidden(x.size(0))
        x, hidden_state = self.rnn(x, hidden_state)

        logits = self.fc2(x[:, -1, :])  
        logits = logits - torch.max(logits)  # Normalize logits before softmax to prevent overflow
        x = F.softmax(logits, dim=1)
        return x, hidden_state

    def init_hidden(self, batch_size):
        hidden_state = (
            torch.zeros(self.n_layers, batch_size, self.rnn_hidden_dim, device=self.device),
            torch.zeros(self.n_layers, batch_size, self.rnn_hidden_dim, device=self.device)
        )
        return hidden_state

    
class GRUValueNet(nn.Module):
    def __init__(self, state_dim, hidden_dim, gru_hidden_dim, device):
        super(GRUValueNet, self).__init__()
        self.device = device
        self.fc1 = nn.Linear(state_dim, hidden_dim).to(device)
        self.gru = nn.GRU(hidden_dim, gru_hidden_dim, batch_first=True).to(device)  # GRU layer
        self.fc_adjust = nn.Linear(gru_hidden_dim, hidden_dim).to(device)  # Adjust dimension to hidden_dim
        self.fc2 = nn.Linear(hidden_dim, 1).to(device)

    def forward(self, x):
        x = x.unsqueeze(0).to(self.device)  # Adapt input dimension for GRU and ensure it is on the correct device
        x = F.relu(self.fc1(x))  # Apply fc1 layer and adjust dimension
        x, _ = self.gru(x)  # Pass through GRU layer
        x = self.fc_adjust(x[:, -1, :])  # Take the output from the last GRU cell
        x = F.relu(x)  # Apply ReLU activation function
        return self.fc2(x)

class PPO:
    def __init__(self, state_dim, action_dim, hidden_dim, actor_lr, critic_lr,sd_epochs,
                lmbda, up_epochs, eps, gamma, device, rnn_hidden_dim, gru_hidden_dim, n_layers):
        self.actor = LSTMPolicyNet(state_dim, hidden_dim, action_dim, rnn_hidden_dim, n_layers, device).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr, weight_decay= 1e-4)
        self.actor_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.actor_optimizer, T_max = sd_epochs,
                                                              eta_min=0, last_epoch=-1)
        self.critic = GRUValueNet(state_dim, hidden_dim, gru_hidden_dim, device).to(device)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr, weight_decay= 1e-4)
        self.critic_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.critic_optimizer, T_max = sd_epochs,
                                                              eta_min=0, last_epoch=-1)
        self.lmbda = lmbda
        self.up_epochs = up_epochs
        self.eps = eps
        self.gamma = gamma
        self.device = device
        self.rnn_hidden_dim = rnn_hidden_dim
        self.gru_hidden_dim = gru_hidden_dim
        self.n_layers = n_layers
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.memory = PPOMemory(10000, 64)
        self.hidden_state = None

    def init_hidden(self):
        return (torch.zeros(self.actor.n_layers, 1, self.rnn_hidden_dim).to(self.device),
                torch.zeros(self.actor.n_layers, 1, self.rnn_hidden_dim).to(self.device))
    
    '''
    这个函数是写给test/match使用的，比赛过程每一步要没有错误
    这个函数以及SPY都得修改，主要原因是hidden_state是全局变量
    '''
    def take_action_spy(self, state):
        action = self.take_action(state)
        n_idx = self.is_stacks_acb(state)
        spy = SPY(action, n_idx, state, self.device)
        selected_action= spy.run()
        return selected_action
    
    ''''
    这个函数是写给训练用的，训练过程还是鼓励Agent多探索，不然奖励不变它老是以为自己表现得很好
    '''
    def is_stacks_acb(self, state):
        n_idx = []
        # 处理前15个元素，将它们分成5组，每组3个元素
        state_groups = [state[i:i+3] for i in range(0, 15, 3)]
        for group_idx, group in enumerate(state_groups):
            if all(item != 0 for item in group):
                n_idx.append(group_idx)
        
        for i in range(15, 20):
            if state[i] != 0:
                n_idx.append(i - 15)
        
        # 去除重复元素并排序
        n_idx = sorted(set(n_idx))
        
        return n_idx

    def take_action(self, state):
        n_idx = self.is_stacks_acb(state)
        if self.hidden_state is None:
            hidden_state = self.init_hidden()            
        else:
            hidden_state = self.hidden_state
            

        state = np.array([state])  # 先转成数组再转tensor更高效
        state = torch.tensor(state, dtype=torch.float).to(self.device)
        dist, new_hidden_state = self.actor(state, hidden_state)
        self.hidden_state = new_hidden_state

        if isinstance(dist, torch.Tensor):
            # 假设dist直接表示概率
            #print('\ndist is a tensor')
            action_probs = dist.cpu().detach().numpy()  # 确保先将其转换为numpy数组
            action_probs = action_probs[0]
            #print(f'raw 分布 是\n{action_probs}')

        for idx in n_idx:
            action_probs[idx] = 0

        # 检查前五个动作的概率和是否为零
        if action_probs[:5].sum() == 0:
            #print("情况紧急All action probabilities are zero. Choosing a default action.")
            default_action = -1

            if default_action == -1:
                state_groups = [state[0][i:i+3] for i in range(0, 15, 3)]
                for group_idx, group in enumerate(state_groups):
                    if any(item == 0 for item in group):
                        default_action = group_idx
                        break

            for i in range(15, 20):
                if state[0][i] == 2:
                    default_action = i - 15
                    break

            # 如果找不到满足条件的默认动作，随机选择一个动作作为最后手段
            if default_action == -1:
                default_action = np.random.choice(range(5))
            
            action = default_action
        else:
            action_probs /= action_probs.sum()  # 归一化概率
            print(f'\n抽取分布式{action_probs}')
            modified_dist = Categorical(torch.tensor(action_probs))
            action = modified_dist.sample()

        # 如果action是张量，则返回其item值，否则直接返回action
        if isinstance(action, torch.Tensor):
            return action.item()
        else:
            return action

    # 记得在训练中加入这个函数
    def reset_hidden_state(self):
        self.hidden_state = self.actor.init_hidden(1)
 
    def save_model(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        actor_checkpoint = os.path.join(path, 'ppo_actor.pt')
        critic_checkpoint = os.path.join(path, 'ppo_critic.pt')
        actor_optimizer_checkpoint = os.path.join(path, 'actor_optimizer.pt')
        critic_optimizer_checkpoint = os.path.join(path, 'critic_optimizer.pt')
        torch.save(self.actor.state_dict(), actor_checkpoint)
        torch.save(self.critic.state_dict(), critic_checkpoint)
        torch.save(self.actor_optimizer.state_dict(), actor_optimizer_checkpoint)
        torch.save(self.critic_optimizer.state_dict(), critic_optimizer_checkpoint)

    def load_model(self, path):
        actor_checkpoint = os.path.join(path, 'ppo_actor.pt')
        critic_checkpoint = os.path.join(path, 'ppo_critic.pt')
        actor_optimizer_checkpoint = os.path.join(path, 'actor_optimizer.pt')
        critic_optimizer_checkpoint = os.path.join(path, 'critic_optimizer.pt')
        self.actor.load_state_dict(torch.load(actor_checkpoint))
        self.critic.load_state_dict(torch.load(critic_checkpoint))
        self.actor_optimizer.load_state_dict(torch.load(actor_optimizer_checkpoint))
        self.critic_optimizer.load_state_dict(torch.load(critic_optimizer_checkpoint))

    def async_save_model(self, path):
        save_thread = threading.Thread(target=self.save_model, args=(path,))
        save_thread.start()

    

    # def update(self, transition_dict, epoch, save_path, save_frequency=10):
    #     states = torch.tensor(np.array(transition_dict['states']), dtype=torch.float).to(self.device)
    #     actions = torch.tensor(np.array(transition_dict['actions']), dtype=torch.long).view(-1, 1).to(self.device)
    #     rewards = torch.tensor(np.array(transition_dict['rewards']), dtype=torch.float).view(-1, 1).to(self.device)
    #     next_states = torch.tensor(np.array(transition_dict['next_states']), dtype=torch.float).to(self.device)
    #     dones = torch.tensor(np.array(transition_dict['dones']), dtype=torch.float).view(-1, 1).to(self.device)

    #     with torch.no_grad():
    #         td_target = rewards + self.gamma * self.critic(next_states) * (1 - dones)
    #         td_delta = td_target - self.critic(states)

    #     advantage = utils_CAD.compute_advantage(self.gamma, self.lmbda, td_delta.cpu()).to(self.device)
    #     train_hidden_state = self.actor.init_hidden(states.size(0))
    #     old_probs, _ = self.actor(states, train_hidden_state)
    #     old_log_probs = torch.log(old_probs.gather(1, actions) + 1e-10).detach()  # Avoid log(0)

    #     for _ in range(self.up_epochs):
    #         probs, _ = self.actor(states, train_hidden_state)
    #         log_probs = torch.log(probs.gather(1, actions) + 1e-10)  # Avoid log(0)
    #         ratio = torch.exp(log_probs - old_log_probs)
    #         surr1 = ratio * advantage
    #         surr2 = torch.clamp(ratio, 1 - self.eps, 1 + self.eps) * advantage
    #         actor_loss = -torch.min(surr1, surr2).mean()
    #         critic_loss = F.mse_loss(self.critic(states), td_target.detach())

    #         if torch.isnan(actor_loss) or torch.isnan(critic_loss):
    #             print("NaN detected. Loading previously saved model.")
    #             self.load_model(save_path)
    #             continue

    #         self.actor_optimizer.zero_grad()
    #         self.critic_optimizer.zero_grad()
    #         actor_loss.backward()
    #         critic_loss.backward()

    #         # Gradient clipping to prevent exploding gradients
    #         torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=0.6)
    #         torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)

    #         self.actor_optimizer.step()
    #         self.critic_optimizer.step()

    #     # Update learning rate scheduler at the end of the epoch
    #     self.actor_scheduler.step()
    #     self.critic_scheduler.step()

    #     # Save the model periodically
    #     if epoch % save_frequency == 0:
    #         self.async_save_model(save_path)

    #     return actor_loss.item(), critic_loss.item()
    
    def update(self, transition_dict, epoch, save_path, save_frequency=10):
        # 存储新的过渡
        transition_dict = transition_dict.get_data()
        for state, action, reward, next_state, done in zip(
            transition_dict['states'], transition_dict['actions'],
            transition_dict['rewards'], transition_dict['next_states'],
            transition_dict['dones']
        ):
            state_tensor = torch.tensor(state, dtype=torch.float).to(self.device)
            hidden_state = self.actor.init_hidden(1)  # 初始化hidden_state
            action_prob, _ = self.actor(state_tensor.unsqueeze(0).unsqueeze(1), hidden_state)  # 传递state和hidden_state
            action_prob = action_prob.detach().cpu().numpy()
            action_prob = action_prob[0]
            self.memory.push(state, action, action_prob[action], reward, done)

        if len(self.memory.states) < self.memory.batch_size:
            # 直接使用 transition_dict 进行更新
            print('数据不足！')
            states = torch.tensor(np.array(transition_dict['states']), dtype=torch.float).to(self.device)
            actions = torch.tensor(np.array(transition_dict['actions']), dtype=torch.long).view(-1, 1).to(self.device)
            rewards = torch.tensor(np.array(transition_dict['rewards']), dtype=torch.float).view(-1, 1).to(self.device)
            next_states = torch.tensor(np.array(transition_dict['next_states']), dtype=torch.float).to(self.device)
            dones = torch.tensor(np.array(transition_dict['dones']), dtype=torch.float).view(-1, 1).to(self.device)

            with torch.no_grad():
                td_target = rewards + self.gamma * self.critic(next_states) * (1 - dones)
                td_delta = td_target - self.critic(states)

            advantage = self.compute_advantage(td_delta)

            train_hidden_state = self.actor.init_hidden(states.size(0))
            old_probs, _ = self.actor(states.unsqueeze(1), train_hidden_state)  # 调整维度以适应LSTM
            old_log_probs = torch.log(old_probs.gather(1, actions) + 1e-10).detach()  # Avoid log(0)

            for _ in range(self.up_epochs):
                probs, _ = self.actor(states.unsqueeze(1), train_hidden_state)  # 调整维度以适应LSTM
                log_probs = torch.log(probs.gather(1, actions) + 1e-10)  # Avoid log(0)
                ratio = torch.exp(log_probs - old_log_probs)
                surr1 = ratio * advantage
                surr2 = torch.clamp(ratio, 1 - self.eps, 1 + self.eps) * advantage
                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = F.mse_loss(self.critic(states), td_target.detach())

                if torch.isnan(actor_loss) or torch.isnan(critic_loss):
                    print("NaN detected. Loading previously saved model.")
                    self.load_model(save_path)
                    continue

                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                actor_loss.backward(retain_graph=True)
                critic_loss.backward()

                # Gradient clipping to prevent exploding gradients
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=0.6)
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)

                self.actor_optimizer.step()
                self.critic_optimizer.step()

            # Update learning rate scheduler at the end of the epoch
            self.actor_scheduler.step()
            self.critic_scheduler.step()

            # Save the model periodically
            if epoch % save_frequency == 0:
                self.async_save_model(save_path)

            return actor_loss.item(), critic_loss.item()

        else:
            print('数据充足！')
            states, actions, old_probs, rewards, dones, batches = self.memory.sample()

            states = torch.tensor(states, dtype=torch.float).to(self.device)
            actions = torch.tensor(actions, dtype=torch.long).view(-1, 1).to(self.device)
            old_probs = torch.tensor(old_probs, dtype=torch.float).view(-1, 1).to(self.device)
            rewards = torch.tensor(rewards, dtype=torch.float).view(-1, 1).to(self.device)
            dones = torch.tensor(dones, dtype=torch.float).view(-1, 1).to(self.device)

            with torch.no_grad():
                td_target = rewards + self.gamma * self.critic(states) * (1 - dones)
                td_delta = td_target - self.critic(states)

            advantage = self.compute_advantage(td_delta)

            train_hidden_state = self.actor.init_hidden(states.size(0))
            for _ in range(self.up_epochs):
                for batch in batches:
                    batch_states = states[batch].unsqueeze(1)  # 确保维度 (batch_size, 1, input_size)
                    batch_actions = actions[batch]
                    batch_old_probs = old_probs[batch]
                    batch_advantage = advantage[batch]
                    batch_size = batch_states.size(0)
                    train_hidden_state = self.actor.init_hidden(batch_size)  # 每个batch初始化hidden_state
                    probs, _ = self.actor(batch_states, train_hidden_state)  # 调整维度以适应LSTM
                    batch_states = batch_states.squeeze(1)  # 移除维度使其成为 (batch_size, input_size)
                    new_probs = probs.gather(1, batch_actions)
                    log_probs = torch.log(new_probs + 1e-10)  # Avoid log(0)
                    ratio = torch.exp(log_probs - torch.log(batch_old_probs + 1e-10))
                    surr1 = ratio * batch_advantage
                    surr2 = torch.clamp(ratio, 1 - self.eps, 1 + self.eps) * batch_advantage
                    actor_loss = -torch.min(surr1, surr2).mean()
                    critic_loss = F.mse_loss(self.critic(batch_states), td_target[batch])

                    if torch.isnan(actor_loss) or torch.isnan(critic_loss):
                        print("NaN detected. Loading previously saved model.")
                        self.load_model(save_path)
                        continue

                    self.actor_optimizer.zero_grad()
                    self.critic_optimizer.zero_grad()
                    actor_loss.backward()
                    critic_loss.backward()

                    # Gradient clipping to prevent exploding gradients
                    torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=0.6)
                    torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)

                    self.actor_optimizer.step()
                    self.critic_optimizer.step()

            # Update learning rate scheduler at the end of the epoch
            self.actor_scheduler.step()
            self.critic_scheduler.step()

            # Save the model periodically
            if epoch % save_frequency == 0:
                self.async_save_model(save_path)

            return actor_loss.item(), critic_loss.item()

    def compute_advantage(self, td_delta):
        # 计算优势函数的具体实现，假设 utils_CAD.compute_advantage 返回优势值
        advantage = utils_CAD.compute_advantage(self.gamma, self.lmbda, td_delta.cpu())
        return advantage.to(self.device)


def parse_args():
    parser = argparse.ArgumentParser(description="hyper parameters")
    parser.add_argument('--env_name', default='rc_env', type=str, help="name of environment")
    return parser.parse_args()

def get_default_args(curr_path, curr_time, env_name):
    return {
        'result_path': f"{curr_path}/outputs/{env_name}/{curr_time}/results/",
        'model_path': f"{curr_path}/outputs/{env_name}/{curr_time}/models/",
    }

def get_hyperparameters():
    return {
        'actor_lr': 1e-3,
        'critic_lr': 1e-3,
        'lmbda': 0.95,
        'gamma': 0.98,
        'eps': 0.2,
        'up_epochs': 10,
        'sd_epochs': 25,
        'n_layers': 3,
        'hidden_dim': 128,
        'rnn_hidden_dim': 128,
        'gru_hidden_dim': 128,
        'device': torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"),
        #'device': torch.device("cuda:1") if torch.cuda.is_available() else torch.device("cpu"),
        'target_kl': 0.01,
        'num_episodes': 1200, # 10（这个值得在utils_t里修改）个epochs，每次一玩num_episodes/10次,每一个速度比下玩num_episodes次。
    }
       
if __name__ == "__main__":
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
    os.environ['TORCH_ALLOW_INPLACE'] = '1'

    curr_path = os.path.dirname(os.path.abspath(__file__))
    curr_time = datetime.datetime.now().strftime("%Y_%m_%d-%H_%M_%S")
    
    args = parse_args()
    default_args = get_default_args(curr_path, curr_time, args.env_name)
    hyperparams = get_hyperparameters()
    
    arg_dict = {**vars(args), **default_args, **hyperparams}
    print("算法参数字典:", arg_dict)
    
    print(f'The device we use is {hyperparams["device"]}.')
    
    register_rc_env_2()
    env_name = 'rc_env-v2'
    env = gym.make(env_name)
    env.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed(0)
    
    hyperparams['state_dim'] = env.observation_space.shape[0]
    hyperparams['action_dim'] = env.action_space.n
    
    agent = PPO(
        state_dim=hyperparams['state_dim'], 
        action_dim=hyperparams['action_dim'], 
        hidden_dim=hyperparams['hidden_dim'], 
        actor_lr=hyperparams['actor_lr'], 
        critic_lr=hyperparams['critic_lr'], 
        sd_epochs=hyperparams['sd_epochs'],
        lmbda=hyperparams['lmbda'], 
        up_epochs=hyperparams['up_epochs'], 
        eps=hyperparams['eps'], 
        gamma=hyperparams['gamma'], 
        device=hyperparams['device'], 
        rnn_hidden_dim=hyperparams['rnn_hidden_dim'], 
        gru_hidden_dim=hyperparams['gru_hidden_dim'],
        n_layers=hyperparams['n_layers'], 
            )
    
    return_list, reward_dict, actorloss_list, criticloss_list= utils_t.train_rc2024(env, agent, hyperparams['num_episodes'], path = arg_dict['model_path'], use_spy=True)

    agent.save_model(path=arg_dict['model_path'])

    os.makedirs("saved_plots", exist_ok=True)

    episodes_list = list(range(len(return_list)))

    plt.plot(episodes_list, return_list)
    plt.xlabel('Episodes')
    plt.ylabel('Returns')
    plt.title('PPO on {}'.format(args.env_name))
    plt.savefig("saved_plots/return_plot_{}.png".format(args.env_name))
    plt.close()

    mv_return = utils_CAD.moving_average(return_list, 9)
    if mv_return:
        plt.plot(episodes_list, mv_return)
        plt.xlabel('Episodes')
        plt.ylabel('Returns')
        plt.title('PPO on {}'.format(args.env_name))
        plt.savefig("saved_plots/mv_return_plot_{}.png".format(args.env_name))
        plt.close()

    mv_ac_loss = utils_CAD.moving_average(actorloss_list, 9)
    if mv_ac_loss:
        plt.plot(episodes_list, mv_ac_loss)
        plt.xlabel('Episodes')
        plt.ylabel('AC Loss')
        plt.title('AC Loss on {}'.format(args.env_name))
        plt.savefig("saved_plots/mv_ac_loss_plot_{}.png".format(args.env_name))
        plt.close()
    
    mv_cr_loss = utils_CAD.moving_average(criticloss_list, 9)
    if mv_cr_loss:
        plt.plot(episodes_list, mv_cr_loss)
        plt.xlabel('Episodes')
        plt.ylabel('CR Loss')
        plt.title('CR Loss on {}'.format(args.env_name))
        plt.savefig("saved_plots/mv_cr_loss_plot_{}.png".format(args.env_name))
        plt.close()