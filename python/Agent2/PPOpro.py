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
from pathlib import Path
import threading
from rc_env_v2 import *
import utils_CAD
import utils_t
from SPY import *
import numpy as np

class PolicyNet(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim, device, use_tanh=True, use_orthogonal_init= False):
        super(PolicyNet, self).__init__()
        self.device = device
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        self.activate_func = nn.Tanh() if use_tanh else nn.ReLU()

        if use_orthogonal_init:
            print("------use_orthogonal_init------")
            self.orthogonal_init(self.fc1)
            self.orthogonal_init(self.fc2)
            self.orthogonal_init(self.fc3, gain=0.01)
        
        self.to(device)

    def forward(self, x):
        x = x.to(self.device)
        x = self.activate_func(self.fc1(x))
        x = self.activate_func(self.fc2(x))
        return F.softmax(self.fc3(x), dim=1)
    
    def orthogonal_init(self, layer, gain = 1.0):
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.constant_(layer.bias, 0)

class CriticNet(nn.Module):
    def __init__(self, state_dim, hidden_dim, device, use_tanh=True, use_orthogonal_init=False):
        super(CriticNet, self).__init__()
        self.device = device
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        self.activate_func = nn.Tanh() if use_tanh else nn.ReLU()

        if use_orthogonal_init:
            print("------use_orthogonal_init------")
            self.orthogonal_init(self.fc1)
            self.orthogonal_init(self.fc2)
            self.orthogonal_init(self.fc3)

        self.to(device)

    def forward(self, s):
        s = s.to(self.device)
        s = self.activate_func(self.fc1(s))
        s = self.activate_func(self.fc2(s))
        v_s = self.fc3(s)
        return v_s
    
    def orthogonal_init(self, layer, gain = 1.0):
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.constant_(layer.bias, 0)
    


class PPO:
    def __init__(self, state_dim, action_dim, hidden_dim, actor_lr, critic_lr,sd_epochs,
                lmbda, up_epochs, eps, gamma, device):
        self.actor = PolicyNet(8, hidden_dim, action_dim, device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr, eps= 1e-5, amsgrad= True)
        self.actor_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.actor_optimizer, T_max = sd_epochs,
                                                              eta_min=1e-6, last_epoch=-1)
        self.critic = CriticNet(8, hidden_dim, device)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr, weight_decay= 1e-4, eps= 1e-5, amsgrad= True)
        self.critic_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.critic_optimizer, T_max = sd_epochs,
                                                              eta_min=1e-6, last_epoch=-1)
        self.lmbda = lmbda
        self.up_epochs = up_epochs
        self.eps = eps
        self.gamma = gamma
        self.device = device
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_state = None

    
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


    def compute_state(self, input_array):
        # 解析输入数组
        stacks = input_array[:15].reshape((5, 3))  # 前15个元素转换为5x3的矩阵
        armspace = input_array[15:20]  # 5个手臂空间状态
        time_info = input_array[20:24]  # time_info的四个值

        # 初始化状态向量
        state = np.zeros(8, dtype=np.float32)  # 更新：增加两个元素

        # 计算栈的状态贡献
        for i in range(5):
            stack = stacks[i]
            if np.array_equal(stack, [1, 2, 0]) or np.array_equal(stack, [2, 1, 0]):
                state[i] = 3
            elif np.array_equal(stack, [2, 2, 0]):
                state[i] = 2.5
            elif np.array_equal(stack, [0, 0, 0]) or np.array_equal(stack, [1, 1, 0]):
                state[i] = 2
            elif np.array_equal(stack, [1, 0, 0]):
                state[i] = 1
            elif not np.any(stack == 0):
                state[i] = -2
            elif np.array_equal(stack, [2, 0, 0]):
                state[i] = -1
            else:
                state[i] = 0  # 未定义的情况赋值为0

        # 手臂空间非0项对应的栈统一赋值为 -1
        for i in range(5):
            if armspace[i] != 0:
                state[i] = -1

        # 计算时间信息的贡献
        state[5] = 2 * (time_info[0] - time_info[1]) / (time_info[2] - time_info[3] + 1e-7 + time_info[0] - time_info[1])  # 防止除以零

        # 计算栈的占领情况
        our_count = 0
        their_count = 0
        for stack in stacks:
            top_ball = stack[2]  # 获取顶端的球
            if (np.count_nonzero(stack == top_ball) >= 2) and top_ball != 0:
                if top_ball == 1:
                    our_count += 1
                elif top_ball == 2:
                    their_count += 1
        
        state[6] = our_count
        state[7] = their_count

        return state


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
        tstate = self.compute_state(state)
        tstate = np.array([tstate])  # 先转成数组再转tensor更高效
        tstate = torch.tensor(tstate, dtype=torch.float).to(self.device)
        #print(f'tstate is {tstate}')
        dist = self.actor(tstate)
        state = np.array([state])
        state = torch.tensor(state, dtype=torch.float).to(self.device)

        if isinstance(dist, torch.Tensor):
            action_probs = dist.cpu().detach().numpy()
            action_probs = action_probs[0]

        # 记录需要归零的动作概率总和
        zero_prob_sum = np.sum(action_probs[n_idx])
        count = 1
        # 将需要归零的动作概率设置为0
        for idx in n_idx:
            action_probs[idx] = 0
            count += 0.31415

        # 可以参与重新分配的动作的索引
        redistribute_idxs = [i for i in range(5) if i not in n_idx and action_probs[i] > 0]

        # 每个可以重新分配的动作增加的概率
        if len(redistribute_idxs) > 0:
            add_prob = zero_prob_sum / len(redistribute_idxs)
            for idx in redistribute_idxs:
                action_probs[idx] += add_prob

        for i in range(5):
            action_probs[i] = action_probs[i] / count

        # 检查前五个动作的概率和是否为零
        if action_probs[:5].sum() == 0:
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

            if default_action == -1:
                default_action = np.random.choice(range(5))
            
            action = default_action
        else:
            action_probs /= action_probs.sum()  # 归一化概率
            #print(f'\n抽取分布式{action_probs}')
            action = np.argmax(action_probs)

        if isinstance(action, torch.Tensor):
            return action.item()
        else:
            return action


 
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


    def compute_states_batch(self, input_batch):
        # 确保输入批次是二维的
        if input_batch.dim() == 1:
            input_batch = input_batch.unsqueeze(0)  # 如果是一维，添加一个批处理维度

        # 解析输入数组
        stacks = input_batch[:, :15].reshape(-1, 5, 3).to(self.device)  # 确保在相同设备上
        armspace = input_batch[:, 15:20].to(self.device)  # 确保在相同设备上
        time_info = input_batch[:, 20:24].to(self.device)  # 确保在相同设备上

        # 初始化状态向量批次
        state_batch = torch.zeros(input_batch.shape[0], 8, dtype=torch.float32).to(self.device)

        # 计算每个样本的状态
        for i in range(5):
            stack = stacks[:, i, :]
            state_value = torch.zeros(input_batch.shape[0], dtype=torch.float32).to(self.device)

            # 根据条件更新状态值
            state_value[torch.all(stack == torch.tensor([1, 2, 0], device=self.device), dim=1) | 
                        torch.all(stack == torch.tensor([2, 1, 0], device=self.device), dim=1)] = 3
            state_value[torch.all(stack == torch.tensor([2, 2, 0], device=self.device), dim=1)] = 2.5
            state_value[torch.all(stack == torch.tensor([0, 0, 0], device=self.device), dim=1) | 
                        torch.all(stack == torch.tensor([1, 1, 0], device=self.device), dim=1)] = 2
            state_value[torch.all(stack == torch.tensor([1, 0, 0], device=self.device), dim=1)] = 1
            state_value[torch.sum(stack == 0, dim=1) == 0] = -2
            state_value[torch.all(stack == torch.tensor([2, 0, 0], device=self.device), dim=1)] = -1

            # 如果手臂空间非0项，对应的栈状态统一赋值为-1
            state_value[armspace[:, i] != 0] = -1

            state_batch[:, i] = state_value

        # 计算时间信息的贡献
        state_batch[:, 5] = 2 * (time_info[:, 0] - time_info[:, 1]) / \
                            (time_info[:, 2] - time_info[:, 3] + 1e-7 + time_info[:, 0] - time_info[:, 1])  # 防止除以零

        # 计算栈的占领情况
        our_count = torch.zeros(input_batch.shape[0], dtype=torch.float32).to(self.device)
        their_count = torch.zeros(input_batch.shape[0], dtype=torch.float32).to(self.device)
        for i in range(5):
            stack = stacks[:, i, :]
            our_count += torch.logical_and(torch.count_nonzero(stack == 1, dim=1) >= 2, stack[:, 2] == 1).float()
            their_count += torch.logical_and(torch.count_nonzero(stack == 2, dim=1) >= 2, stack[:, 2] == 2).float()

        state_batch[:, 6] = our_count
        state_batch[:, 7] = their_count

        return state_batch
        
    def update(self, transition_dict, epoch, save_path, save_frequency=10):
        transition_dict = transition_dict.get_data()
        states = torch.tensor(np.array(transition_dict['states']), dtype=torch.float).to(self.device)
        actions = torch.tensor(np.array(transition_dict['actions']), dtype=torch.long).view(-1, 1).to(self.device)
        rewards = torch.tensor(np.array(transition_dict['rewards']), dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(np.array(transition_dict['next_states']), dtype=torch.float).to(self.device)
        dones = torch.tensor(np.array(transition_dict['dones']), dtype=torch.float).view(-1, 1).to(self.device)
        states = self.compute_states_batch(states)
        next_states = self.compute_states_batch(next_states)

        with torch.no_grad():
            td_target = rewards + self.gamma * self.critic(next_states) * (1 - dones)
            td_delta = td_target - self.critic(states)

        advantage = self.compute_advantage(td_delta)
        old_probs = self.actor(states)
        old_log_probs = torch.log(old_probs.gather(1, actions) + 1e-10).detach()  # Avoid log(0)

        for _ in range(self.up_epochs):
            probs = self.actor(states)  # 调整维度以适应LSTM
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
            actor_loss.backward()
            critic_loss.backward()
            if actor_loss.item() < 0:
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=0.5)
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=0.5)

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
        'critic_lr': 1e-2,
        'lmbda': 0.95,
        'gamma': 0.98,
        'eps': 0.2,
        'up_epochs': 10,
        'sd_epochs': 60,
        'hidden_dim': 128,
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