from tqdm import tqdm
import numpy as np
import torch
import collections
import random 

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity) 

    def add(self, state, action, reward, next_state, done): 
        self.buffer.append((state, action, reward, next_state, done)) 

    def sample(self, batch_size): 
        transitions = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*transitions)
        return np.array(state), action, reward, np.array(next_state), done 

    def size(self): 
        return len(self.buffer)

# def moving_average(a, window_size):
#     cumulative_sum = np.cumsum(np.insert(a, 0, 0)) 
#     middle = (cumulative_sum[window_size:] - cumulative_sum[:-window_size]) / window_size
#     r = np.arange(1, window_size-1, 2)
#     begin = np.cumsum(a[:window_size-1])[::2] / r
#     end = (np.cumsum(a[:-window_size:-1])[::2] / r)[::-1]
#     return np.concatenate((begin, middle, end))

def moving_average(data, window_size):
    if len(data) < window_size:
        print("Data length must be greater than or equal to window size.")
        return []
    cumsum, moving_aves = [0], []
    for i, x in enumerate(data, 1):
        cumsum.append(cumsum[i-1] + x)
        if i >= window_size:
            moving_ave = (cumsum[i] - cumsum[i-window_size]) / window_size
            moving_aves.append(moving_ave)
    return [None] * (window_size - 1) + moving_aves

def train_on_policy_agent(env, agent, num_episodes):
    return_list = []
    for i in range(10):
        with tqdm(total=int(num_episodes/10), desc='Iteration %d' % i) as pbar:
            for i_episode in range(int(num_episodes/10)):
                episode_return = 0
                transition_dict = {'states': [], 'actions': [], 'next_states': [], 'rewards': [], 'dones': []}
                state = env.reset()
                done = False
                flag=0
                while not done:
                    '''
                    if flag==0:
                        state=list(state)
                        state=state[0]
                        flag=1
                    '''
                    action = agent.take_action(state)
                    next_state, reward, done, _ = env.step(action)
                    transition_dict['states'].append(state)
                    transition_dict['actions'].append(action)
                    transition_dict['next_states'].append(next_state)
                    transition_dict['rewards'].append(reward)
                    transition_dict['dones'].append(done)
                    state = next_state
                    episode_return += reward
                return_list.append(episode_return)
                agent.update(transition_dict)
                if (i_episode+1) % 10 == 0:
                    pbar.set_postfix({'episode': '%d' % (num_episodes/10 * i + i_episode+1), 'return': '%.3f' % np.mean(return_list[-10:])})
                pbar.update(1)
    return return_list

def train_off_policy_agent(env, agent, num_episodes, replay_buffer, minimal_size, batch_size):
    return_list = []
    for i in range(10):
        with tqdm(total=int(num_episodes/10), desc='Iteration %d' % i) as pbar:
            for i_episode in range(int(num_episodes/10)):
                episode_return = 0
                state = env.reset()
                done = False
                flag=0
                while not done:                    
                    if flag==0:
                        state=list(state)
                        state=state[0]
                        print("eiheihei!")
                        flag=1
                        #state=list(state)
                        #state=state[0]
                        #print(state)
                    #if episode_return==0:
                        #state=list(state)
                        #state=state[0]
                    action = agent.take_action(state)
                    next_state, reward, done, _,_ = env.step(action)
                    replay_buffer.add(state, action, reward, next_state, done)
                    state = next_state
                    episode_return += reward
                    if replay_buffer.size() > minimal_size:
                        b_s, b_a, b_r, b_ns, b_d = replay_buffer.sample(batch_size)
                        transition_dict = {'states': b_s, 'actions': b_a, 'next_states': b_ns, 'rewards': b_r, 'dones': b_d}
                        agent.update(transition_dict)
                return_list.append(episode_return)
                if (i_episode+1) % 10 == 0:
                    pbar.set_postfix({'episode': '%d' % (num_episodes/10 * i + i_episode+1), 'return': '%.3f' % np.mean(return_list[-10:])})
                pbar.update(1)
    return return_list


def compute_advantage(gamma, lmbda, td_delta):
    td_delta1 = td_delta.detach().numpy()
    td_delta = td_delta1
    advantage_list = []
    advantage = 0.0
    for delta in td_delta[::-1]:
        advantage = gamma * lmbda * advantage + delta
        advantage_list.append(advantage)
    advantage_list.reverse()
    return torch.tensor(advantage_list, dtype=torch.float)

def is_stacks_full(state):
    stacks_full_idx = []   
    state_groups = [state[i:i+3] for i in range(0, 15, 3)]
    for group_idx, group in enumerate(state_groups):
        if all(item != 0 for item in group):
            stacks_full_idx.append(group_idx)
    return stacks_full_idx



                