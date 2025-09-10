import gym
from gym.utils import seeding
import numpy as np
import random
import time

mp={}
maxn = 759375

## 环境涉及游戏的规则，敌人的策略与动作执行，我们的动作执行，当环境大体确定，最主要修改的部分是reward设计
## 多智能体学习也可参考一些，敌人也要考虑调整强度
def register_rc_env_2():
    gym.register(id='rc_env-v2', entry_point='rc_env_v2:rc_env_v2')

def int2string(i):
  return str(int(i))

def generate_time(time, std=0.5, noise_range=(-0.5, 0.5), min_time=0.1, max_time=6.5):
    """
    生成在一定时间范围内但具有更大随机性的时间。
    
    Args:
    time (float): 基准时间。
    std (float): 正态分布的标准差。
    noise_range (tuple): 均匀分布噪声的范围。
    min_time (float): 生成时间的最小值（默认0）。
    max_time (float): 生成时间的最大值（默认None，不限制）。
    
    Returns:
    float: 生成的随机时间。
    """
    noise = np.random.uniform(noise_range[0], noise_range[1])  # 均匀分布的噪声
    r_time = np.random.normal(time, std)
    r_time = noise + r_time
    
    # 边界检查
    r_time = max(min_time, r_time)
    if max_time is not None:
        r_time = min(max_time, r_time)
    
    return r_time

class rc_env_v2(gym.Env):
    def __init__(self):
        self.action_space= gym.spaces.Discrete(6) #动作空间，0，1，2，3，4为分别向1，2，3，4，5号通放球，5为放弃放球机会等待下一次出击
        self.obs_length = 5*3 + 5 + 4 # 根据你的state长度, 用于辅助定义observation空间
        self.observation_space= gym.spaces.Box(low=-np.inf,high=np.inf,shape=(self.obs_length,),dtype=np.float32) 
        self.stacks = np.zeros((5, 3), dtype=np.int8)   #5*3矩阵是这个初始均为0
        self.full_stacks = set()    #创造一个空集合 记录满的容器
        self.not_full_stacks = set(range(5))    #创造集合{0，1，2，3，4} 代表开始时空空的五个桶
        self.armspace = np.zeros((5,1),dtype = np.int8) # 5*1矩阵是手臂空间
        self.win_condition=3 #这是这个游戏的死规则，不会变化
        self.consecutive_wins = 0
        self.consecutive_losses = 0
        self.consecutive_ties = 0 #即使是人来打也很难连胜，其实这个奖励对Agent而言有一点苛刻了
        self.time_info = np.zeros((5,1),dtype=np.double) # 五个时间参数初始化为0了，4是辅助作用的，0123作为输入（核心要义一个，就是速度比）
        self.time_info[4] = time.time()
        self.time_info[0] = time.time() - self.time_info[4]
        self.time_info[2] = time.time() - self.time_info[4]
        # 推荐设置等于10，如果游戏过程有异常则再调整
        self.train_test_ratio = 5  ###训练速度在这里调节
        self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
        self.acs = 0
        self.oacs = 0
        self.now = "000000000000000" #作为biao2的引索

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]
    
    def reset(self):
        self.stacks = np.zeros((5, 3), dtype=np.int8)
        self.full_stacks = set()
        self.not_full_stacks = set(range(5))
        self.armspace = np.zeros((5,1),dtype = np.int8)
        self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]]) #返回值总和

        self.time_info = np.zeros((5,1),dtype=np.double)
        self.time_info[4] = time.time()
        self.time_info[0] = time.time() - self.time_info[4]
        self.time_info[2] = time.time() - self.time_info[4]
        #在训练函数使用reset()时，不要忘记LTSM的hidden_state的reset
        self.now = "000000000000000" #作为biao2的引索
        self.acs = 0
        self.oacs = 0
        return self.state
            
    def occupy_state(self):
        '''
        Returns:
            tuple: 包含三个值的元组，分别是本方占领的栈数量，对方占领的栈数量，以及未被占领的栈数量
        '''
        own_count = 0
        opponent_count = 0

        for i in range(5):
            status = self.occupy_stack(i)
            if status == 1:
                own_count += 1
            elif status == 2:
                opponent_count += 1
            else:
                pass

        return own_count, opponent_count

    
    def occupy_stack(self, stack_idx):
    #查看一个单独的栈的占领情况
    # 1表示被本方占领，2表示被对方占领，-1表示未被占领
        nums = 2
        if stack_idx in self.not_full_stacks:
            return -1
        # 最后一个数为1且栈中至少有两个1，说明被本方占领
        elif self.stacks[stack_idx][-1] == 1 and np.sum(self.stacks[stack_idx] == 1)>=nums:
            return 1
        # 最后一个数为2且栈中至少有两个2，说明被对方占领
        elif self.stacks[stack_idx][-1] == 2 and np.sum(self.stacks[stack_idx] == 2)>=nums:
            return 2
        else:
            return -1
        
    def select_bucket(self, action):
        idx = action
        done = False
        if action == 5:
            print('Ageng自主选择等待,Waiting for a while..')
            print()
            quittime = 1.5
            reward = -0.14
            info = {'time':quittime,
                    'idx':idx}
            print(f"armspace is {self.armspace[:5]}, with time is {self.time_info[:4]},")
            return self.state,reward,done,info
        else:
            if self.armspace[action] != 0:
                quittime = generate_time(1)
                print('i quiting for a while')
                print() 
                reward = -0.5
                info = {'time':quittime,
                        'idx':idx}
                print(f"armspace is {self.armspace[:5]}, with time is {self.time_info[:4]},")
                return self.state,reward,done,info
            else:
                select_time = 0
                self.acs = 1
                self.armspace[idx] = 1
                self.state = self.stacks.flatten()
                self.state = np.append(self.state,self.armspace[:5])
                self.state = np.append(self.state,self.time_info[:4])
                reward = 1
                info = {'time':select_time,
                        'idx':idx}
                print(f"armspace is {self.armspace[:5]}, with time is {self.time_info[:4]},")
                return self.state,reward,done,info
            
    def drop_fetch(self, idx):
        self.time_info[0] = time.time()
        total_sum = sum(self.time_info[:4])
        normalized_first_four = [x / total_sum for x in self.time_info[:4]]
        self.time_info[:4] = normalized_first_four
        stack_idx = idx
        done = False
        first_zero_idx = -1
        if self.acs == 1:
            self.acs = 0
            droptime = generate_time(0.5)
            zero_idx = np.where(self.stacks[stack_idx] == 0)[0]
            first_zero_idx = zero_idx[0] if len(zero_idx) > 0 else -1
            if first_zero_idx != -1:
                self.stacks[stack_idx][first_zero_idx] = 1
                if len(np.where(self.stacks[stack_idx] == 0)[0]) == 0:
                    self.full_stacks.add(stack_idx)
                    self.not_full_stacks.remove(stack_idx)
            elif first_zero_idx == -1:
                droptime = generate_time(1.2)
            self.armspace[stack_idx] = 0
            done = self.is_game_over()
            reward = self.calculate_reward(done, first_zero_idx)
            self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
            info = {'time': droptime}
            print("======================")
            for i in range(0, 15, 3):
                print(self.state[i:i + 3])
            print(f'\nwith the time is {self.time_info[:4]}')
            return self.state, reward, done, info
        else:
            print(f'\ni am not selecting, with the time is {self.time_info[:4]}')
            reward = self.calculate_reward(done, first_zero_idx)
            droptime = 0
            info = {'time': droptime}
            return self.state, reward, done, info
        
    def wsc_select_bucket(self):
        if len(self.not_full_stacks) != 0:
            flattened_state = self.stacks.flatten()
            flattened_state_replaced = np.where(flattened_state == 1,2, np.where(flattened_state == 2,1, flattened_state))
            self.now = ''.join([int2string(flattened_state_replaced[i])for i in range (0,15)])

            with open("biao2.txt",'r') as inputFile:
                for i in range(1,maxn+1):
                    line = inputFile.readline().strip().split()
                    aa,bb,cc = line[0] , int(line[1]) ,int(line[2])
                    mp[aa] = bb
            
            stp = mp[self.now]
            action = stp - 1
        else:
            action = 5
        if random.random() <= 0.1:
            print('\nopponent被削弱')
            action = random.randint(0,5)
        idx = action
        if action == 5:
            print('\nu quiting for a while')
            quittime = generate_time(2)
            print(f'\nquittime is {quittime},with the time is {self.time_info[:4]}')
            self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
            info = {'time':quittime,
                    'idx':idx}
            return info
        else:
            if self.armspace[action] != 0:
                if random.random() <= 0.3:
                    quittime = generate_time(2)
                    print('\nu quiting for a while')
                    print(f'\nquittime is {quittime},with the time is {self.time_info[:4]}')
                    self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]]) 
                    info = {'time':quittime,
                            'idx':idx}
                    return info
                else:
                    print('\nu ball missing..')
                    self.oacs = 2
                    misstime = generate_time(3)
                    print(f'\nmisstime is {misstime},with the time is {self.time_info[:4]}')
                    self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
                    info = {'time':misstime,'idx':idx}
                    return info
            else:
                select_time = generate_time(1.05)
                self.oacs = 1
                self.armspace[idx] = 2
                self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
                print(f'\nu selecting.., with the time is {self.time_info[:4]}')
                info = {'time':select_time,
                        'idx':idx}
                return info
            
    def wsc_drop_fetch(self, idx):
        self.time_info[2] = time.time()
        total_sum = sum(self.time_info[:4])
        normalized_first_four = [x / total_sum for x in self.time_info[:4]]
        self.time_info[:4] = normalized_first_four
        stack_idx = idx
        if self.oacs == 2:
            self.oacs = 0
            droptime = generate_time(0.08)
            first_zero_idx = -1
            self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
            info = {'time':droptime}
            print("======================")
            for i in range(0,15,3):
                print(self.state[i:i+3])
            print(f'\nwith the time is {self.time_info[:4]}')
            return info
        elif self.oacs == 1:
            self.oacs = 0
            droptime = generate_time(1.3)
            zero_idx = np.where(self.stacks[stack_idx] == 0)[0]
            first_zero_idx = zero_idx[0] if len(zero_idx) > 0 else -1
            if first_zero_idx != -1:
                self.stacks[stack_idx][first_zero_idx] = 2
                if len(np.where(self.stacks[stack_idx] == 0)[0]) == 0:
                    self.full_stacks.add(stack_idx)
                    self.not_full_stacks.remove(stack_idx)
            elif first_zero_idx ==-1:
                droptime = generate_time(3.85)
            self.armspace[stack_idx] = 0
            self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
            info = {'time':droptime}
            print("======================")
            for i in range(0,15,3):
                print(self.state[i:i+3])
            print(f'\nwith the time is {self.time_info[:4]}')
            return info # 这一步执行完之后必须有fetch_time的缓冲 
        else:
            droptime = 0
            info = {'time':droptime}
            print(f'\nu are not selecting,with the time is {self.time_info[:4]}')
            return info
    
    def is_game_over(self):
        if len(self.full_stacks) == 5:
            return True
        n1, n2 = self.occupy_state()
        if n1 >= self.win_condition:
            return True
        if n2 >= self.win_condition:
            return True
        return False

    
    def calculate_reward(self, done, first_zero_idx):
        """
        计算奖励分数。

        参数:
        done (bool): 游戏是否结束。
        first_zero_idx (int): 第一个零元素的索引。

        返回:
        float: 奖励分数。
        """
        reward = 0

        if done:
            # 获取各栈的占领情况
            print('\n结束.')
            n1, n2 = self.occupy_state()

            # 判断是否获胜
            if n1 >= self.win_condition:
                reward += 5 + self.consecutive_wins * 2
                self.consecutive_wins += 1
                self.consecutive_losses = 0
                self.consecutive_ties = 0
                print("\n大胜！")

                if n1 > 3:
                    print("大大胜!")
                    reward += 8

            # 判断是否失败
            elif n2 >= self.win_condition:
                reward -= 0.8 + self.consecutive_losses * (0.1)
                self.consecutive_losses += 1
                self.consecutive_wins = 0
                self.consecutive_ties = 0
                print("\n大败！")

            # 判断平局或小胜小败
            
            else:
                print("\n赛定平局..决策评测中")
                num1, num2 = self.count_top_balls()
                if num1 > 3:
                    print("\nlittle win!")
                    reward += 1
                elif num2 > 3:
                    print("\nlittle loss..")
                    reward -= 0.3
                else:
                    reward -= 0.2
                    print("\n真平局..")
                self.consecutive_ties += 1
                self.consecutive_losses = 0
                self.consecutive_wins = 0

            print(f'\n计数分数给予中..')
            sum1, sum2 = self.count_all_balls()
            if sum1 > sum2:
                reward += 0.85 * sum1
            else:
                reward += 0.15 * sum1
            

        else:
            # 游戏未结束，根据 first_zero_idx 计算奖励
            if first_zero_idx != -1:
                if first_zero_idx == 0:
                    reward += 0.3
                elif first_zero_idx == 1:
                    reward -= 0.04
                elif first_zero_idx == 2:
                    reward += 0.38
            else:
                reward -= 0.05

        print(f'the reward is {reward}')
        return reward

    def count_top_balls(self):
        '''
        统计玩家1和玩家2的栈顶球的数量。
        有时侯平局了通过顶球数量来告诉Agent我们要争取的策略。
        '''
        player1_top_count = 0
        player2_top_count = 0

        # 遍历每个栈
        for stack in self.stacks:
            if len(stack) > 0:
                # 检查栈顶的球属于哪一方
                if stack[-1] == 1:
                    player1_top_count += 1
                elif stack[-1] == 2:
                    player2_top_count += 1

        return player1_top_count, player2_top_count
    
    def count_all_balls(self):
        '''
        统计玩家1和玩家2的总球的数量。
        放的球越多越好。
        '''
        player1_all_count = 0
        player2_all_count = 0

        # 遍历每个栈
        for stack in self.stacks:
            # 遍历栈中的每个球
            for ball in stack:
                if ball == 1:
                    player1_all_count += 1
                elif ball == 2:
                    player2_all_count += 1

        return player1_all_count, player2_all_count
    
    def get_state(self):
        self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
        return self.state
    

