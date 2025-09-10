import gym
from gym.utils import seeding
import numpy as np
import random
import time


mp={}
maxn = 759375


class rc_env_v1(gym.Env):
  #初始化一些数据
  def __init__(self):
    self.action_space= gym.spaces.Discrete(6) #动作空间，0，1，2，3，4为分别向1，2，3，4，5号通放球，5为放弃放球机会等待下一次出击
    self.obs_length = 5*3 + 5 + 4 # 根据你的state长度
    self.observation_space= gym.spaces.Box(low=-np.inf,high=np.inf,shape=(self.obs_length,),dtype=np.float32) #观测空间是 3*5的矩阵

    self.stacks = np.zeros((5, 3), dtype=np.int8)   #5*3矩阵是这个初始均为0
    self.full_stacks = set() #创造一个空集合 记录满的容器
    self.not_full_stacks = set(range(5)) #创造集合{0，1，2，3，4} 代表开始时空空的五个桶

    self.armspace = np.zeros((5,1),dtype = np.int8)
    
    self.win_condition=3

    self.consecutive_wins = 0
    self.consecutive_losses = 0
    self.consecutive_ties = 0

    ##时间参数（读不懂但是可以用）
    self.time_info = np.zeros((5,1),dtype=np.double)
    self.time_info[4] = time.time()
    self.time_info[0] = time.time() - self.time_info[4]
    self.time_info[1] = 0
    self.time_info[2] = time.time() - self.time_info[4]
    self.time_info[3] = 0

    ##奇怪得比例还是设成10比较好
    self.train_test_ratio = 4  ###训练速度在这里调节

    self.now = "000000000000000"
    self.zero = "000000000000000"

    self.state = None

    #开始考虑时间问题

  #创建种子，走个流程
  def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]  
  

  #更新环境
  def reset(self):
      self.stacks = np.zeros((5, 3), dtype=np.float32)
      self.full_stacks = set()
      self.not_full_stacks = set(range(5))
      self.armspace = np.zeros((5,1), dtype= np.float32)


      self.time_info = np.zeros((5,1),dtype=np.float32)
      self.time_info[4] = time.time()
      self.time_info[0] = time.time() - self.time_info[4]
      self.time_info[2] = time.time() - self.time_info[4]
      #state是一个值得考虑的东西 这里的参数是依然可以更新的 
      #self.hidden_state = self.agent.init_hidden()
      self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
      return self.state

#游戏基本的规则，暂时没有改进空间
#============================================================================================================
  def is_game_over(self):
        # 双方把所有栈都填满了，游戏结束
      if len(self.full_stacks) == 5:
            return True
        # 有三个栈满了，进一步判断是否有一方占林了三个栈
      elif np.sum(np.array(self.occupy_all_stacks()) == 1) >= self.win_condition:
            return True
      elif np.sum(np.array(self.occupy_all_stacks()) == 2) >= self.win_condition:
            return True
      else:
            return False
#====================================================================================================================


  def is_stack_top(self,stack_idx,player_id):
      if stack_idx in self.full_stacks:
        if self.stacks[stack_idx][-1] == player_id:
          return 1
        else:
          return 0
      else:
          return 0
      
          
  #我们的攻击模拟完之后，full/unfull stacks的状态会更新
  def calculate_reward(self, done, stack_idx,first_zero_idx):
      reward = 0
      flag = 0
#=======结果奖励=======公布比赛结果========计算比赛奖励===========一局只算一次=======================================
      if done:
        if np.sum(np.array(self.occupy_all_stacks()) == 1) >= self.win_condition:
            print("ok")
            reward += 0.14 + self.consecutive_wins *0.01 +reward
            self.consecutive_wins = 1+self.consecutive_wins
            self.consecutive_losses = 0
            self.consecutive_ties = 0
            flag =1
            print()
            print('大胜！')
            num1 , num2 = self.count_top_balls()
            if num1 > 3:
                print('大大胜!')
                reward += 0.18
        elif np.sum(np.array(self.occupy_all_stacks()) == 2) >= self.win_condition:
            print("ok")
            reward = -0.14 -self.consecutive_losses *(7e-4)+reward
            self.consecutive_losses = 1+self.consecutive_losses
            self.consecutive_wins = 0
            self.consecutive_ties = 0
            flag =-1
            print()
            print('大败！')
        else:
            num1 , num2 = self.count_top_balls()
            if num1 > 3:
                print()
                print('little win!')
                reward += 0.04
            elif num2 > 3:
                print()
                print('little loss..')
                reward -= 0.05
            else:
              reward = -0.08+reward
              print()
              print('平局..')
            self.consecutive_ties = -0.028+self.consecutive_ties
            self.consecutive_losses = 0
            self.consecutive_wins = 0
            flag =0
            
            
#===过程奖励======每一步计算的小奖励=====真的很小=================================================================
      else:
        if first_zero_idx != -1:
            if first_zero_idx == 0:
                reward = 0.004+reward
            elif first_zero_idx == 1:
                reward = -(0.01)+reward
            elif first_zero_idx ==2:
                reward = 0.0015+reward
        else:
            reward =-0.014+reward
      return reward,flag
      
        
# 用于判断某个栈是否被占领
  def occupy_stack(self, stack_idx):
     
    nums = 2
        # 栈未满，不被占领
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
    
  
    # 用于判断所有的栈的占领情况
  def occupy_all_stacks(self):
        '''
        Returns:
            list: 每个栈的占领情况，1表示被本方占领，2表示被对方占领，-1表示未被占领
        '''
        return [self.occupy_stack(i) for i in range(5)]




  def select_bucket(self, action):
      self.time_info[1] = self.time_info[0]
      self.time_info[0] = time.time()
      acs = 0
      idx = action
      done = False
      if action == 5:
          print('I think i should wait..')
          print('quiting for a while')
          print()
          quittime = 0.9
          state = self.stacks.flatten()
          state = np.append(state,self.armspace[:5])
          state = np.append(state,self.time_info[:4]) 
          reward = -0.00015
          info = {'acs':acs,
                  'quittime':quittime,
                  'idx':idx}
          print(self.armspace[:5])
          return state,reward,done,info
      else:
          if self.armspace[action] != 0:
            if random.random() <= 0.99:
              quittime = 0.5
              print()
              print('i quiting for a while')
              print()
              state = self.stacks.flatten()
              state = np.append(state,self.armspace[:5])
              state = np.append(state,self.time_info[:4]) 
              reward = -1e-8
              info = {'acs':acs,
                      'quittime':quittime,
                      'idx':idx}
              print(self.armspace[:5])
              return state,reward,done,info
            else:
              print()
              print('i ball missing..')
              print()
              acs = 2
              misstime = 1
              state = self.stacks.flatten()
              state = np.append(state,self.armspace[:5])
              state = np.append(state,self.time_info[:4])
              reward = -12e-5 
              info = {'acs':acs,
                      'misstime':misstime,
                      'idx':idx
              }
              print(self.armspace[:5])
              return state,reward,done,info
          else:
              select_time = 1
              acs = 1
              self.armspace[idx] = 1
              state = self.stacks.flatten()
              state = np.append(state,self.armspace[:5])
              state = np.append(state,self.time_info[:4])
              reward = 0.258e-5
              info = {'acs':acs,
                      'select_time':select_time,
                      'idx':idx}
              print(self.armspace[:5])
              return state,reward,done,info
          
  def drop_ball_and_fetch(self, acs ,idx):
      self.time_info[1] = self.time_info[0]
      self.time_info[0] = time.time()
      stack_idx = idx
      wuxiaochengfa = 0
      if acs == 2:
          acs = 0
          droptime = 0
          first_zero_idx = -1
          done = self.is_game_over()
          reward,flag = self.calculate_reward(done,stack_idx,first_zero_idx)
          self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
          info = {'flag':flag,
                  'droptime':droptime,
                  'acs':acs}
          print("======================")
          for i in range(0,15,3):
              print(self.state[i:i+3])
          return self.state, reward, done, info
      elif acs == 1:
          acs = 0
          droptime = 1
          zero_idx = np.where(self.stacks[stack_idx] == 0)[0]
          first_zero_idx = zero_idx[0] if len(zero_idx) > 0 else -1
          if first_zero_idx != -1:
              self.stacks[stack_idx][first_zero_idx] = 1
              if len(np.where(self.stacks[stack_idx] == 0)[0]) == 0:
                  self.full_stacks.add(stack_idx)
                  self.not_full_stacks.remove(stack_idx)
          elif first_zero_idx ==-1:
              droptime = 1.5
              wuxiaochengfa = -1e-5
          self.armspace[stack_idx] = 0
          done = self.is_game_over()
          reward,flag = self.calculate_reward(done,stack_idx,first_zero_idx)
          reward += wuxiaochengfa
          self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
          info = {'flag':flag,
                  'droptime':droptime,
                  'acs':acs}
          print("======================")
          for i in range(0,15,3):
              print(self.state[i:i+3])
          return self.state, reward, done ,info # 这一步执行完之后必须有fetch_time的缓冲
      
  def clone_select_bucket(self, action):
      self.time_info[3] = self.time_info[2]
      self.time_info[2] = time.time()
      acs = 0
      idx = action
      done = False
      if action == 5:
          print('I think i should wait..')
          print('quiting for a while')
          print()
          quittime = 0.9
          state = self.stacks.flatten()
          state = np.append(state,self.armspace[:5])
          state = np.append(state,self.time_info[:4]) 
          reward = -0.00015
          info = {'acs':acs,
                  'quittime':quittime,
                  'idx':idx}
          print(self.armspace[:5])
          return state,reward,done,info
      else:
          if self.armspace[action] != 0:
            if random.random() <= 0.99:
              quittime = 0.5
              print()
              print('i quiting for a while')
              print()
              state = self.stacks.flatten()
              state = np.append(state,self.armspace[:5])
              state = np.append(state,self.time_info[:4]) 
              reward = -1e-8
              info = {'acs':acs,
                      'quittime':quittime,
                      'idx':idx}
              print(self.armspace[:5])
              return state,reward,done,info
            else:
              print()
              print('i ball missing..')
              print()
              acs = 2
              misstime = 1
              state = self.stacks.flatten()
              state = np.append(state,self.armspace[:5])
              state = np.append(state,self.time_info[:4])
              reward = -12e-5 
              info = {'acs':acs,
                      'misstime':misstime,
                      'idx':idx
              }
              print(self.armspace[:5])
              return state,reward,done,info
          else:
              select_time = 1
              acs = 1
              self.armspace[idx] = 2
              state = self.stacks.flatten()
              state = np.append(state,self.armspace[:5])
              state = np.append(state,self.time_info[:4])
              reward = 0.258e-5
              info = {'acs':acs,
                      'select_time':select_time,
                      'idx':idx}
              print(self.armspace[:5])
              return state,reward,done,info
          
  def clone_drop_ball_and_fetch(self, acs ,idx):
      self.time_info[3] = self.time_info[2]
      self.time_info[2] = time.time()
      stack_idx = idx
      wuxiaochengfa = 0
      if acs == 2:
          acs = 0
          droptime = 0
          first_zero_idx = -1
          done = self.is_game_over()
          reward,flag = self.calculate_reward(done,stack_idx,first_zero_idx)
          self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
          info = {'flag':flag,
                  'droptime':droptime,
                  'acs':acs}
          print("======================")
          for i in range(0,15,3):
              print(self.state[i:i+3])
          return self.state, reward, done, info
      elif acs == 1:
          acs = 0
          droptime = 1
          zero_idx = np.where(self.stacks[stack_idx] == 0)[0]
          first_zero_idx = zero_idx[0] if len(zero_idx) > 0 else -1
          if first_zero_idx != -1:
              self.stacks[stack_idx][first_zero_idx] = 2
              if len(np.where(self.stacks[stack_idx] == 0)[0]) == 0:
                  self.full_stacks.add(stack_idx)
                  self.not_full_stacks.remove(stack_idx)
          elif first_zero_idx ==-1:
              droptime = 1.5
              wuxiaochengfa = -1e-5
          self.armspace[stack_idx] = 0
          done = self.is_game_over()
          reward,flag = self.calculate_reward(done,stack_idx,first_zero_idx)
          reward += wuxiaochengfa
          self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
          info = {'flag':flag,
                  'droptime':droptime,
                  'acs':acs}
          print("======================")
          for i in range(0,15,3):
              print(self.state[i:i+3])
          return self.state, reward, done ,info # 这一步执行完之后必须有fetch_time的缓冲
      
      
      
  def wsc_select_bucket(self):
      self.time_info[3] = self.time_info[2]
      self.time_info[2] = time.time()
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
      acs = 0
      idx = action
      done = False
      if action == 5:
          print()
          print('u quiting for a while')
          print()
          quittime = 0.5
          self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
          info = {'acs':acs,
                  'quittime':quittime,
                  'idx':idx}
          return done,info
      else:
          if self.armspace[action] != 0:
            if random.random() <= 0.6:
              quittime = 0.5
              print()
              print('u quiting for a while')
              print()
              self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]]) 
              info = {'acs':acs,
                      'quittime':quittime,
                      'idx':idx}
              return done,info
            else:
              print()
              print('u ball missing..')
              print()
              acs = 2
              misstime = 1
              self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
              info = {'acs':acs,
                      'misstime':misstime,
                      'idx':idx
              }
              return done,info
          else:
              select_time = 1
              acs = 1
              self.armspace[idx] = 2
              self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
              info = {'acs':acs,
                      'select_time':select_time,
                      'idx':idx}
              return done,info

  def wsc_drop_ball_and_fetch(self, acs ,idx):
      self.time_info[3] = self.time_info[2]
      self.time_info[2] = time.time()
      stack_idx = idx
      wuxiaochengfa = 0
      if acs == 2:
          acs = 0
          droptime = 0
          first_zero_idx = -1
          done = self.is_game_over()
          reward,flag = self.calculate_reward(done,stack_idx,first_zero_idx)
          self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
          info = {'flag':flag,
                  'droptime':droptime,
                  'acs':acs}
          print("======================")
          for i in range(0,15,3):
              print(self.state[i:i+3])
          return self.state, reward, done, info
      elif acs == 1:
          acs = 0
          droptime = 1
          zero_idx = np.where(self.stacks[stack_idx] == 0)[0]
          first_zero_idx = zero_idx[0] if len(zero_idx) > 0 else -1
          if first_zero_idx != -1:
              self.stacks[stack_idx][first_zero_idx] = 2
              if len(np.where(self.stacks[stack_idx] == 0)[0]) == 0:
                  self.full_stacks.add(stack_idx)
                  self.not_full_stacks.remove(stack_idx)
          elif first_zero_idx ==-1:
              droptime = 1.5
              wuxiaochengfa = -1e-5
          self.armspace[stack_idx] = 0
          done = self.is_game_over()
          reward,flag = self.calculate_reward(done,stack_idx,first_zero_idx)
          reward += wuxiaochengfa
          self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
          info = {'flag':flag,
                  'droptime':droptime,
                  'acs':acs}
          print("======================")
          for i in range(0,15,3):
              print(self.state[i:i+3])
          return self.state, reward, done ,info # 这一步执行完之后必须有fetch_time的缓冲          
      
  def generate_agent_fetch_time(self,agent_fetch_time):
      std = 0.1
      random_agent_fetch_time =np.random.normal(agent_fetch_time,std)
      return random_agent_fetch_time
  
  def generate_opponent_fetch_time(self,opponent_fetch_time):
      std = 0.1
      random_opponent_fetch_time = np.random.normal(opponent_fetch_time,std)
      return random_opponent_fetch_time
  
  def generate_wait_time(self,wait_time):
      std = 0.1
      random_wait_time = np.random.normal(wait_time,std)
      return random_wait_time
  

  
  def count_top_balls(self):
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
  
  def get_current_state(self):
        """
        获取当前环境状态
        """
        current_state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
        return current_state
  
  def human_select_bucket(self):
      if len(self.not_full_stacks) != 0:
          flattened_state = self.stacks.flatten()
          flattened_state_replaced = np.where(flattened_state == 1,2, np.where(flattened_state == 2,1, flattened_state))
          self.now = ''.join([int2string(flattened_state_replaced[i])for i in range (0,15)])
          action = int(input("Please input your action: ")) - 1
      else:
          action = 5
      acs = 0
      idx = action
      done = False
      if action == 5:
          print()
          print('u quiting for a while')
          print()
          quittime = 0.5
          self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
          info = {'acs':acs,
                  'quittime':quittime,
                  'idx':idx}
          return done,info
      else:
          if self.armspace[action] != 0:
            if random.random() <= 0.6:
              quittime = 0.5
              print()
              print('u quiting for a while')
              print()
              self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]]) 
              info = {'acs':acs,
                      'quittime':quittime,
                      'idx':idx}
              return done,info
            else:
              print()
              print('u ball missing..')
              print()
              acs = 2
              misstime = 1
              self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
              info = {'acs':acs,
                      'misstime':misstime,
                      'idx':idx
              }
              return done,info
          else:
              select_time = 1
              acs = 1
              self.armspace[idx] = 2
              self.state = np.concatenate([self.stacks.flatten(), self.armspace.flatten()[:5], self.time_info.flatten()[:4]])
              info = {'acs':acs,
                      'select_time':select_time,
                      'idx':idx}
              return done,info

def int2string(i):
  return str(int(i))
      
      
def register_rc_env_1():
    gym.register(id='rc_env-v1', entry_point='rc_env_v1:rc_env_v1')

