import gym
import torch
import numpy as np
import threading
from PPOv1 import PPO
import os
import time
import matplotlib.pyplot as plt
from rc_env_v1 import *




def test_rc2024(env_name, model_path, num_episodes, agent_fetch_time, opponent_fetch_time, device):
    register_rc_env_1()
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    hidden_dim = 128
    rnn_hidden_dim = 128
    num_heads = 8
    num_layers = 4
    n_layers = 2

    agent = PPO(state_dim, hidden_dim, action_dim, 0, 0, 0, 0, 0, 0, device, rnn_hidden_dim, 0, num_heads, num_layers, n_layers)
    agent.actor.load_state_dict(torch.load(os.path.join(model_path, 'ppo_actor.pt'), map_location=device))
    agent.critic.load_state_dict(torch.load(os.path.join(model_path, 'ppo_critic.pt'), map_location=device))


    total_rewards = []  # 用于记录每个episode的总奖励
    use_mcts = True

    for episode in range(num_episodes):
        state = env.reset()
        done = threading.Event()
        done.clear()
        total_reward = [0]
        lock = threading.Lock()
        num_simulations = 50

        # 模仿训练函数的智能体行动逻辑
        def agent_action(state, done, ep_return, lock, agent, env, use_mcts, num_simulations):
          global wins, losses, fairs, sums
          time.sleep(2 / env.train_test_ratio)
          acs = 0
          idx = None

          while not done.is_set():
            lock.acquire()
            state = env.get_current_state()
            action = agent.take_action_mcts(state, env, num_simulations=num_simulations) if use_mcts else agent.take_action(state)
            lock.release()

            if acs == 0:
              lock.acquire()
              next_state, reward, game_over, info = env.select_bucket(action)
              state = next_state
              lock.release()

              ep_return[0] = reward + ep_return[0]
              acs = info['acs']

              if acs == 0:
                time.sleep(info['quittime'] / env.train_test_ratio)
              elif acs in [1, 2]:
                time.sleep(info.get('select_time', 0) / env.train_test_ratio)
                time.sleep(info.get('misstime', 0) / env.train_test_ratio)

              idx = info['idx']

            if acs in [1, 2]:
              lock.acquire()
              next_state, reward, game_over, info = env.drop_ball_and_fetch(acs, idx)
              state = next_state
              lock.release()

              ep_return[0] = reward + ep_return[0]
              time.sleep(info['droptime'] / env.train_test_ratio)
              time.sleep(env.generate_agent_fetch_time(agent_fetch_time) / env.train_test_ratio)
              acs = 0

            total_reward[0] = ep_return[0]

            if game_over:
              done.set()
              break


        # 模仿训练函数的对手行动逻辑
        def opponent_action(done,lock,state):
          global wins,losses,fairs,sums
          time.sleep(2/env.train_test_ratio)
          acs = 0
          while not done.is_set():
            if acs == 0:
              lock.acquire()
              game_over, info = env.wsc_select_bucket()
              lock.release()
              acs = info['acs']
              idx = info['idx']
              if acs == 0:
                quittime = info['quittime']
                time.sleep(quittime/env.train_test_ratio)
              if acs == 1:
                select_time = info['select_time']
                time.sleep(select_time/env.train_test_ratio)
              if acs == 2:
                misstime = info['misstime']
                time.sleep(misstime/env.train_test_ratio)
            if acs == 1 or acs == 2:
              lock.acquire()
              next_state,reward,game_over,info = env.wsc_drop_ball_and_fetch(acs ,idx)
              lock.release()
              acs = info['acs']
              flag = info['flag']
              droptime = info['droptime']
              time.sleep(droptime/env.train_test_ratio)
              appropriate_opponent_fetch_time = env.generate_opponent_fetch_time(opponent_fetch_time)
              time.sleep(appropriate_opponent_fetch_time/env.train_test_ratio)
            if game_over:
              done.set()
              break

        agent_thread = threading.Thread(target=agent_action, args=(state, done, total_reward, lock, agent, env, use_mcts, num_simulations))
        opponent_thread = threading.Thread(target=opponent_action, args=(done, lock, state))

        
        agent_thread.start()
        opponent_thread.start()

        agent_thread.join()
        opponent_thread.join()

        total_rewards.append(total_reward[0])  # 将每个episode的总奖励添加到列表

        # 输出本轮测试的结果
        print(f'Episode: {episode+1}, Total Reward: {total_reward[0]}')

    # 输出整体测试结果
    env.close()
    print(f'测试结束')

    episodes = list(range(1, num_episodes + 1))
    plt.figure(figsize=(10, 6))
    plt.plot(episodes, total_rewards, marker='o', linestyle='-', color='b')
    plt.title('Total Reward per Episode')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.grid(True)
    plt.savefig('testreward.png')  # 保存图像

if __name__ == "__main__":
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
    model_path = 'c:/Users/twilight vesper/Desktop/败率为0的Agent-v0/models/'
    agent_fetch_time = 2.0
    opponent_fetch_time = 2.0
    num_episodes = 50
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    test_rc2024('rc_env-v1', model_path, num_episodes, agent_fetch_time, opponent_fetch_time, device)
