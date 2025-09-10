from tqdm import tqdm
import numpy as np
import time
import gym
import threading
from threading import Thread,Lock
from rc_env_v1 import *
import matplotlib.pyplot as plt
import os
import numpy as np
import matplotlib.pyplot as plt
import os

wins=0
losses=0
fairs=0
sums=0
episode_return = 0

def train_rc2024(env,agent,num_episodes,use_mcts):
    print(f"use_mcts = {use_mcts}")
    global wins,losses,fairs,sums
    return_list = []
    startTime = time.time()
    #====================锁=========
    thread_lock = Lock()
    #===============================
    print("开始训练智能体：")
    print("卧槽，你竟然开始训练了")
    return_list = []
    reward_dict = {}
    num_simulations = 150
    update_interval = 5
    #icm = IntrinsicCuriosityModule(state_size, action_size, hidden_size, rnn_hidden_size= hidden_size)
    for agent_fetch_time in np.arange(2, 5, 1):
        for opponent_fetch_time in np.arange(2, 5, 1):
            wins,losses,fairs,sums = 0,0,0,0
            print('以如下速度训练中：')
            print(f"当前测试至:        agent的速度:大约{agent_fetch_time}s/次       opponent的速度:大约{opponent_fetch_time}s/次")
            reward_dict[(agent_fetch_time, opponent_fetch_time)] = []
            for i in range(10):
                episode_rewards = []
                with tqdm(total = int(num_episodes/10),desc = 'Iteration %d' % i) as pbar:
                    for i_episode in range(int(num_episodes/10)):
                        transition_dict ={'states' : [], 'actions': [],'next_states' : [],'rewards' : [],'dones' : []}
                        state=env.reset()
                        done = threading.Event()
                        done.clear()
                        episode_return = [0]
                        def agent_action(state ,done ,ep_return ,lock ):
                            global wins,losses,fairs,sums
                            time.sleep(2/env.train_test_ratio)
                            acs = 0
                            idx = None
                            while not done.is_set():
                                lock.acquire()
                                state = env.get_current_state()
                                if use_mcts == True:
                                    action = agent.take_action_mcts(state, env, num_simulations=num_simulations)
                                else:
                                    action = agent.take_action(state)
                                lock.release()
                                if acs == 0:
                                  lock.acquire()
                                  next_state,reward,game_over,info = env.select_bucket(action)                                 
                                  transition_dict['states'].append(state)
                                  transition_dict['actions'].append(action)
                                  transition_dict['next_states'].append(next_state)
                                  transition_dict['rewards'].append(reward)
                                  transition_dict['dones'].append(game_over)
                                  state = next_state
                                  lock.release()
                                  ep_return[0] = reward+ep_return[0]
                                  reward_dict[(agent_fetch_time, opponent_fetch_time)].append(episode_return[0])
                                  acs = info['acs']
                                  if acs == 0:
                                    quittime = info['quittime']
                                    time.sleep(quittime/env.train_test_ratio)
                                  elif acs == 1:
                                    select_time = info['select_time']
                                    time.sleep(select_time/env.train_test_ratio)
                                  elif acs == 2:
                                    misstime = info['misstime']
                                    time.sleep(misstime/env.train_test_ratio)
                                
                                  idx = info['idx']

                                if acs == 1 or acs == 2:
                                    lock.acquire()
                                    next_state,reward,game_over,info = env.drop_ball_and_fetch(acs ,idx)
                                    #i_reward = icm.compute_intrinsic_reward(state, action, next_state)
                                    #reward += i_reward
                                    transition_dict['states'].append(state)
                                    transition_dict['actions'].append(action)
                                    transition_dict['next_states'].append(next_state)
                                    transition_dict['rewards'].append(reward)
                                    transition_dict['dones'].append(game_over)
                                    state = next_state
                                    lock.release()
                                    ep_return[0] = reward+ep_return[0]
                                    reward_dict[(agent_fetch_time, opponent_fetch_time)].append(episode_return[0])
                                    flag = info['flag']
                                    acs = info['acs']
                                    droptime = info['droptime']
                                    time.sleep(droptime/env.train_test_ratio)
                                    appropriate_agent_fetch_time = env.generate_agent_fetch_time(agent_fetch_time)
                                    time.sleep(appropriate_agent_fetch_time/env.train_test_ratio)
                                
                                #如果游戏结束，不仅break,还要让对方也结束线程
                                if game_over:
                                
                                    if flag == 1:
                                        wins = 1+wins
                                    elif flag == 0:
                                        fairs = 1+fairs
                                    elif flag == -1:
                                        losses = 1+losses

                                    else:
                                        sums =1+sums
                                    done.set()
                                    break                                
                            return_list.append(episode_return)
                            episode_rewards.append(episode_return[0])
                            agent.update(transition_dict)
                            if (i_episode + 1) % update_interval == 0:
                                # 计算最近update_interval局游戏的平均回报
                                avg_reward = np.mean(episode_rewards[-update_interval:])
                                # 更新调度器
                                agent.actor_scheduler.step(avg_reward)
                                agent.critic_scheduler.step(avg_reward)
                            if (i_episode+1)%10 == 0:
                                pbar.set_postfix({'episode': '%d' % (num_episodes/10 * i + i_episode+1), 'return': '%.3f' % np.mean(return_list[-10:])})
                            pbar.update(1)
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
                                    if flag == 1:
                                        wins += 1
                                    elif flag == 0:
                                        fairs += 1
                                    elif flag == -1:
                                        losses += 1
                                    else:
                                        sums += 1
                                    done.set()
                                    break
                                
                        agent_thread = threading.Thread(target = agent_action,args = (state,done,episode_return,thread_lock))
                        agent_thread.start()

                        opponent_thread = threading.Thread(target=opponent_action,args=(done,thread_lock,state))
                        opponent_thread.start()

                        agent_thread.join()
                        opponent_thread.join()
            sums += wins + losses + fairs
            if sums ==0 :
                win_rate = 0
                losses_rate = 0
                fairs_rate = 0
            else:
                win_rate = wins/sums
                losses_rate = losses/sums
                fairs_rate = fairs/sums
            print("我们的胜率是："+str(win_rate))
            print("我们的失率是："+str(losses_rate))
            print("我们的平局率是："+str(fairs_rate))
        print("")
    os.makedirs("reward_plots", exist_ok=True)
    for (agent_speed, opponent_speed), rewards in reward_dict.items():
        plt.figure()
        plt.plot(rewards)
        plt.title(f"Agent Speed: {agent_speed}, Opponent Speed: {opponent_speed}")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.savefig(f"reward_plots/reward_plot_{agent_speed}_{opponent_speed}.png")
        plt.close()
    env.close()
    return return_list

def train_rc2025(env,agent1,agent2,num_episodes,use_mcts):
    print(f"use_mcts = {use_mcts}")
    global wins,losses,fairs,sums
    return_list = []
    startTime = time.time()
    #====================锁=========
    thread_lock = Lock()
    #===============================
    print("开始训练智能体：")
    print("卧槽，你竟然开始训练了")
    return_list = []
    reward_dict = {}
    num_simulations = 150
    update_interval = 5
    #icm = IntrinsicCuriosityModule(state_size, action_size, hidden_size, rnn_hidden_size= hidden_size)
    for agent_fetch_time in np.arange(2,2.8,0.4):
        for opponent_fetch_time in np.arange(2,2.8,0.4):
            wins,losses,fairs,sums = 0,0,0,0
            print('以如下速度训练中：')
            print(f"当前测试至:        agent的速度:大约{agent_fetch_time}s/次       opponent的速度:大约{opponent_fetch_time}s/次")
            reward_dict[(agent_fetch_time, opponent_fetch_time)] = []
            for i in range(10):
                episode_rewards = []
                with tqdm(total = int(num_episodes/10),desc = 'Iteration %d' % i) as pbar:
                    for i_episode in range(int(num_episodes/10)):
                        transition_dict ={'states' : [], 'actions': [],'next_states' : [],'rewards' : [],'dones' : []}
                        state=env.reset()
                        done = threading.Event()
                        done.clear()
                        episode_return = [0]
                        def agent_action(state ,done ,ep_return ,lock ):
                            global wins,losses,fairs,sums
                            time.sleep(2/env.train_test_ratio)
                            acs = 0
                            idx = None
                            while not done.is_set():
                                lock.acquire()
                                state = env.get_current_state()
                                if use_mcts == True:
                                    action = agent1.take_action_mcts(state, env, num_simulations=num_simulations)
                                else:
                                    action = agent1.take_action(state)
                                lock.release()
                                if acs == 0:
                                  lock.acquire()
                                  next_state,reward,game_over,info = env.select_bucket(action)                                 
                                  transition_dict['states'].append(state)
                                  transition_dict['actions'].append(action)
                                  transition_dict['next_states'].append(next_state)
                                  transition_dict['rewards'].append(reward)
                                  transition_dict['dones'].append(game_over)
                                  state = next_state
                                  lock.release()
                                  ep_return[0] = reward+ep_return[0]
                                  reward_dict[(agent_fetch_time, opponent_fetch_time)].append(episode_return[0])
                                  acs = info['acs']
                                  if acs == 0:
                                    quittime = info['quittime']
                                    time.sleep(quittime/env.train_test_ratio)
                                  elif acs == 1:
                                    select_time = info['select_time']
                                    time.sleep(select_time/env.train_test_ratio)
                                  elif acs == 2:
                                    misstime = info['misstime']
                                    time.sleep(misstime/env.train_test_ratio)
                                
                                  idx = info['idx']

                                if acs == 1 or acs == 2:
                                    lock.acquire()
                                    next_state,reward,game_over,info = env.drop_ball_and_fetch(acs ,idx)
                                    #i_reward = icm.compute_intrinsic_reward(state, action, next_state)
                                    #reward += i_reward
                                    transition_dict['states'].append(state)
                                    transition_dict['actions'].append(action)
                                    transition_dict['next_states'].append(next_state)
                                    transition_dict['rewards'].append(reward)
                                    transition_dict['dones'].append(game_over)
                                    state = next_state
                                    lock.release()
                                    ep_return[0] = reward+ep_return[0]
                                    reward_dict[(agent_fetch_time, opponent_fetch_time)].append(episode_return[0])
                                    flag = info['flag']
                                    acs = info['acs']
                                    droptime = info['droptime']
                                    time.sleep(droptime/env.train_test_ratio)
                                    appropriate_agent_fetch_time = env.generate_agent_fetch_time(agent_fetch_time)
                                    time.sleep(appropriate_agent_fetch_time/env.train_test_ratio)
                                
                                #如果游戏结束，不仅break,还要让对方也结束线程
                                if game_over:
                                
                                    if flag == 1:
                                        wins = 1+wins
                                    elif flag == 0:
                                        fairs = 1+fairs
                                    elif flag == -1:
                                        losses = 1+losses

                                    else:
                                        sums =1+sums
                                    done.set()
                                    break                                
                            return_list.append(episode_return)
                            episode_rewards.append(episode_return[0])
                            agent1.update(transition_dict)
                            if (i_episode + 1) % update_interval == 0:
                                # 计算最近update_interval局游戏的平均回报
                                avg_reward = np.mean(episode_rewards[-update_interval:])
                                # 更新调度器
                                agent1.actor_scheduler.step(avg_reward)
                                agent1.critic_scheduler.step(avg_reward)
                            if (i_episode+1)%10 == 0:
                                pbar.set_postfix({'episode': '%d' % (num_episodes/10 * i + i_episode+1), 'return': '%.3f' % np.mean(return_list[-10:])})
                            pbar.update(1)
                        def opponent_action(done,lock,state):
                            global wins,losses,fairs,sums
                            time.sleep(2/env.train_test_ratio)
                            acs = 0
                            while not done.is_set():
                                if acs == 0:
                                  # state = np.where(state == 1,2, np.where(state == 2,1, state))
                                  action = agent2.take_action_mcts(state, env, num_simulations=num_simulations)
                                  lock.acquire()
                                  next_state,reward,game_over,info = env.clone_select_bucket(action)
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
                                    next_state,reward,game_over,info = env.clone_drop_ball_and_fetch(acs ,idx)
                                    lock.release()
                                    acs = info['acs']
                                    flag = info['flag']
                                    droptime = info['droptime']
                                    time.sleep(droptime/env.train_test_ratio)
                                    appropriate_opponent_fetch_time = env.generate_opponent_fetch_time(opponent_fetch_time)
                                    time.sleep(appropriate_opponent_fetch_time/env.train_test_ratio)
                                if game_over:
                                    if flag == 1:
                                        wins += 1
                                    elif flag == 0:
                                        fairs += 1
                                    elif flag == -1:
                                        losses += 1
                                    else:
                                        sums += 1
                                    done.set()
                                    break
                                
                        agent_thread = threading.Thread(target = agent_action,args = (state,done,episode_return,thread_lock))
                        agent_thread.start()

                        opponent_thread = threading.Thread(target=opponent_action,args=(done,thread_lock,state))
                        opponent_thread.start()

                        agent_thread.join()
                        opponent_thread.join()
            sums += wins + losses + fairs
            if sums ==0 :
                win_rate = 0
                losses_rate = 0
                fairs_rate = 0
            else:
                win_rate = wins/sums
                losses_rate = losses/sums
                fairs_rate = fairs/sums
            print("我们的胜率是："+str(win_rate))
            print("我们的失率是："+str(losses_rate))
            print("我们的平局率是："+str(fairs_rate))
        print("")
    os.makedirs("reward_plots", exist_ok=True)
    for (agent_speed, opponent_speed), rewards in reward_dict.items():
        plt.figure()
        plt.plot(rewards)
        plt.title(f"Agent Speed: {agent_speed}, Opponent Speed: {opponent_speed}")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.savefig(f"reward_plots/reward_plot_{agent_speed}_{opponent_speed}.png")
        plt.close()
    env.close()
    return return_list