from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import time
import threading
import os
import random
import rc_env_v2

class TransitionDict:
    def __init__(self, max_size):
        self.max_size = max_size
        self.data = {'states': [], 'actions': [], 'next_states': [], 'rewards': [], 'dones': []}

    def add_transition(self, state, action, next_state, reward, done):
        if len(self.data['states']) >= self.max_size:
            for key in self.data:
                self.data[key].pop(0)
        self.data['states'].append(state)
        self.data['actions'].append(action)
        self.data['next_states'].append(next_state)
        self.data['rewards'].append(reward)
        self.data['dones'].append(done)
    
    def get_data(self):
        return self.data

def publish_rate(wins, ties, losses, agent_fetch_time, opponent_fetch_time):
    print(f'\nwins: {wins}, ties: {ties}, losses: {losses}')
    sum = wins + ties + losses
    if sum == 0:
        print(f'\nThere is error!')
    else:
        r1 = wins/sum
        r2 = ties/sum
        r3 = losses/sum
        print(f'\n胜率: {r1}, 平局率: {r2}, 败率: {r3}')
    print(f'\nagent_fetch_time: {agent_fetch_time}, opponent_fetch_time: {opponent_fetch_time}')

def train_rc2024(env, agent, num_episodes, path, use_spy):
    return_list = []
    actorloss_list = []
    criticloss_list = []
    reward_dict = {}
    threading_lock = threading.Lock()
    max_iterations = 25  # 设置循环次数上限
    print('\nTraining rc2024')
    agent_fetch_times = [2.0, 3.5]  # 只遍历 2.0 和 3.5
    opponent_fetch_times = np.arange(2.0, 4.0, 0.5)
    transition_dict = TransitionDict(11000)
    for agent_fetch_time in agent_fetch_times:
        for opponent_fetch_time in opponent_fetch_times:
            wins, ties, losses = [0], [0], [0]  # 使用列表来避免 UnboundLocalError
            print(f'\nagent_fetch_time is {agent_fetch_time}, opponent_fetch_time is {opponent_fetch_time}')
            reward_dict[(agent_fetch_time, opponent_fetch_time)] = []  # 创建列表
            for i in range(5):
                with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
                    for i_episode in range(int(num_episodes / 10)):
                        state = env.reset()
                        agent.reset_hidden_state()
                        done = threading.Event()
                        done.clear()

                        def agent_thread(state, done, ep_return, lock, agent_fetch_time, opponent_fetch_time, wins, ties, losses, max_iterations, i_episode, path):
                            ep_return = 0
                            iteration_count = 0
                            en_t = rc_env_v2.generate_time(agent_fetch_time + 2)
                            time.sleep(en_t / env.train_test_ratio)
                            env.time_info[1] = time.time()
                            while not done.is_set() and iteration_count < max_iterations:
                                state = env.get_state()
                                if use_spy and random.random() <= max(0.2, 1.15-0.05*i_episode):
                                    print(f'指导中。')
                                    action = agent.take_action_spy(state)
                                else:
                                    action = agent.take_action(state)
                                lock.acquire()
                                next_state, reward, done_status, info = env.select_bucket(action)
                                print(f'\nreward1 is {reward}')
                                transition_dict.add_transition(state, action, next_state, reward, done_status)
                                state = next_state
                                lock.release()
                                ep_return += reward
                                agent1_time = info['time']
                                time.sleep(agent1_time / env.train_test_ratio)
                                idx = info['idx']
                                lock.acquire()
                                next_state, reward, done_status, info = env.drop_fetch(idx)
                                print(f'\nreward2 is {reward}')
                                transition_dict.add_transition(state, idx, next_state, reward, done_status)
                                state = next_state
                                lock.release()
                                ep_return += reward
                                print(f'\nep_return is {ep_return}')
                                reward_dict[(agent_fetch_time, opponent_fetch_time)].append(ep_return)
                                agent2_time = info['time']
                                time.sleep(agent2_time / env.train_test_ratio)
                                ragent_fetch_time = rc_env_v2.generate_time(agent_fetch_time)
                                time.sleep(ragent_fetch_time / env.train_test_ratio)

                                if env.is_game_over():
                                    print('\ngame over')
                                    lock.acquire()
                                    reward = env.calculate_reward(True, -1)
                                    transition_dict.add_transition(state, idx, next_state, reward, True)
                                    ep_return += reward
                                    reward_dict[(agent_fetch_time, opponent_fetch_time)].append(ep_return)
                                    lock.release()
                                    n1, n2 = env.occupy_state()
                                    if n1 >= 3:
                                        wins[0] += 1
                                        print(f'\nwins updated, is {wins[0]}')
                                    elif n2 >= 3:
                                        losses[0] += 1
                                        print(f'\nlosses update, is {losses[0]}')
                                    else:
                                        ties[0] += 1
                                        print(f'\nties updated, is {ties[0]}')
                                    done.set()
                                    break

                                iteration_count += 1

                            return_list.append(ep_return)
                            actorloss, criticloss = agent.update(transition_dict, i_episode, path)
                            print(f'\nactor loss updated is {actorloss}, critic loss updated is {criticloss}')
                            actorloss_list.append(actorloss)
                            criticloss_list.append(criticloss)
                            agent.actor.hidden_state = None
                            if (i_episode + 1) % 10 == 0:
                                pbar.set_postfix({'episode': '%d' % (num_episodes / 10 * i + i_episode + 1), 'return': '%.3f' % np.mean(return_list[-10:])})
                            pbar.update(1)

                        def opponent_thread(lock, opponent_fetch_time, max_iterations):
                            iteration_count = 0
                            ex_t = rc_env_v2.generate_time(opponent_fetch_time + 2)
                            time.sleep(ex_t / env.train_test_ratio)
                            env.time_info[3] = time.time()
                            while not done.is_set() and iteration_count < max_iterations:
                                lock.acquire()
                                info = env.wsc_select_bucket()
                                lock.release()
                                op1_time = info['time']
                                time.sleep(op1_time / env.train_test_ratio)
                                idx = info['idx']
                                lock.acquire()
                                info = env.wsc_drop_fetch(idx)
                                lock.release()
                                op2_time = info['time']
                                time.sleep(op2_time / env.train_test_ratio)
                                ropponent_fetch_time = rc_env_v2.generate_time(opponent_fetch_time)
                                time.sleep(ropponent_fetch_time / env.train_test_ratio)
                                iteration_count += 1
                                if done.is_set():
                                    break

                        agent_threading = threading.Thread(target=agent_thread, args=(state, done, 0, threading_lock, agent_fetch_time, opponent_fetch_time, wins, ties, losses, max_iterations, i_episode, path))
                        opponent_threading = threading.Thread(target=opponent_thread, args=(threading_lock, opponent_fetch_time, max_iterations))
                        agent_threading.start()
                        opponent_threading.start()
                        agent_threading.join()
                        opponent_threading.join()
            publish_rate(wins[0], ties[0], losses[0], agent_fetch_time, opponent_fetch_time)

    os.makedirs("reward_plots", exist_ok=True)
    os.makedirs("loss_plots", exist_ok=True)  # 创建 loss_plots 目录

    for (agent_speed, opponent_speed), rewards in reward_dict.items():
        plt.figure()
        plt.plot(rewards)
        plt.title(f"Agent Speed: {agent_speed}, Opponent Speed: {opponent_speed}")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.savefig(f"reward_plots/reward_plot_{agent_speed}_{opponent_speed}.png")
        plt.close()

        plt.figure()
    plt.plot(actorloss_list)
    plt.title("Actor Loss Over Episodes")
    plt.xlabel("Episode")
    plt.ylabel("Actor Loss")
    plt.savefig("loss_plots/actor_loss_plot.png")
    plt.close()

    plt.figure()
    plt.plot(criticloss_list)
    plt.title("Critic Loss Over Episodes")
    plt.xlabel("Episode")
    plt.ylabel("Critic Loss")
    plt.savefig("loss_plots/critic_loss_plot.png")
    plt.close()


    env.close()
    return return_list, reward_dict, actorloss_list, criticloss_list

            