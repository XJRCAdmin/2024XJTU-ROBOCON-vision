import math
import random
import numpy as np
import copy
import torch
import time
import torch.nn.functional as F

win_reward = 0.25
loss_reward = -0.075
fair_reward = -0.025
tie_reward_factor = 0.025


class MCTSNode:
    def __init__(self, state, action=None, parent=None, initial_value=1.0):
        self.state = state
        self.action = action  # 添加动作属性
        self.parent = parent
        self.children = []
        self.visits = 0
        self.value = 0
        self.initial_value = initial_value  # 添加初始估计值属性

    def is_leaf(self):
        return len(self.children) == 0

    def add_child(self, child_state, action):
        child = MCTSNode(child_state, action ,self)
        self.children.append(child)
        return child

    def update(self, reward):
        self.visits += 1
        self.value += reward


class MCTS:
    def __init__(self, actor, critic, root_state, hidden_state, device, env, num_simulations=50, exploration_weight= 1.6):
        self.actor = actor
        self.critic = critic
        self.root = MCTSNode(root_state)
        self.device = device
        self.env = env
        self.num_simulations = num_simulations
        self.exploration_weight = exploration_weight
        self.hidden_state = hidden_state  # 新增 hidden_state 参数

    def select(self, node):
        # 结合 OIV 和 UCB, 你应该经常康康这个函数，修改好了对性能帮助很大 
        best_score = -float('inf')
        best_child = None
        for child in node.children:
            if child.visits == 0:
                ucb_score = child.initial_value  # OIV
            else:
                exploitation = child.value / child.visits
                exploration = self.exploration_weight * math.sqrt(math.log(node.visits) / child.visits)
                ucb_score = exploitation + exploration  # UCB

            if ucb_score > best_score:
                best_score = ucb_score
                best_child = child
        return best_child

    def expand(self, node, is_player_turn):
        stacks, _, _ = np.split(node.state, [15, 20])
        stacks = stacks.reshape((5, 3))

        # 获取已满栈的索引
        stacks_full_idx = is_stacks_full(stacks)

        possible_actions = range(6)  # 动作空间为0到5
        for action in possible_actions:
            # 跳过导致球落入已满栈的动作
            if action in stacks_full_idx and action != 5:
                continue

            state_copy = copy.deepcopy(node.state)

            if is_player_turn:
                # 模拟玩家的选择桶操作
                select_state, _, _, select_info = simulate_select_bucket(state_copy, action)
                if select_info['acs'] in [1, 2]:
                    drop_state, _, _, _ = simulate_drop_ball_and_fetch(select_state, select_info['acs'], select_info['idx'])
                #模拟我们走完这一步之后敌人再走这一步
                select_state, _, _, select_info = simulate_wsc_select_bucket(state_copy, biao2_mapping)
                if select_info['acs'] in [1, 2]:
                    drop_state, _, _, _ = simulate_wsc_drop_ball_and_fetch(select_state, select_info['acs'], select_info['idx'])
                    node.add_child(drop_state, action)
                else:
                    node.add_child(select_state, action)
                
            else:
                # 模拟敌方的选择桶操作
                select_state, _, _, select_info = simulate_wsc_select_bucket(state_copy, biao2_mapping)
                if select_info['acs'] in [1, 2]:
                    drop_state, _, _, _ = simulate_wsc_drop_ball_and_fetch(select_state, select_info['acs'], select_info['idx'])
                # 模拟敌方走完这一步之后我们再走一步
                select_state, _, _, select_info = simulate_select_bucket(state_copy, action)
                if select_info['acs'] in [1, 2]:
                    drop_state, _, _, _ = simulate_drop_ball_and_fetch(select_state, select_info['acs'], select_info['idx'])
                    node.add_child(drop_state, action)
                else:
                    node.add_child(select_state, action)



    def simulate(self, node, is_player_turn):
        # 保存当前环境状态
        saved_env_state = self.save_environment_state()

        hidden_state = self.hidden_state
        total_reward = 0  # 累积奖励

        current_node = node
        action = random.randint(0, 5)
        counter = 0
        done = False
        while not is_terminal(current_node.state) and counter <= 76:
            counter += 1
            if counter == 75:
                print("There is something special happen.")
            stacks, _, _ = np.split(current_node.state, [15, 20])
            stacks = stacks.reshape((5, 3))
            stacks_full_idx = is_stacks_full(stacks)  # 获取已满栈的索引
            if is_player_turn:
                # 使用actor网络进行玩家的模拟
                state_tensor = torch.tensor(current_node.state, dtype=torch.float).to(self.device).unsqueeze(0)
                action_probs, new_hidden_state = self.actor(state_tensor, hidden_state)
                action_probs = action_probs.detach().cpu().numpy()
                for idx in stacks_full_idx:
                    if idx < len(action_probs):
                        action_probs[idx] = 0
                if np.sum(action_probs) > 0:
                    action_probs /= np.sum(action_probs)
                else:
                    action_probs = np.ones_like(action_probs) / len(action_probs)
                modified_dist = torch.distributions.Categorical(torch.tensor(action_probs))
                action = modified_dist.sample().item()

                # 模拟选择桶操作
                select_state, reward, done, my_select_info = simulate_select_bucket(current_node.state, action)
                total_reward += reward  # 累加奖励

                # 根据 'acs' 返回值判断是否进行放球操作
                if my_select_info['acs'] in [1, 2]:
                    drop_state, reward, done, _ = simulate_drop_ball_and_fetch(select_state, my_select_info['acs'], my_select_info['idx'])
                    total_reward += reward  # 累加奖励
                    current_node = MCTSNode(drop_state, action, current_node)
                else:
                    current_node = MCTSNode(select_state, action, current_node)

                hidden_state = new_hidden_state
            else:
                # 使用敌方的模拟策略
                select_state, reward, _, op_select_info = simulate_wsc_select_bucket(current_node.state, biao2_mapping)
                total_reward += reward
                if op_select_info['acs'] in [1, 2]:
                    drop_state, reward, done, _ = simulate_wsc_drop_ball_and_fetch(select_state, op_select_info['acs'], op_select_info['idx'])
                    total_reward += reward
                    current_node = MCTSNode(drop_state, action, current_node)
                else:
                    current_node = MCTSNode(select_state, action, current_node)

            if done:
                break
            # 检查是否切换回合,，有 1 的概率切换到对方
            is_player_turn = not is_player_turn 

        # 使用critic网络的输出作为最终价值
        #final_state_tensor = torch.tensor(current_node.state, dtype=torch.float).to(self.device).unsqueeze(0)
        #final_value = self.critic(final_state_tensor).item()

        # 将最终价值与累积奖励相结合
        total_value = total_reward
        # 恢复环境到之前的状态
        self.restore_environment_state(saved_env_state)
        return total_value

    

    def backpropagate(self, node, reward):
        # 通过while循环一直更新直到最初的根点
        while node is not None:
            node.update(reward)
            node = node.parent

    def run(self):
        for i in range(self.num_simulations):
            node = self.root
            reward = 0 #每次循环开始reset一下reward
            # Selection
            while not node.is_leaf():
                node = self.select(node)

            if random.random() < 0.8:
                is_player_turn = True
            else:
                is_player_turn = False

            balls_count = get_stack_balls_count(node.state)
            if balls_count >= 7:
                is_player_turn = True
            # Expansion
            if not is_terminal(node.state):
                self.expand(node, is_player_turn)
                reward += self.simulate(node, is_player_turn)
            else:
                reward += self.evaluate_terminal_state(node.state)  # 正确的调用方式
                self.backpropagate(node, reward)
                self.expand(node, is_player_turn)

            #print(f"At --> {i} ,We simulate once, get value-->{reward}") 

            # Backpropagation
            self.backpropagate(node, reward)

        if not self.root.children:
            print('不允许发生！')

        initial_node = self.root
        stacks = initial_node.state[:15].reshape((5, 3))  # 假设状态的前15个元素表示栈的状态
        final_action = max(self.root.children, key=lambda c: c.visits).action
        balls_count = get_stack_balls_count(initial_node.state)
        player1_dominance_count = 0
        player2_dominance_count = 0
        ugency = find_stack_with_enemy_bottom(stacks)
        upper = select_empty_stack(stacks)
        for stack in stacks:
            if np.all(stack != 0):
                player1_count = np.count_nonzero(stack == 1)
                player2_count = np.count_nonzero(stack == 2)
                if stack[-1] == 1 and player1_count >= 2:
                    player1_dominance_count += 1
                if stack[-1] == 2 and player2_count >= 2:
                    player2_dominance_count += 1

        if balls_count <=5 and is_enemy_at_stack_bottom(stacks, final_action):
            print('你别急！')
            second_best_action = sorted(self.root.children, key=lambda c: c.visits, reverse=True)[1].action
            if is_enemy_at_stack_bottom(stacks, second_best_action):
                print('你是真的急急急。')
                second_best_action = upper
            final_action = second_best_action
        
        if player2_dominance_count == 2 and not is_empty_stack(stacks, final_action) and balls_count <= 8:
            print("应该抢占先机！采用第二动作先。。")
            second_best_action = sorted(self.root.children, key=lambda c: c.visits, reverse=True)[1].action
            if not is_empty_stack(stacks, second_best_action):
                print('第二动作也不行啊')
                second_best_action = upper
            final_action = second_best_action
        

        if find_stack_with_i_bottom(stacks) is not None and player2_dominance_count !=2:
            if random.random() < 0.5:
                print('贪心中')
                final_action = find_stack_with_i_bottom(stacks)
                return final_action, self.hidden_state 

        if balls_count >= 5 and ugency != None:
            if final_action != ugency:
                print('中途的封锁')
                final_action = ugency
        
        if balls_count >= 8 and final_action != 5 and is_enemy_at_stack_bottom(stacks, final_action) and player2_dominance_count >= 1:
            # 选择访问次数第二多的孩子节点的动作
            second_best_action = sorted(self.root.children, key=lambda c: c.visits, reverse=True)[1].action
            print("Agent决定执行访问次数第二多的动作")
            if balls_count >= 8 and  second_best_action!= 5 and is_enemy_at_stack_bottom(stacks, second_best_action):
                print("第二动作也是稀巴烂捏")
                second_best_action = 5
            final_action = second_best_action
        
        if balls_count >= 11 and final_action != 5 and is_i_at_stack_bottom(stacks, final_action) and player1_dominance_count==2:
            print("决胜时刻，强行等待可以赢哦。")
            final_action = 5
        if balls_count >= 9 and player2_dominance_count ==2 and ugency != None:
            print("敌人要赢了，紧急封锁")
            final_action = ugency
        return final_action, self.hidden_state
    
    def evaluate_terminal_state(self, state):
        # 解析状态
        stacks, _, _ = np.split(state, [15, 20])
        stacks = stacks.reshape((5, 3))

        # 检查游戏结果
        game_status = check_stack_ownership(stacks)

        if game_status == 1:  # 玩家赢
            return win_reward
        elif game_status == 2:  # 对方赢
            return loss_reward
        else:
            # 计算双方各自放置的球的数量
            if game_status == 0:
                print("there is a bug to be solve.")
            player1_count = np.sum(stacks == 1)
            player2_count = np.sum(stacks == 2)

            # 平局情况下，比较哪方放置的球更多
            tie_reward = (player1_count - player2_count) * tie_reward_factor
            tie_reward = fair_reward + tie_reward
            return tie_reward



    
    def save_environment_state(self):
        saved_state = {
            "state": copy.deepcopy(self.env.state),
            "stacks": copy.deepcopy(self.env.stacks),
            "full_stacks": copy.deepcopy(self.env.full_stacks),
            "not_full_stacks": copy.deepcopy(self.env.not_full_stacks),
            "time_info": copy.deepcopy(self.env.time_info)
        }
        return saved_state
    
    def restore_environment_state(self, saved_state):
        self.env.state = saved_state["state"]
        self.env.stacks = saved_state["stacks"]
        self.env.full_stacks = saved_state["full_stacks"]
        self.env.not_full_stacks = saved_state["not_full_stacks"]
        self.env.time_info = saved_state["time_info"]

    


def is_terminal(state):
    # 从状态中提取相关信息
    stacks, _, time_info = np.split(state, [15, 20])
    stacks = stacks.reshape((5, 3))

    # 检查是否所有栈都满了
    all_stacks_full = all(np.all(stack != 0) for stack in stacks)

    # 检查每方在栈顶的数量
    player1_dominance_count = 0
    player2_dominance_count = 0
    for stack in stacks:
        if np.all(stack != 0):  # 仅在栈满时检查
            player1_count = np.count_nonzero(stack == 1)
            player2_count = np.count_nonzero(stack == 2)
            if stack[-1] == 1 and player1_count >= 2:
                player1_dominance_count += 1
            elif stack[-1] == 2 and player2_count >= 2:
                player2_dominance_count += 1

    # 检查是否有一方占据至少3个栈顶
    one_side_dominates = player1_dominance_count >= 3 or player2_dominance_count >= 3

    # 游戏结束的条件是所有栈都满了，或者有一方在至少三个栈中占据优势
    return all_stacks_full or one_side_dominates





def simulate_select_bucket(state, action):
    # 解构状态
    stacks, armspace, time_info = np.split(state, [15, 20])
    stacks = stacks.reshape((5, 3))
    armspace = armspace.reshape((5, 1))
    armspace[armspace != 2] = 0
    time_info = time_info.reshape((4,1))
    acs = 0
    idx = action
    done = False

    select_time = 0
    quittime = 0
    misstime = 0
    droptime = 0

    if action == 5:
        # 动作为等待
        quittime = 0.5
        reward = -0.00015
    else:
        if armspace[action] != 0:
            if random.random() <= 0.99:
                quittime = 0.5
                reward = -0.0009
            else:
                acs = 2
                misstime = 1
                reward = -0.0012
        else:
            select_time = 1
            acs = 1
            armspace[idx] = 1
            reward = 0.0004

    # 更新时间信息
    time_info = simulate_time_update(time_info, acs, select_time=select_time, quittime=quittime, misstime=misstime, droptime=droptime)

    # 构建新状态
    new_state = np.concatenate([stacks.flatten(), armspace.flatten(), time_info.flatten()])

    return new_state, reward, done, {'acs': acs, 'idx': idx}

def simulate_drop_ball_and_fetch(state, acs, idx):
    # 解构状态
    stacks, armspace, time_info = np.split(state, [15, 20])
    stacks = stacks.reshape((5, 3))
    armspace = armspace.reshape((5, 1))
    time_info = time_info.reshape((4,1))

    droptime = 0
    reward = 0
    first_zero_idx = -1
    flag = 0
    done = False

    if acs == 2:
        # 模拟漏球情况
        reward = -0.008
        droptime = 0
    elif acs == 1:
        # 模拟正常放球情况
        zero_idx = np.where(stacks[idx] == 0)[0]
        first_zero_idx = zero_idx[0] if len(zero_idx) > 0 else -1
        if first_zero_idx != -1:
            stacks[idx][first_zero_idx] = 1
            droptime = 1
            # 计算奖励
            reward = calculate_simulated_reward(stacks, idx, first_zero_idx)
        else:
            reward = -0.014
            droptime = 1.5
        armspace[idx] = 0

    # 更新full和not_full的集合状态
    full_stacks, not_full_stacks = update_stack_status(stacks)
    
    # 检查游戏是否结束
    done = check_simulated_game_over(full_stacks, stacks)

    # 更新时间信息
    time_info = simulate_time_update(time_info, acs, droptime=droptime)

    # 构建新状态
    new_state = np.concatenate([stacks.flatten(), armspace.flatten(), time_info.flatten()])

    acs = 0

    return new_state, reward, done, {'flag': flag, 'acs': acs, 'droptime': droptime}

def check_stack_ownership(stacks, win_condition=3):
    """
    检查每个栈的占领情况，并返回游戏的状态：1表示玩家赢，2表示对方赢，0表示还未结束，-1表示平局
    """
    player1_dominance_count = 0
    player2_dominance_count = 0
    for stack in stacks:
        if np.all(stack != 0):  # 仅在栈满时检查
            player1_count = np.count_nonzero(stack == 1)
            player2_count = np.count_nonzero(stack == 2)
            if stack[-1] == 1 and player1_count >= 2:
                player1_dominance_count += 1
            elif stack[-1] == 2 and player2_count >= 2:
                player2_dominance_count += 1

    if player1_dominance_count >= win_condition:
        return 1
    elif player2_dominance_count >= win_condition:
        return 2
    elif np.all([np.all(stack != 0) for stack in stacks]):  # 所有栈都满了
        return -1
    else:
        return 0

def calculate_simulated_reward(stacks, stack_idx, first_zero_idx):
    """
    根据放球的位置和状态计算奖励，以及游戏是否结束
    """
    game_status = check_stack_ownership(stacks)

    reward = 0

    if game_status == 1:  # 玩家赢
        reward += win_reward  
    elif game_status == 2:  # 对方赢
        reward += loss_reward  
    elif game_status == -1:  # 平局
        player1_count = np.sum(stacks == 1)
        player2_count = np.sum(stacks == 2)
        tie_reward = (player1_count - player2_count) * tie_reward_factor
        reward += fair_reward
        reward += tie_reward_factor
        
    if first_zero_idx == 0 :
        reward += 0.004  
    elif first_zero_idx == 1:
        reward += -0.002
    elif first_zero_idx == 2:
        reward += 0.0015
    else:
        reward += -0.011  # 默认奖励

    return reward

def update_stack_status(stacks):
    full_stacks = set()
    not_full_stacks = set()
    for idx, stack in enumerate(stacks):
        if np.all(stack != 0):
            full_stacks.add(idx)
        else:
            not_full_stacks.add(idx)
    return full_stacks, not_full_stacks

def check_simulated_game_over(full_stacks, stacks):
    # 根据栈的状态检查游戏是否结束
    player1_dominance_count = 0
    player2_dominance_count = 0
    for stack in stacks:
        if np.all(stack != 0):  # 仅在栈满时检查
            player1_count = np.count_nonzero(stack == 1)
            player2_count = np.count_nonzero(stack == 2)
            if stack[-1] == 1 and player1_count >= 2:
                player1_dominance_count += 1
            elif stack[-1] == 2 and player2_count >= 2:
                player2_dominance_count += 1

    if len(full_stacks) == 5 or player1_dominance_count >= 3 or player2_dominance_count >= 3:
        return True
    return False

def simulate_time_update(time_info, acs, select_time=0, quittime=0, misstime=0, droptime=0):
    new_time_info = np.copy(time_info)
    current_time = time.time()

    if acs == 0:
        new_time_info[3] = current_time
    elif acs == 1:
        new_time_info[3] = current_time + select_time
    elif acs == 2:
        new_time_info[3] = current_time + misstime
    else:  # 对应的是放球动作
        new_time_info[3] = current_time + droptime

    # 更新时间差
    new_time_info[0] = new_time_info[3] - time_info[3]
    new_time_info[2] = new_time_info[3] - time_info[3]

    return new_time_info

def load_biao2_mapping(file_path):
    mapping = {}
    with open(file_path, 'r') as file:
        for line in file:
            parts = line.strip().split()
            if len(parts) == 3:
                key, val = parts[0], int(parts[1])
                mapping[key] = val - 1  # 减1是因为action是从0开始的
    return mapping

def simulate_wsc_select_bucket(state, biao2_mapping):
    # 从状态中提取栈和手臂空间
    stacks, armspace, time_info = np.split(state, [15, 20])
    stacks = stacks.reshape((5, 3))
    armspace = armspace.reshape((5, 1))
    armspace[armspace != 1] = 0

    # 初始化时间变量
    select_time = 0
    quittime = 0
    misstime = 0

    # 将状态转换为字符串键
    flattened_state = state[:15]
    flattened_state_replaced = np.where(flattened_state == 1, 2, np.where(flattened_state == 2, 1, flattened_state))
    state_key = ''.join([str(int(s)) for s in flattened_state_replaced])
    # 查找动作
    action = biao2_mapping[state_key]
    idx = action
    acs = 0

    # 模拟敌人的选择
    if action == -1 :
        quittime = 0.5
        reward = 0.01
    else:
        if armspace[action] != 0:
            if random.random() <= 0.65:
                quittime = 0.5
                reward = 0.002
            else:
                acs = 2
                misstime = 1
                reward = 0.004
        else:
            select_time = 1
            acs = 1
            armspace[idx] = 2
            reward = -0.001

    # 更新时间信息
    time_info = simulate_time_update(time_info, acs, select_time=select_time, quittime=quittime, misstime=misstime)

    # 构建新状态
    new_state = np.concatenate([stacks.flatten(), armspace.flatten(), time_info.flatten()])

    return new_state, reward, False, {'acs': acs, 'idx': idx}

def simulate_wsc_drop_ball_and_fetch(state, acs, idx):
    stacks, armspace, time_info = np.split(state, [15, 20])
    stacks = stacks.reshape((5, 3))
    armspace = armspace.reshape((5, 1))

    reward = 0
    droptime = 0
    done = False

    if acs == 2:  # 模拟漏球情况
        reward = 0.015
        droptime = 0
    elif acs == 1:  # 模拟正常放球情况
        zero_idx = np.where(stacks[idx] == 0)[0]
        first_zero_idx = zero_idx[0] if len(zero_idx) > 0 else -1
        if first_zero_idx != -1:
            stacks[idx][first_zero_idx] = 2
            droptime = 1
            reward = calculate_simulated_reward(stacks, idx, first_zero_idx)
            reward = -reward
        else:
            reward = 0.0015
            droptime = 1.5
        armspace[idx] = 0

    full_stacks, not_full_stacks = update_stack_status(stacks)
    done = check_simulated_game_over(full_stacks, stacks)
    time_info = simulate_time_update(time_info, acs, droptime=droptime)

    new_state = np.concatenate([stacks.flatten(), armspace.flatten(), time_info.flatten()])
    return new_state, reward, done, {'acs': acs, 'droptime': droptime}

def is_stacks_full(stacks):
    return [i for i, stack in enumerate(stacks) if np.all(stack != 0)]


def get_stack_balls_count(state):
    # 假设前15个元素代表栈的状态，每个栈有3个位置
    stacks = state[:15]
    stacks = stacks.reshape((5, 3))
    total_balls_count = np.count_nonzero(stacks)

    return total_balls_count


def is_enemy_at_stack_bottom(stacks, stack_idx):
    if stack_idx == 5:
        return 0
    return stacks[stack_idx][0] == 2 and stacks[stack_idx][1] == 0

def is_i_at_stack_bottom(stacks, stack_idx):
    if stack_idx == 5:
        return 0
    return stacks[stack_idx][0] == 1 and stacks[stack_idx][1] == 0

def is_empty_stack(stacks, stack_idx):
    if stack_idx == 5:
        return False
    else:
        return stacks[stack_idx][0] ==0

def find_stack_with_enemy_bottom(stacks):
    candidate_stacks = []
    for idx, stack in enumerate(stacks):
        if (stack[0] == 2 or stack[1] == 2) and stack[2] == 0 and stack[1] != 0:
            candidate_stacks.append(idx)
    
    if candidate_stacks:
        return random.choice(candidate_stacks)  # 随机选择一个符合条件的栈
    else:
        return None  # 如果没有符合条件的栈，则返回None
    
def find_stack_with_i_bottom(stacks):
    candidate_stacks = []
    for idx, stack in enumerate(stacks):
        if (stack[0] == 1 or stack[1] == 1) and stack[2] == 0 and stack[1] != 0:
            candidate_stacks.append(idx)
    
    if candidate_stacks:
        return random.choice(candidate_stacks)  # 随机选择一个符合条件的栈
    else:
        return None  # 如果没有符合条件的栈，则返回None
    
def select_empty_stack(stacks):
    empty_stacks = [idx for idx, stack in enumerate(stacks) if np.all(stack == 0)]
    if not empty_stacks:
        return None  # 如果没有空栈，则返回None
    else:  
        return max(empty_stacks)
    


biao2_mapping = load_biao2_mapping("/home/rc/Projects/yolov8/yolov8/python/code/biao2.txt")


