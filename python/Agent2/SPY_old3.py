import numpy as np
import random

def empty_stack_state(stacks):
    empty_stacks = [idx for idx, stack in enumerate(stacks) if np.all(stack == 0)]
    if not empty_stacks:
        return False
    else:  
        return True
    
def count_zero_positions(stacks):
    bottom_zeros = np.sum(stacks[:, 0] == 0)
    middle_zeros = np.sum(stacks[:, 1] == 0) 
    bottom_to = np.sum(stacks[:, 0] == 2) 
    return bottom_zeros, middle_zeros, bottom_to
    
def empty_stack_idx(stacks, n_idx):
    empty_stacks = [idx for idx, stack in enumerate(stacks) if np.all(stack == 0)]
    remaining_empty_stacks = [idx for idx in empty_stacks if idx not in n_idx]
    if remaining_empty_stacks:
        return random.choice(remaining_empty_stacks)
    else:
        return False
def is_empty_stack(stacks, stack_idx):
    if stack_idx == 5:
        return False
    else:
        return stacks[stack_idx][0] ==0
    
def is_i_at_stack_bottom(stacks, stack_idx):
    if stack_idx == 5:
        return 0
    return stacks[stack_idx][0] == 1 and stacks[stack_idx][1] == 0

def is_to_at_stack_bottom(stacks, stack_idx):
    if stack_idx == 5:
        return 0
    return stacks[stack_idx][0] == 2 and stacks[stack_idx][1] == 0

def find_stack_will_loss(stacks):
    candidate_stacks = []
    for idx, stack in enumerate(stacks):
        if stack[0] != 0 and stack[2] == 0 and stack[1] != 0:
            candidate_stacks.append(idx)
    
    if candidate_stacks:
        return random.choice(candidate_stacks)  # 随机选择一个符合条件的栈
    else:
        return None  # 如果没有符合条件的栈，则返回None
    
def find_stack_with_base_one(stacks):
    candidate_stacks = []
    for idx, stack in enumerate(stacks):
        if stack[0] == 1 and stack[1] == 0:
            candidate_stacks.append(idx)
    
    if candidate_stacks:
        return random.choice(candidate_stacks)  # 随机选择一个符合条件的栈
    else:
        return None  # 如果没有符合条件的栈，则返回None

class SPY(object):
    def __init__(self, action, n_idx, state, device):
        self.state = state
        self.action = action
        self.device = device
        self.n_idx = n_idx

    def run(self):
        stacks = self.state[:15].reshape((5, 3))
        pms = self.state[23]
        b_zero, m_zero, b_to = count_zero_positions(stacks)
        player1_dominance_count = 0
        player2_dominance_count = 0
        for stack in stacks:
            if np.all(stack != 0):
                player1_count = np.count_nonzero(stack == 1)
                player2_count = np.count_nonzero(stack == 2)
                if stack[-1] == 1 and player1_count >= 2:
                    player1_dominance_count += 1
                if stack[-1] == 2 and player2_count >= 2:
                    player2_dominance_count += 1
        ball_count = self.Count()
        toc = self.Count2()
        die = False
        if toc == 0 and b_zero<=2:
            die = True
        ugency = find_stack_will_loss(stacks)
        pend = find_stack_with_base_one(stacks)
        if ball_count >= 5 and ball_count <= 13 and b_zero == 0 and m_zero >= 3 and b_to >= 2 and pms == 0:
            print('劣势逃避!')
            self.action = 5
        if (ball_count >= 5 and b_zero == 0 and b_to >= 1 and pend is not None and self.action != 5) or (die and pend is not None):
            print('将就一下..')
            self.action = pend
        if not is_empty_stack(stacks, self.action) and empty_stack_state(stacks) and not die:
            if empty_stack_idx(stacks, self.n_idx) is not False:
                print('force empty stack')
                self.action = empty_stack_idx(stacks, self.n_idx)
        if ball_count >= 10 and player1_dominance_count == 2 and self.action != 5 and is_i_at_stack_bottom(stacks, self.action) and pms == 0:
                print('We gonna win,force waiting ...')
                self.action = 5
        if player2_dominance_count == 2 and is_to_at_stack_bottom(stacks, self.action) and pms == 0:
            print('We gonna loss,fuck!')
            self.action = 5
        if ball_count >= 6 and player2_dominance_count == 2 and ugency is not None:
            print('we gonna loss,fuck!')
            self.action = ugency
        if ugency != None:
            if self.action != ugency:
                print('中途的封锁')
                self.action = ugency

        return self.action 
    
    def Count(self):
        stacks = self.state[:15].reshape((5, 3))
        total_balls_count = np.count_nonzero(stacks)
        return total_balls_count
    
    def Count2(self):
        stacks = self.state[:15].reshape((5, 3))
        count_twos = np.sum(stacks == 2)
        return count_twos
    
    
