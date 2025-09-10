import pygame
import sys
import numpy as np
import time

# 初始化pygame
pygame.init()

# 设置屏幕大小
screen_width = 400
screen_height = 300
screen = pygame.display.set_mode((screen_width, screen_height))

# 设置颜色
background_color = (255, 255, 255)  # 白色
rectangle_color = (0, 0, 0)  # 黑色
circle_color = (255, 0, 0)  # 红色
text_color = (0, 0, 0)  # 黑色（用于文字）

# 设置栈的属性
stacks_count = 5  # 栈的数量
square_size = 30  # 正方形的边长
stack_space = 5  # 正方形之间的间距

# 初始化状态数组
state = np.zeros(stacks_count * 3, dtype=int)

def init_game():
    """初始化游戏状态"""
    return np.zeros(stacks_count * 3, dtype=int)

def wait_for_start():
    """等待开始游戏，并显示提示信息"""
    waiting = True
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_s:
                    waiting = False
        
        # 填充背景
        screen.fill(background_color)
        
        # 显示提示信息
        start_text = font.render('Press S to Start Game', True, text_color)
        text_rect = start_text.get_rect(center=(screen_width / 2, screen_height / 2))
        screen.blit(start_text, text_rect)
        
        # 更新屏幕以显示提示信息
        pygame.display.flip()

# 在主程序中调用 wait_for_start() 函数
# wait_for_start()
        
# 添加一个用于跟踪手臂空间中球的存在的数组和一个时间戳数组
arm_space_state = np.zeros(stacks_count, dtype=int)  # 手臂空间中球的状态，0表示空，1表示有球



def draw_arm_space(filled_index=None):
    """在屏幕上绘制手臂空间的空心或实心正方形

    Args:
    filled_index (int, optional): 如果提供，这个参数指定的手臂空间方格将被绘制为实心的。应为1到5之间的数字，对应屏幕上的手臂空间方格。如果为None，所有方格均绘制为空心。
    """
    for i in range(stacks_count):
        if filled_index is not None and filled_index - 1 == i:
            # 绘制实心方格
            pygame.draw.rect(screen, rectangle_color, pygame.Rect(stack_positions[i][0], stack_positions[i][1] - 4 * (square_size + stack_space), square_size, square_size))
        else:
            # 绘制空心方格
            pygame.draw.rect(screen, rectangle_color, pygame.Rect(stack_positions[i][0], stack_positions[i][1] - 4 * (square_size + stack_space), square_size, square_size), 2)  # 2是线宽
        time.sleep(1.0)




def game_over_screen():
    """游戏结束画面，等待用户输入"""
    screen.fill(background_color)
    over_text = font.render('Game Over! Press 1 to restart, 2 to quit.', True, text_color)
    screen.blit(over_text, (screen_width // 2 - over_text.get_width() // 2, screen_height // 2 - over_text.get_height() // 2))
    pygame.display.flip()

    waiting = True
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_1:
                    return True  # Restart game
                elif event.key == pygame.K_2:
                    pygame.quit()
                    sys.exit()

# 计算栈的位置，使得它们在屏幕上等距排列
stack_positions = [(i * (square_size + stack_space), screen_height - square_size - stack_space) for i in range(stacks_count)]

# 设置字体
font = pygame.font.Font(None, 24)

# 游戏主循环
running = True
miss_message = False

wait_for_start()
while running:
    
    stack_index = None
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if pygame.K_1 <= event.key <= pygame.K_5:
                stack_index = event.key - pygame.K_1  # 从0开始的栈索引
                # 找到要更新的state数组的索引位置
                
                for i in range(3):
                    if state[stack_index * 3 + i] == 0:
                        state[stack_index * 3 + i] = 1
                        break
                else:
                    # 如果循环没有提前退出，则所有位置都已经填满，显示提示信息
                    miss_message = True
                    continue  # 跳过后续的圆绘制代码
                miss_message = False

    # 渲染状态文本
    state_text = 'state = ' + ' '.join(map(str, state))
    state_surface = font.render(state_text, True, text_color)
    
    # 填充背景
    screen.fill(background_color)

    # 画栈
    for i in range(stacks_count):
        for j in range(3):
            pygame.draw.rect(screen, rectangle_color, pygame.Rect(stack_positions[i][0], stack_positions[i][1] - j * (square_size + stack_space), square_size, square_size))
    
    filled_armspace_index = None
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if pygame.K_1 <= event.key <= pygame.K_5:
                # 更新filled_armspace_index变量以反映当前应该被填充的armspace
                filled_armspace_index = event.key - pygame.K_1 + 1  # 从1开始的索引

    # 将draw_arm_space函数调用移动到适当的位置，以便它在每次屏幕更新时根据filled_armspace_index的值绘制armspace
    draw_arm_space(filled_index=filled_armspace_index)
    # 画圆
    for i in range(stacks_count):
        for j in range(3):
            if state[i * 3 + j] == 1:
                # 计算圆心位置
                circle_center_x = stack_positions[i][0] + square_size / 2
                circle_center_y = stack_positions[i][1] - j * (square_size + stack_space) + square_size / 2
                pygame.draw.circle(screen, circle_color, (circle_center_x, circle_center_y), square_size // 2)


    # 显示提示信息
    if miss_message:
        miss_surface = font.render('You miss a ball', True, text_color)
        screen.blit(miss_surface, (50, 10))

    if np.count_nonzero(state) == len(state):
        print("Game Over")
        if game_over_screen():
            state = init_game()  # 重置游戏状态并重新开始
            miss_message = False
            continue
        else:
            break  # 退出主循环

    # 显示状态文本
    screen.blit(state_surface, (screen_width // 2 - state_surface.get_width() // 2, screen_height // 2 - state_surface.get_height() // 2))

    # 更新屏幕
    pygame.display.flip()

pygame.quit()
sys.exit()
