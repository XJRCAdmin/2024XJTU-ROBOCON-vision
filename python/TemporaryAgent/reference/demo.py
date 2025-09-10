import numpy as np

def count_zero_positions(stacks):
    stacks = stacks.reshape((5, 3))  # 确保输入的shape是(5, 3)
    bottom_zeros = np.sum(stacks[:, 0] == 0)  # 统计栈底为0的个数
    middle_zeros = np.sum(stacks[:, 1] == 0)  # 统计中间格为0的个数
    return bottom_zeros, middle_zeros

# 示例使用
state = np.array([0, 1, 2, 0, 4, 0, 6, 7, 8, 9, 0, 11, 12, 13, 0])  # 示例数据
result = count_zero_positions(state)
print("栈底为0的栈的个数:", result[0])
print("中间格为0的栈的个数:", result[1])

