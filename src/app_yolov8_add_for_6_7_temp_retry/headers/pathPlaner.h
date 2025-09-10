// #pragma once

// 选择红球的两种策略
enum RedBallSelection {
    NEAREST_DISTANCE,       // 选择距离机器人最近的红球
    MIN_PURPLE_BALLS        // 选择机器人与红球之间紫球最少的红球
};
/**
 * @brief 根据策略选择红球
 * 
 * @param balls 球的列表
 * @param robot_coord 机器人的坐标
 * @param selection 选择红球的策略，可以是'NEAREST_DISTANSE'，也可以是'MIN_PURPLE_BALLS'
 * @param limit 判断紫球是否在机器人与红球之间的距离容限，默认为车的宽度的一半
 * @return int 返回选中红球的索引，如果没有选中则返回-1
*/
int selectRedBall(std::vector<Ball>& balls, const float (&robot_coord)[3], RedBallSelection selection = NEAREST_DISTANCE, const float& limit = robot_half_width) {
    if (balls.empty()) {
        return -1;
    }

    int targetRedBallIndex = -1;
    int iter_index = -1;
    int minPurpleBallsCount = std::numeric_limits<int>::max();
    float min_distance_to_robot = 800;
    for (auto& ball : balls) {
        iter_index ++;
        // 以红球或蓝球为目标
        if (ball.class_id != DESTINATION_COLOR_INDEX) {
            continue;
        }
        // 计算球与机器人的距离
        if (selection == NEAREST_DISTANCE){
            float distance_to_robot = std::sqrt(
            std::pow(ball.x - robot_coord[0], 2) +
            std::pow(ball.y - robot_coord[1], 2));
            // 选择最近的红球
            if (distance_to_robot < min_distance_to_robot){
                targetRedBallIndex = iter_index;
                min_distance_to_robot = distance_to_robot;
            }
        }
        // 选择与机器人之间的紫球数量最少的红球
        else if (selection == MIN_PURPLE_BALLS) {
            // 统计紫球数量
            int purpleBallsCount = 0;
            for (const auto& otherBall : balls) {
                if (otherBall.class_id != PURPLE)
                    continue;
                float purpleBallRobotDistance = std::fabs(
                                                    (otherBall.y - robot_coord[1]) * (ball.x - robot_coord[0]) -
                                                    (otherBall.x - robot_coord[0]) * (ball.y - robot_coord[1])) /
                                                (float)std::sqrt((float)(
                                                    std::pow(ball.x - robot_coord[0], 2) +
                                                    std::pow(ball.y - robot_coord[1], 2)));
                // 判断紫球是否在机器人和红球之间，默认距离容限为车宽度的一半
                if (purpleBallRobotDistance <= limit)
                    purpleBallsCount++;
            }
            // 更新最小紫球数量
            if (purpleBallsCount < minPurpleBallsCount) {
                minPurpleBallsCount = purpleBallsCount;
                targetRedBallIndex = iter_index;
            }
        }
        
    }
    printf("SelectedRedBall:%d\n", targetRedBallIndex);
    return targetRedBallIndex;
}

struct _Ball_Sort
{
    float dis;
    int index;
};

// /**
//  * @brief 计算从机器人到选定红球的路径上经过的球
//  * 
//  * @param passing_balls_index 存储路径上经过的球的索引
//  * @param balls 球的列表
//  * @param selectedRedBallIndex 选中的红球的索引
//  * @param robot_coord 机器人的坐标
// */
void FigureRobotPath(std::vector<Ball> &passing_balls_index, std::vector<Ball> &balls, const float (&robot_coord)[3])
{
    passing_balls_index.clear();
    std::vector<_Ball_Sort> _unsorted;
    int targetRedBallIndex = selectRedBall(balls, robot_coord, NEAREST_DISTANCE);
    if(targetRedBallIndex == -1)
        return ;
    float dis_targetRedBall = std::sqrt((float)(
                std::pow(balls[targetRedBallIndex].x - robot_coord[0], 2) +
                std::pow(balls[targetRedBallIndex].y - robot_coord[1], 2)));
    const auto& targetRedBall = balls[targetRedBallIndex];
    for(int i = 0; i < balls.size(); i ++){
        float dis = std::sqrt((float)(
                std::pow(balls[i].x - robot_coord[0], 2) +
                std::pow(balls[i].y - robot_coord[1], 2)));
        float dis_to_redball = std::sqrt((float)(
                std::pow(balls[i].x - balls[targetRedBallIndex].x, 2) +
                std::pow(balls[i].y - balls[targetRedBallIndex].y, 2)));
        float hori = std::fabs(
                (balls[i].y - robot_coord[1]) * (targetRedBall.x - robot_coord[0]) -
                (balls[i].x - robot_coord[0]) * (targetRedBall.y - robot_coord[1])) /
                (float)std::sqrt((float)(
                std::pow(targetRedBall.x - robot_coord[0], 2) +
                std::pow(targetRedBall.y - robot_coord[1], 2)));
        if(hori <= robot_half_width && dis <= dis_targetRedBall && dis_to_redball < dis_targetRedBall)
            _unsorted.emplace_back(_Ball_Sort{dis, i});
    };
    std::sort(_unsorted.begin(), _unsorted.end(), [](_Ball_Sort a, _Ball_Sort b){
        return a.dis > b.dis;
    });
    for(const auto &p: _unsorted)
        passing_balls_index.push_back(balls[p.index]);
}
