#pragma once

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
int selectRedBall(std::vector<Ball>& balls, const float (&robot_coord)[2], RedBallSelection selection = NEAREST_DISTANCE, const float& limit = robot_half_width) {
    if (balls.empty()) {
        return -1;
    }

    Ball selectedRedBall = balls[0];
    int selectedRedBallindex = -1, iter_index = -1;
    int minPurpleBallsCount = std::numeric_limits<int>::max();
    float min_distance_to_robot = std::numeric_limits<float>::max();
    for (auto& ball : balls) {
        iter_index ++; 
        // 以红球为目标
        if (ball.class_id != 2) {
            continue;
        }
        // 计算球与机器人的距离
        if (selection == NEAREST_DISTANCE){
            float distance_to_robot = std::sqrt(
            std::pow(ball.x - robot_coord[0], 2) +
            std::pow(ball.y - robot_coord[1], 2));
            // 选择最近的红球
            if (distance_to_robot < min_distance_to_robot){
                selectedRedBall = ball;
                selectedRedBallindex = iter_index;
            }
        }     
        // 选择与机器人之间的紫球数量最少的红球
        if (selection == MIN_PURPLE_BALLS) {
            // 统计紫球数量
            int purpleBallsCount = 0;
            for (const auto& otherBall : balls) {
                if (otherBall.class_id != 1)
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
                selectedRedBall = ball;
                selectedRedBallindex = iter_index;
            }
        }
    }
    printf("SelectedRedBall:%d\n", selectedRedBallindex);
    return selectedRedBallindex;
}

/**
 * @brief 计算从机器人到选定红球的路径上经过的球
 * 
 * @param passing_balls_index 存储路径上经过的球的索引
 * @param balls 球的列表
 * @param selectedRedBallIndex 选中的红球的索引
 * @param robot_coord 机器人的坐标
*/
void FigureRobotPath(std::vector<Ball> &passing_balls_index, std::vector<Ball> &balls, int selectedRedBallIndex, float robot_coord[2])
{
    passing_balls_index.clear();
    if(selectedRedBallIndex == -1)
        return ;
    float ball_pos[2] = {balls[selectedRedBallIndex].x, balls[selectedRedBallIndex].y}, t_ball_pos[2], t2_ball_pos[2];
    float v[] = {ball_pos[0] - robot_coord[0], ball_pos[1] - robot_coord[1]};
    auto Pd = [&](float xy[2])->bool{
        float v2[] = {xy[0] - robot_coord[0], xy[1] - robot_coord[1]};
        float dis = std::abs(v2[0] * v[1] - v2[1] * v[0]);
        return dis < robot_half_width;
    };
    for(int i = 0; i < balls.size(); i ++){
        t_ball_pos[0] = balls[i].x;
        t_ball_pos[1] = balls[i].y;
        if(Pd(t_ball_pos))
            passing_balls_index.push_back(balls[i]);
    }
    std::sort(passing_balls_index.begin(), 
        passing_balls_index.end(),
        [&](Ball a, Ball b){
            t_ball_pos[0] = a.x;
            t_ball_pos[1] = a.y;
            t2_ball_pos[0] = b.x;
            t2_ball_pos[1] = b.y;
            return std::pow((robot_coord[0] - t_ball_pos[0]), 2)+ std::pow((robot_coord[1] - t_ball_pos[1]), 2) >
                   std::pow((robot_coord[0] - t2_ball_pos[0]), 2)+ std::pow((robot_coord[1] - t2_ball_pos[1]), 2) ;
        });
}
