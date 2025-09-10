
void get_bucket_state(std::vector<Ball> &&dis_coords)
{
    std::vector<int> ball_in_buckets[5];
    int i = 0;
    for(auto &ball:dis_coords)
    {
        i ++;
        for(int j = 0; j < 5; j ++)
            if( std::sqrt(
                    std::pow(Field.bucket_coord[j][0] - ball.xyz[0], 2)+
                    std::pow(Field.bucket_coord[j][1] - ball.xyz[1], 2)+
                    std::pow(Field.bucket_coord[j][2] - ball.xyz[2], 2)
                ) < BucketRadius)
            {
                ball_in_buckets[j].push_back(i);
                break;
            }
    }
    for(int j = 0; j < 5; j ++)
    {
        std::sort(
            ball_in_buckets[i].begin(),
            ball_in_buckets[i].end(), 
            [&dis_coords](int a, int b)->bool{
                return dis_coords[a].xyz[3] < dis_coords[b].xyz[3];
            }
            );
        
        for(int k = 0; j < 3; k ++)
            buckets_state[j][k] = dis_coords[ball_in_buckets[j][k]].class_id;
    }

}
