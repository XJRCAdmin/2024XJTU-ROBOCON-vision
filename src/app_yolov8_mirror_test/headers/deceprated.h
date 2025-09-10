template<typename T>
struct __flag_wrapper{
    bool flag;
    T _in;
    T &operator() ()
    {
        return _in;
    }
    const T &operator() () const
    {
        return _in;
    }
};

struct UpdateUnit{
    using MemType = __flag_wrapper<Ball>;
    std::list<MemType> List;
    std::map<int, std::list<MemType>::iterator> trackid_iter;
    std::map<std::list<MemType>::iterator, int> iter_trackid;
    void pre_update()
    {
        for(auto &el: List) el.flag = false;
    }

    // update a sigle ball to the ball list
    void updateSingle(const ObjCrd &obj, CoordGenerator &CG){
        const float   &x = obj.absolute_coord[0],
                &y = obj.absolute_coord[1],
                &z = obj.absolute_coord[2];
        const int &class_id = obj.class_id;

        // judge if is the same ball according to track_id
        // 重要前提：trackid不会重复出现！！！ trackid不会重复出现！！！ trackid不会重复出现！！！ 
        auto iter = trackid_iter.find(class_id);
        if(iter != trackid_iter.end()) // found
            // replace the old ball with new info
        {
            *(iter->second) = (MemType){true, (Ball){x, y, z, obj.class_id}};
            return ;
        }
        // find if there is already been a ball
        bool flag_ = false;
        for(const auto &el: List)
            if(ball_existed(el(), x, y, z) == true)
                flag_ = true;
        if(flag_ == false){
            List.emplace_front((MemType){true, (Ball){x, y, z, obj.class_id}});
            trackid_iter[obj.track_id] = List.begin();
            iter_trackid[List.begin()] = obj.track_id;
        }
    }
    
    // check the ground to see in the camera's sight if all the ball are existed
    // balls that recently updated will not be checked
    void delOld(CoordGenerator &CG)
    {
        for(auto iter = List.begin(); iter != List.end();)
            // if it was not updated in the last loop 
            if(iter->flag == false)
            {
                // del it, when the current sight should include it while actually not
                if(included_in_sight((*iter)(), CG) == false)
                {
                    bool _flag = true;
                    for(const auto &obj: CG.CoordinFrame)
                    {
                        if(ball_existed((*iter)(), obj.absolute_coord[0],obj.absolute_coord[1],obj.absolute_coord[2]) == true)
                        {
                            _flag = false;
                            break;
                        }
                    }
                    if(_flag == true){
                        iter = List.erase(iter);
                        trackid_iter.erase(iter_trackid[iter]);
                        iter_trackid.erase(iter);
                    }
                    else
                        ++ iter;
                }
            }
    }
};

namespace FieldSpaceSensor{
    UpdateUnit groundBalls;
    UpdateUnit bucketBalls[5];
    unsigned int buckets_state[5][3] = {};
    FieldInfo Field;
    
    void loadFieldInfo(const FieldInfo &fieldinfo)
    {
        Field = fieldinfo;
    }
    
    // std::vector<Ball> &get_roundBalls(){
        // return groundBalls.List();
    // }

    void update(CoordGenerator &CG)
    {
        std::vector<ObjCrd> &CoordinFrame = CG.CoordinFrame;
        groundBalls.pre_update();
        for(const auto &obj: CoordinFrame){
            const float &x = obj.absolute_coord[0],
                    &y = obj.absolute_coord[1],
                    &z = obj.absolute_coord[2];
            // if the ball is on the ground
            if(x <= 0 && x >= Field.ground_area_xy[0]
            && y >= 0 && y <= Field.ground_area_xy[1])
            // update the groundBalls
            {
                groundBalls.updateSingle(obj, CG);
            }
            else{
                // judge if the ball is in the bucket
                for(int i = 0; i < 5; i ++)
                {
                    // if inside update the state
                    if(std::sqrt(
                        std::pow(Field.bucket_coord[i][0] - x, 2)+
                        std::pow(Field.bucket_coord[i][1] - y, 2)
                    ) < BucketRadius
                    && z <= BucketHeight && z >= 0)
                    // inside bucket[i]
                    {
                        bucketBalls[i].updateSingle(obj, CG);
                    }
                }
            }
        }
        groundBalls.delOld(CG);
    }

    void update_bucket_state()
    {
        for(int i = 0; i < 5; i ++)
        {
            std::sort(
                bucketBalls[i].List.begin(),
                bucketBalls[i].List.end(),
                [](auto a, auto b){
                    return a().z < b().z;
                }
            );
            int j = 0;
            for(const auto& el: bucketBalls[i].List){
                buckets_state[i][j] = el().class_id;
                ++ j;
            }
        }
    }

    std::string export_bucket_state()
    {
        update_bucket_state();
        std::string result;
        for(int i = 0; i < 5; i ++){
            for(int j = 0; j < 3; j ++)
                result += std::to_string(buckets_state[i][j]);
            result += "+";
        }
        result += "0+0+0+0+0+1+1.2+1.33+1.666";
        return result;
    }
};

