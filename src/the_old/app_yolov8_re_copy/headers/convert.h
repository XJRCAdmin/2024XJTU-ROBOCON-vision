
namespace Tran{
	Eigen::Vector3d convert(Eigen::Vector3d &cameraPosition, Eigen::Vector3d &cameraPoint, float angle[3], bool isReverse) 
	{
		Eigen::AngleAxisd rotation_vector1(angle[0], Eigen::Vector3d(1, 0, 0));
		Eigen::AngleAxisd rotation_vector2(angle[1], Eigen::Vector3d(0, 1, 0));
		Eigen::AngleAxisd rotation_vector3(angle[2], Eigen::Vector3d(0, 0, 1));

		Eigen::Matrix3d rotation_matrix1 = rotation_vector1.matrix();
		Eigen::Matrix3d rotation_matrix2 = rotation_vector2.matrix();
		Eigen::Matrix3d rotation_matrix3 = rotation_vector3.matrix();

		if (isReverse == 1)
		{
			rotation_matrix1 = rotation_matrix1.inverse();
			rotation_matrix2 = rotation_matrix2.inverse();
			rotation_matrix3 = rotation_matrix3.inverse();
			return rotation_matrix3 * rotation_matrix2 * rotation_matrix1 * (cameraPoint - cameraPosition);
		}
	
		return rotation_matrix3 * rotation_matrix2 * rotation_matrix1 * cameraPoint + cameraPosition;
	}
	
	void tran(std::vector<Dis_Coord> &coords, float robot_coord[2], float robot_toward, bool is_front=true)
	{
		CameraOnRobotInfo CurCam = is_front ? FrontCam : BackCam;
		Eigen::Vector3d total_coord(CurCam.camera_coord[0]+robot_coord[0], CurCam.camera_coord[1]+robot_coord[1], CurCam.camera_coord[2]);
		float total_toward[3] = {-CurCam.camera_toward[0], 0, -CurCam.camera_toward[2]-robot_toward};
		for(auto &p:coords){
			Eigen::Vector3d relative_coord(p.relative_coord[0], p.relative_coord[1], p.relative_coord[2]);
			Eigen::Vector3d world_coord = rc_convert::convert(total_coord, relative_coord, total_toward, 0);
			p.absolute_coord[0] = world_coord.x();
			p.absolute_coord[1] = world_coord.y();
			p.absolute_coord[2] = world_coord.z();
		}
	}
	// 会受到地图左右侧的影响
    void tranXYZ2XY(float xyz[3], float xy[2]){
		xy[1] = xyz[1];
		xy[0] = xyz[0];
		// if(xyz[0] <= Field.slope_lrtb[0])
		// 	xy[0] = xyz[0];
		// if(xyz[0] <= Field.slope_lrtb[1] && xyz[0] > Field.slope_lrtb[0])
		// 	xy[0] = xyz[0] * 2 + Field.slope_lrtb[0];
		// if( xyz[0] > Field.slope_lrtb[1])
		// 	xy[0] = xyz[0] - Field.slope_lrtb[0] + Field.slope_lrtb[1];
    }
    void tranXY2XYZ(float xy[2], float xyz[3]){
		float right = (Field.slope_lrtb[1] - Field.slope_lrtb[0]) / 2 + Field.slope_lrtb[0];
		xyz[1] = xy[1];
		xyz[0] = xy[0];
		// if(xy[0] <= Field.slope_lrtb[0])
		// 	xyz[0] = xy[0],
		// 	xyz[2] = 0;
		// if(xyz[0] <= right && xyz[0] > Field.slope_lrtb[0])
		// 	xyz[0] = (xy[0] - Field.slope_lrtb[0]) / 2 + Field.slope_lrtb[0],
		// 	xyz[2] = (xy[0] - Field.slope_lrtb[0]) / 10;
		// if(xyz[0] > right)
		// 	xyz[0] = xy[0] - Field.slope_lrtb[0] / 2,
		// 	xyz[2] = 0.2;
    }
};
