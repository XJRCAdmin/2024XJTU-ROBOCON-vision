#pragma once
#include <math.h>
#include <eigen3/Eigen/Dense>
#define PI 3.1415926

namespace rc_convert {
	// cameraPosition: coordinates of camera's position
	// cameraPoint: coordinates of objection in camera system
	// angle[3]: 
		// The angle at which the camera coordinate system can be parallel to the world coordinate system; 
		// after rotating the angle around the x, y, and z axes (in xyz order) respectively;
	// isReverse: Conversion direction: 
		// 1: world to camera
		// 0: camera to world
		// (default is 0)
	Eigen::Vector3d convert(Eigen::Vector3d &cameraPosition, Eigen::Vector3d &cameraPoint, float angle[3],bool isReverse = 0);
};

namespace rc_convert {
	Eigen::Vector3d convert(Eigen::Vector3d &cameraPosition, Eigen::Vector3d &cameraPoint, float angle[3],bool isReverse) 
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
}


struct para_convert
{
	float camera_points[3];	// camera_position, 3D coordinates(mm)
	float angles[3];		// transform angles ,2 angles(rad); 1st is yaw angle, 2nd is pitch angle
	float R;				// (mm)
};
