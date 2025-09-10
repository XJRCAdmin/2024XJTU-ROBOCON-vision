
namespace rc_convert {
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
}