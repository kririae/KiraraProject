#include "flux/Core/MathUtils.h"

#include <Eigen/Geometry>
#include <Eigen/LU>

namespace flux {
std::array<float, 12> makeInvertible(std::array<float, 12> const &transform) {
    auto result = transform;
    Eigen::Map<Eigen::Matrix<float, 3, 4, Eigen::RowMajor>> matrix{result.data()};
    Eigen::Matrix3f const linear{matrix.leftCols<3>()};
    if (linear.determinant() != 0.0F)
        return transform;

    // Each column of the cofactors is normal to the plane that the transform flattens space onto.
    Eigen::Matrix3f cofactors;
    cofactors << linear.col(1).cross(linear.col(2)), linear.col(2).cross(linear.col(0)),
        linear.col(0).cross(linear.col(1));
    matrix.leftCols<3>() += 1.0e-5F * linear.norm() * cofactors.normalized();
    return result;
}
} // namespace flux
