// Dense convex QP of a fixed size: min 1/2 x'Hx + g'x  s.t.  lb <= [x; A x] <= ub. Solver: DAQP (dual active set).
#pragma once

#include <Eigen/Dense>
#include <memory>

namespace legged {

class DenseQp {
 public:
  using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  static constexpr double kInf = 1e30;

  // The first `equalities` rows of A are equality constraints: give them equal bounds.
  DenseQp(int variables, int rows, int equalities = 0);
  ~DenseQp();
  DenseQp(const DenseQp&) = delete;
  DenseQp& operator=(const DenseQp&) = delete;

  // Fill these before solve(). H must be positive definite, and full, not only one triangle.
  RowMatrix H, A;
  Eigen::VectorXd g, lb, ub;  // lb and ub: first the variables, then the rows of A

  // Starts from an empty active set, so the result does not depend on earlier calls. Allocates memory in the first
  // call only. Returns false if there is no solution; x() is then meaningless.
  bool solve();
  const Eigen::VectorXd& x() const { return x_; }

 private:
  struct Solver;
  std::unique_ptr<Solver> solver_;
  Eigen::VectorXd x_;
};

}  // namespace legged
