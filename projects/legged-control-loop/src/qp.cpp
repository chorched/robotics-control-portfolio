#include "legged_control_loop/qp.hpp"

#include <api.h>
#include <utils.h>

#include <vector>

namespace legged {

struct DenseQp::Solver {
  DAQPSettings settings{};
  DAQPWorkspace work{};
  DAQPProblem problem{};
  std::vector<int> sense;
  bool ready = false;

  void release() {
    if (!ready) return;
    work.settings = nullptr;  // ours, not to be freed
    free_daqp_workspace(&work);
    free_daqp_ldp(&work);
    work = {};
    ready = false;
  }
  ~Solver() { release(); }
};

DenseQp::DenseQp(int n, int rows, int equalities)
    : H(RowMatrix::Zero(n, n)),
      A(RowMatrix::Zero(rows, n)),
      g(Eigen::VectorXd::Zero(n)),
      lb(Eigen::VectorXd::Constant(n + rows, -kInf)),
      ub(Eigen::VectorXd::Constant(n + rows, kInf)),
      solver_(std::make_unique<Solver>()),
      x_(Eigen::VectorXd::Zero(n)) {
  Solver& s = *solver_;
  daqp_default_settings(&s.settings);
  s.settings.eq_reduction = DAQP_EQ_REDUCTION_OFF;  // both would allocate in every call
  s.settings.presolve = 0;
  s.sense.assign(static_cast<std::size_t>(n + rows), 0);
  for (int i = 0; i < equalities; ++i) s.sense[static_cast<std::size_t>(n + i)] = DAQP_ACTIVE | DAQP_IMMUTABLE;
  s.problem.n = n;
  s.problem.m = n + rows;
  s.problem.ms = n;
  s.problem.H = H.data();
  s.problem.f = g.data();
  s.problem.A = A.data();
  s.problem.bupper = ub.data();
  s.problem.blower = lb.data();
  s.problem.sense = s.sense.data();
}

DenseQp::~DenseQp() = default;

bool DenseQp::solve() {
  Solver& s = *solver_;
  if (!s.ready) {
    s.work = {};
    s.work.settings = &s.settings;
    if (setup_daqp(&s.problem, &s.work, nullptr) < 0) return false;  // has freed the workspace
    s.ready = true;
  } else {
    constexpr int kAll = DAQP_UPDATE_Rinv | DAQP_UPDATE_M | DAQP_UPDATE_v | DAQP_UPDATE_d | DAQP_UPDATE_sense;
    if (daqp_update_ldp(kAll, &s.work, &s.problem) < 0) return false;
  }
  DAQPResult r{};
  r.x = x_.data();
  daqp_solve(&r, &s.work);
  return r.exitflag > 0 && x_.allFinite();
}

}  // namespace legged
