#include "legged_control_loop/periodic_loop.hpp"

#include <time.h>

#include <algorithm>
#include <cerrno>
#include <cmath>

namespace legged {
namespace {

constexpr std::int64_t kNsPerSecond = 1'000'000'000;

void sleep_until_ns(std::int64_t t) {
  const timespec ts{static_cast<time_t>(t / kNsPerSecond), static_cast<long>(t % kNsPerSecond)};
  // An absolute wake-up time keeps the schedule exact: the length of one cycle never shifts the next one.
  while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
  }
}

}  // namespace

std::int64_t PeriodicLoop::now_ns() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<std::int64_t>(ts.tv_sec) * kNsPerSecond + ts.tv_nsec;
}

PeriodicLoop::PeriodicLoop(std::int64_t period_ns, std::uint64_t max_cycles, Overrun overrun)
    : period_ns_(period_ns), max_cycles_(max_cycles), overrun_(overrun) {
  log_.resize(max_cycles);  // touch every page now, so that the loop does not take page faults for its log
  log_.clear();
}

void PeriodicLoop::run(std::int64_t start_ns, const std::atomic<bool>& stop, const std::function<void(std::uint64_t)>& work) {
  std::uint64_t slot = 0;
  while (slot < max_cycles_ && !stop.load(std::memory_order_relaxed)) {
    const std::int64_t scheduled = start_ns + static_cast<std::int64_t>(slot) * period_ns_;
    const std::int64_t deadline = scheduled + period_ns_;
    sleep_until_ns(scheduled);
    const std::int64_t woke = now_ns();
    work(slot);
    const std::int64_t done = now_ns();
    log_.push_back({woke - scheduled, done - woke, scheduled});
    ++scheduled_;
    ++slot;
    if (done > deadline) ++late_;
    if (done > deadline && overrun_ == Overrun::kSkip) {
      // First slot whose scheduled start is not in the past.
      const auto next = static_cast<std::uint64_t>((done - start_ns + period_ns_ - 1) / period_ns_);
      const std::uint64_t end = std::min(next, max_cycles_);
      if (end > slot) {
        skipped_ += end - slot;
        scheduled_ += end - slot;
        slot = end;
      }
    }
    live_scheduled_.store(scheduled_, std::memory_order_relaxed);
    live_missed_.store(late_ + skipped_, std::memory_order_relaxed);
  }
}

Percentiles percentiles_us(std::vector<std::int64_t> v) {
  if (v.empty()) return {};
  std::sort(v.begin(), v.end());
  const auto at = [&v](double p) {
    const auto rank = static_cast<std::size_t>(std::ceil(p * static_cast<double>(v.size())));
    return static_cast<double>(v[std::max<std::size_t>(rank, 1) - 1]) * 1e-3;
  };
  return {at(0.5), at(0.99), at(0.999), static_cast<double>(v.back()) * 1e-3};
}

TimingReport PeriodicLoop::report() const {
  TimingLog all;
  all.add(*this);
  return all.report();
}

void TimingLog::add(const PeriodicLoop& loop) {
  scheduled_ += loop.scheduled_;
  missed_ += loop.late_ + loop.skipped_;
  skipped_ += loop.skipped_;
  timespec wall{};
  clock_gettime(CLOCK_REALTIME, &wall);
  const std::int64_t to_unix = static_cast<std::int64_t>(wall.tv_sec) * kNsPerSecond + wall.tv_nsec - PeriodicLoop::now_ns();
  for (const CycleRecord& r : loop.log_) {
    if (r.wake_delay_ns + r.work_ns > loop.period_ns_) late_at_.push_back(static_cast<double>(r.scheduled_ns + to_unix) * 1e-9);
    jitter_.push_back(r.wake_delay_ns);
    work_.push_back(r.work_ns);
  }
}

TimingReport TimingLog::report() const { return {scheduled_, missed_, skipped_, percentiles_us(jitter_), percentiles_us(work_), late_at_}; }

}  // namespace legged
