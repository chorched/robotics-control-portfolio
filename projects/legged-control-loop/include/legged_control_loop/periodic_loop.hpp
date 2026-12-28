// Fixed-rate loop on the monotonic clock, with a record of every cycle.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <vector>

namespace legged {

// What to do when a cycle ends after the next one should have started.
enum class Overrun {
  kSkip,     // drop the missed slots and wait for the next one: controllers, where old work is useless
  kCatchUp,  // run the late cycles at once: physics, so that simulated time does not drift from the wall clock
};

struct CycleRecord {
  std::int64_t wake_delay_ns;  // actual wake-up minus scheduled start (jitter)
  std::int64_t work_ns;        // time spent in the callback
  std::int64_t scheduled_ns;   // scheduled start, monotonic clock
};

struct Percentiles {
  double p50, p99, p999, max;  // [us]
};

struct TimingReport {
  std::uint64_t scheduled = 0;  // slots that should have run, including skipped ones
  std::uint64_t missed = 0;     // finished after their deadline, or skipped
  std::uint64_t skipped = 0;
  Percentiles jitter{}, work{};
  std::vector<double> late_at;  // scheduled start of every cycle that finished late, Unix time [s]
  double miss_rate() const { return scheduled ? static_cast<double>(missed) / static_cast<double>(scheduled) : 0.0; }
};

class PeriodicLoop;

// Cycles of one or more finished loops, for one report over all of them.
class TimingLog {
 public:
  void add(const PeriodicLoop& loop);
  TimingReport report() const;

 private:
  std::uint64_t scheduled_ = 0, missed_ = 0, skipped_ = 0;
  std::vector<std::int64_t> jitter_, work_;
  std::vector<double> late_at_;
};

class PeriodicLoop {
 public:
  // All memory for the log is allocated here, so that the loop itself does not allocate.
  PeriodicLoop(std::int64_t period_ns, std::uint64_t max_cycles, Overrun overrun);

  // Calls work(slot) once per period, starting at start_ns (see now_ns), until stop is set or max_cycles slots have passed.
  void run(std::int64_t start_ns, const std::atomic<bool>& stop, const std::function<void(std::uint64_t)>& work);

  // Call after run() has returned.
  TimingReport report() const;
  const std::vector<CycleRecord>& log() const { return log_; }
  // Counters that any thread may read while the loop runs.
  std::uint64_t live_scheduled() const { return live_scheduled_.load(std::memory_order_relaxed); }
  std::uint64_t live_missed() const { return live_missed_.load(std::memory_order_relaxed); }

  static std::int64_t now_ns();

 private:
  friend class TimingLog;
  std::int64_t period_ns_;
  std::uint64_t max_cycles_;
  Overrun overrun_;
  std::vector<CycleRecord> log_;
  std::uint64_t scheduled_ = 0, late_ = 0, skipped_ = 0;
  std::atomic<std::uint64_t> live_scheduled_{0}, live_missed_{0};
};

// Percentiles of values given in nanoseconds, returned in microseconds (nearest rank).
Percentiles percentiles_us(std::vector<std::int64_t> values_ns);

}  // namespace legged
