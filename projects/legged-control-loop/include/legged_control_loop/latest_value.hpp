// Lock-free hand-over of the newest value from one writer thread to one reader thread (triple buffer).
//
// The writer never waits for the reader and the reader never waits for the writer. A slow reader skips values
// instead of falling behind, which is what a control loop wants: an old state is worth less than the newest one.
#pragma once

#include <array>
#include <atomic>
#include <type_traits>

namespace legged {

template <typename T>
class LatestValue {
 public:
  explicit LatestValue(const T& initial = T{}) : slots_{initial, initial, initial} {}

  // Writer thread only.
  void write(const T& value) {
    slots_[back_] = value;
    // Publish the back slot and take whatever slot was in the middle.
    back_ = middle_.exchange(back_ | kFresh, std::memory_order_acq_rel) & kIndex;
  }

  // Reader thread only. The reference stays valid until the next read().
  const T& read() {
    if (middle_.load(std::memory_order_relaxed) & kFresh) {
      front_ = middle_.exchange(front_, std::memory_order_acq_rel) & kIndex;
    }
    return slots_[front_];
  }

 private:
  static constexpr unsigned kFresh = 4, kIndex = 3;
  std::array<T, 3> slots_;
  std::atomic<unsigned> middle_{1};
  unsigned back_ = 0;   // owned by the writer
  unsigned front_ = 2;  // owned by the reader
};

}  // namespace legged
