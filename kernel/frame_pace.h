// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace idroid {

// The guest requests a refresh. Keep a steady number of extra refreshes when
// delivery repeatedly misses it. A reduction costs a picture, so demand more
// evidence to reduce than to raise. All calls are under the frame-info lock.
// Times are CLOCK_MONOTONIC nanoseconds. Zero denotes a missing timestamp.
class FramePace {
 public:
  static constexpr uint64_t kWayNs = 2 * (1000000000ull / 60);
  static constexpr uint32_t kDeepest = 7;

  static uint32_t most(uint64_t period) {
    if (!period) return 0;
    const uint64_t whole = (kWayNs + period / 8) / period;
    return whole < 2 ? 0 : static_cast<uint32_t>(std::min<uint64_t>(whole - 1, kDeepest));
  }

  // Retain the target as it was at issue. Feedback can arrive several swaps
  // later, after a phase change, or after a different queue depth was chosen.
  uint64_t not_before(uint32_t swap, uint64_t asked, uint64_t given, uint64_t lead, uint64_t period,
                      bool desktop = false) {
    if (!period || !asked || !lead) return 0;
    if (period != period_ || given < given_ || given - given_ >= 120 * period) {
      *this = {};
      period_ = period;
    }
    // WindowServer can request just 30-60 pictures/s on a 90-120 Hz panel.
    // Repeatedly missing its original deadline then says little about the
    // benefit of queueing extra pictures. Detect skipped *requested* beats,
    // independent of delivery jitter, dropped feedback or the chosen depth.
    const bool gap = given_ && given - given_ >= 4 * period;
    desktop_ = desktop;
    if (desktop && asked_ && asked > asked_ && asked - asked_ < 8 * period && !gap) {
      gaps_ = ((gaps_ << 1) | unsigned(asked - asked_ >= period + period / 2)) & 63u;
      const bool sparse = gaps_ && on_time_ && steady_ >= int(kVotes) && issued_ - last_seq_ < kVotes &&
                          (sparse_ || __builtin_popcount(gaps_) >= 3);
      if (sparse != sparse_) clear_votes();
      sparse_ = sparse;
    } else {
      if (sparse_) clear_votes();
      gaps_ = 0;
      sparse_ = false;
    }
    asked_ = asked;
    if (gap) {
      steady_ = 0;
      have_ready_ = false;
      // A gap is a cheap opportunity to step down, but only if several
      // preceding frames had room and the earlier target clears the previous
      // swap's target. Idling alone says nothing about load.
      if (later_ && spare_ >= 4 &&
          (!last_target_ || asked + (later_ - 1) * period + period / 4 >= last_target_ + period))
        --later_;
      clear_votes();
      for (auto& f : pending_) f = {};
      last_seq_ = issued_;
    } else if (later_ && (sparse_ || spare_ >= 16 || (desktop && period <= 12000000 && measured_spare_ >= 6))) {
      // Only step down when the earlier target clears the previous swap's
      // target by at least 3/4 refresh (e.g. a skipped beat). Sending two
      // consecutive transactions with the same desiredPresentTime stalls
      // Android SurfaceFlinger's FIFO by a refresh and cascades late feedback.
      const uint64_t earlier = asked + (later_ - 1) * period;
      if (!last_target_ || earlier + period / 4 >= last_target_ + period) {
        --later_;
        clear_votes();
      }
    }
    given_ = given;
    pending_[swap % kSlots] = {swap, later_, ++issued_, asked, given, lead, 0, sparse_};
    const uint64_t target = asked + later_ * period;
    last_target_ = target;
    return target > period / 4 ? target - period / 4 : 0;
  }

  // Old hosts cannot timestamp sendmsg. Their reply provides a rough
  // readiness estimate for recovery only, never a transit sample.
  void returned(uint32_t swap, uint64_t now) {
    auto& f = pending_[swap % kSlots];
    if (f.swap == swap && f.asked) f.reply = now;
  }

  // age = glass - host sendmsg, transit = max(app preparation, GPU ready)
  // - host sendmsg. Only transit excludes the wait for the chosen refresh.
  // Only the host can safely pair the image with a swap.
  void shown(uint32_t swap, uint64_t glass, uint64_t age, uint64_t transit,
             bool has_slack = false, int64_t slack = 0) {
    auto& slot = pending_[swap % kSlots];
    if (!slot.asked || slot.swap != swap) return;
    const Pending f = slot;
    slot = {};
    if (!glass || glass <= last_ || glass < f.given || glass - f.given > 16 * period_) return;
    const uint64_t prev_glass = last_;
    const uint64_t prev_seq = last_seq_;
    last_ = glass;
    last_seq_ = f.seq;
    const bool sent = age && age <= glass - f.given;
    const uint64_t max_transit = std::max(2 * period_, kWayNs);
    const bool sample = sent && transit && transit < age && transit <= max_transit;
    if (desktop_) {
      // A sparse stream can still need a buffer to absorb a variable copy or
      // producer delay. Measure readiness relative to the original request so
      // our own queue depth cannot mask that variation. After a jump require
      // a full window of stable delivery before draining the buffer again.
      const int64_t ready = sample ? int64_t(glass - age + transit) - int64_t(f.asked) : 0;
      if (!sample || !have_ready_ || f.seq != prev_seq + 1) {
        steady_ = std::min(steady_, 0);
      } else if (std::abs(ready - last_ready_) >= int64_t(3 * period_ / 4)) {
        steady_ = -int(kWindow);
      } else if (steady_ < int(kVotes)) {
        ++steady_;
      }
      last_ready_ = ready;
      have_ready_ = sample;
      // A consistently late producer gains nothing from an earlier target.
      on_time_ = sample && glass - age + f.lead <= f.asked && ready < 0;
    }
    if (sample) {
      samples_[next_] = transit;
      next_ = (next_ + 1) % kWindow;
      if (count_ < kWindow) ++count_;
      uint64_t sorted[kWindow];
      std::copy_n(samples_, count_, sorted);
      // Lower P90. One exceptional copy cannot set the budget on its own.
      const unsigned tail = (count_ - 1) * 9 / 10;
      std::nth_element(sorted, sorted + tail, sorted + count_);
      budget_ = sorted[tail];
      missing_ = 0;
    } else if (++missing_ >= kWindow) {
      budget_ = next_ = count_ = 0;
    }
    if (f.kept != later_ || sparse_ || f.sparse) return;  // still learn transit at low cadence

    const int64_t period = period_;
    const int64_t target = f.asked + later_ * period_;
    const bool late = int64_t(glass) > target + period / 2;
    const bool estimate = sent && count_ >= 4;
    const bool reply = f.reply >= f.given && f.reply <= glass;
    const int64_t reserve = period / 12;

    uint64_t gpu_need = 0;
    if (sample) {
      // Under latch-unsignaled (HWC overlay), SurfaceFlinger latches at
      // target - f.lead while the acquire fence is still running, so GPU
      // readiness only has to beat the display deadline (target - gpu_lead_).
      // Learn gpu_lead_ from direct hardware evidence (even before P90 warms
      // up) so non-latch-unsignaled compositors still hold their depth without
      // trapping latch-unsignaled 120 Hz streams at inflated queue depths.
      const int64_t sent_ns = int64_t(glass - age);
      const int64_t cpu_room = target - int64_t(f.lead) - sent_ns;
      const int64_t actual_ready = sent_ns + int64_t(transit);
      const int64_t cpu_margin = std::max<int64_t>(reserve, 2000000);
      if (!late) {
        const uint64_t margin = age - transit;
        if (margin < gpu_lead_) gpu_lead_ = margin;
      } else if (f.seq == prev_seq + 1 &&
                 prev_glass + period_ / 2 < static_cast<uint64_t>(target) &&
                 cpu_room >= cpu_margin &&
                 actual_ready > target - int64_t(f.lead) && actual_ready < target) {
        // A non-cascaded GPU-window miss (with no unreported swap since last_
        // and enough CPU margin to rule out IPC/Binder jitter past latch) proves
        // the display needed more than (target - actual_ready) before glass; tie
        // each bound to its vote slot so expired misses cannot inflate gpu_lead_.
        gpu_need = std::min<uint64_t>(static_cast<uint64_t>(target - actual_ready) + reserve, f.lead);
      }
    }

    int64_t room;
    if (estimate) {
      const int64_t sent_ns = int64_t(glass - age);
      const int64_t cpu_room = target - int64_t(f.lead) - sent_ns;
      const uint64_t gpu_lead = std::min(gpu_lead_, f.lead);
      const int64_t gpu_room = target - int64_t(gpu_lead) - (sent_ns + int64_t(budget_));
      room = std::min(cpu_room, gpu_room);
    } else {
      const int64_t ready = reply ? int64_t(f.reply) : int64_t(glass);
      room = target - int64_t(f.lead) - ready;
    }
    // A late presentation is direct evidence. Predict marginal misses
    // only with recent delivery samples. Do not count an uncertain reply.
    // Android's slack is min(deadline, latch) - ready, where ready includes
    // GPU acquire-fence time (transit = ready - sent). Add transit back on
    // valid samples so Android's deadline checks CPU send time while gpu_room
    // checks GPU readiness against the learned display deadline.
    const int64_t eff_slack = sample ? slack + int64_t(transit) : slack;
    const bool miss = late || (estimate && room < 0) || (has_slack && eff_slack < 0);
    const bool spare = (estimate || reply) && room >= period + reserve &&
                       (!has_slack || eff_slack >= period + reserve);
    votes_ = ((votes_ << 1) | unsigned(miss)) & 0x3fu;
    gpu_miss_needs_[vote_slot_] = gpu_need;
    vote_slot_ = (vote_slot_ + 1) % kVotes;
    spare_ = !miss && spare ? std::min(spare_ + 1, 16u) : 0;
    // At high refresh a desktop can skip several beats between swaps. Use an
    // entire clean vote window with measured transit to reclaim a free beat.
    // A reply alone, an old tier or a missing timestamp cannot speed recovery.
    measured_spare_ = !miss && spare && sample && estimate ? std::min(measured_spare_ + 1, kVotes) : 0;
    if (later_ < most(period_) && __builtin_popcount(votes_) >= 3) {
      uint64_t strongest = 0;
      for (uint64_t n : gpu_miss_needs_) strongest = std::max(strongest, n);
      if (strongest > gpu_lead_) gpu_lead_ = std::min(strongest, f.lead);
      ++later_;
      clear_votes();
    }
  }

  uint32_t later() const { return later_; }
  bool sparse() const { return sparse_; }
  uint64_t budget_ns() const { return budget_; }
  uint64_t gpu_lead_ns() const { return gpu_lead_; }

 private:
  void clear_votes() {
    votes_ = spare_ = measured_spare_ = 0;
    vote_slot_ = 0;
    for (auto& n : gpu_miss_needs_) n = 0;
  }
  struct Pending {
    uint32_t swap, kept;
    uint64_t seq, asked, given, lead, reply;
    bool sparse;
  };
  static constexpr unsigned kSlots = 32, kWindow = 32, kVotes = 6;
  Pending pending_[kSlots]{};
  uint64_t samples_[kWindow]{};
  uint64_t gpu_miss_needs_[kVotes]{};
  uint64_t period_ = 0, given_ = 0, last_ = 0, last_target_ = 0, budget_ = 0, gpu_lead_ = 0;
  uint64_t issued_ = 0, last_seq_ = 0;
  uint64_t asked_ = 0;
  unsigned gaps_ = 0;
  bool sparse_ = false, desktop_ = false, have_ready_ = false, on_time_ = false;
  int steady_ = 0;
  int64_t last_ready_ = 0;
  unsigned next_ = 0, count_ = 0, missing_ = 0, vote_slot_ = 0;
  uint32_t later_ = 0, votes_ = 0, spare_ = 0, measured_spare_ = 0;
};

}  // namespace idroid
