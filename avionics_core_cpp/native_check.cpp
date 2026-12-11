#include "flight_safety.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>

namespace {
bool count_allocations = false;
std::size_t allocations = 0;
}

void* operator new(std::size_t size) {
    if (count_allocations) {
        ++allocations;
    }
    if (void* storage = std::malloc(size == 0 ? 1 : size)) {
        return storage;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* storage) noexcept { std::free(storage); }
void operator delete[](void* storage) noexcept { std::free(storage); }
void operator delete(void* storage, std::size_t) noexcept { std::free(storage); }
void operator delete[](void* storage, std::size_t) noexcept { std::free(storage); }

int main() {
    using Clock = std::chrono::steady_clock;
    using Milliseconds = std::chrono::duration<double, std::milli>;
    constexpr avionics::NedVector home{0.0, 0.0, -50.0};
    constexpr avionics::NedVector velocity_a{8.0, 0.0, 0.0};
    constexpr avionics::NedVector velocity_b{-8.0, 0.0, 0.0};
    constexpr avionics::NedVector wind{1.0, 0.0, 0.0};
    constexpr avionics::NedVector unfavorable_wind{20.0, 0.0, 0.0};
    std::array<double, 10000> durations_ms{};
    bool correct = true;

    const auto invalid = std::numeric_limits<double>::quiet_NaN();
    count_allocations = true;
    correct &= !avionics::logged_setpoint_fresh({invalid, 0.0, 0.0}, 0.0, 1.0);
    correct &= !avionics::logged_setpoint_fresh(velocity_a, 1.0001, 1.0);
    correct &= std::isinf(avionics::return_energy_wh(
        {100.0, 0.0, -50.0}, home, unfavorable_wind, 12.0, 100.0, 20.0, 1.0));
    for (std::size_t index = 0; index < durations_ms.size(); ++index) {
        const double travel = 20.0 + static_cast<double>(index % 50);
        const avionics::NedVector position_a{travel, 0.0, -50.0};
        const avionics::NedVector position_b{travel + 50.0, 4.0, -55.0};
        const auto start = Clock::now();
        const auto approach = avionics::closest_approach(position_a, velocity_a, position_b, velocity_b, 8.0);
        const auto required = avionics::return_energy_wh(position_a, home, wind, 12.0, 100.0, 20.0, 1.0);
        const auto fresh = avionics::logged_setpoint_fresh(velocity_a, 1.0, 1.0);
        durations_ms[index] = Milliseconds(Clock::now() - start).count();
        const auto expected = 120.0 * (travel / 11.0) / 3600.0;
        correct &= approach.time_s == 3.125 && approach.horizontal_m == 4.0 && approach.vertical_m == 5.0;
        correct &= std::abs(required - expected) < 1e-12 && fresh;
    }
    count_allocations = false;

    std::sort(durations_ms.begin(), durations_ms.end());
    const auto p99_ms = durations_ms[durations_ms.size() * 99 / 100 - 1];
    std::printf("native samples=%zu p99_ms=%.9f new_calls=%zu checks=%s\n",
                durations_ms.size(), p99_ms, allocations, correct ? "pass" : "fail");
    return correct && allocations == 0 && p99_ms < 2.0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
