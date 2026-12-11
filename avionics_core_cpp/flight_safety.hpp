#pragma once

#include <array>

namespace avionics {

using NedVector = std::array<double, 3>;

struct ClosestApproach {
    double time_s;
    double horizontal_m;
    double vertical_m;
};

// All inputs except the logged setpoint are validated by the replay caller.
ClosestApproach closest_approach(
    const NedVector& position_a, const NedVector& velocity_a,
    const NedVector& position_b, const NedVector& velocity_b, double horizon_s) noexcept;

double return_energy_wh(
    const NedVector& position, const NedVector& home, const NedVector& wind,
    double airspeed_mps, double propulsion_w, double hotel_w,
    double min_ground_speed_mps) noexcept;

bool logged_setpoint_fresh(const NedVector& velocity, double age_s, double timeout_s) noexcept;

}  // namespace avionics
