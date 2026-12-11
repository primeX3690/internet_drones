#include "flight_safety.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace avionics {
namespace {

NedVector difference(const NedVector& a, const NedVector& b) noexcept {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

double dot(const NedVector& a, const NedVector& b) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

}  // namespace

ClosestApproach closest_approach(
    const NedVector& position_a, const NedVector& velocity_a,
    const NedVector& position_b, const NedVector& velocity_b, double horizon_s) noexcept {
    const auto position = difference(position_b, position_a);
    const auto velocity = difference(velocity_b, velocity_a);
    const double speed_squared = dot(velocity, velocity);
    const double time = speed_squared < 1e-9
        ? 0.0
        : std::clamp(-dot(position, velocity) / speed_squared, 0.0, horizon_s);
    const double north = position[0] + velocity[0] * time;
    const double east = position[1] + velocity[1] * time;
    const double down = position[2] + velocity[2] * time;
    return {time, std::hypot(north, east), std::abs(down)};
}

double return_energy_wh(
    const NedVector& position, const NedVector& home, const NedVector& wind,
    double airspeed_mps, double propulsion_w, double hotel_w,
    double min_ground_speed_mps) noexcept {
    const auto offset = difference(home, position);
    const double distance = std::sqrt(dot(offset, offset));
    if (distance <= 1e-9) {
        return 0.0;
    }
    const NedVector direction = {offset[0] / distance, offset[1] / distance, offset[2] / distance};
    const double ground_speed = airspeed_mps + dot(wind, direction);
    if (ground_speed < min_ground_speed_mps) {
        return std::numeric_limits<double>::infinity();
    }
    return (propulsion_w + hotel_w) * (distance / ground_speed) / 3600.0;
}

bool logged_setpoint_fresh(const NedVector& velocity, double age_s, double timeout_s) noexcept {
    return std::all_of(velocity.begin(), velocity.end(), [](double value) { return std::isfinite(value); })
        && std::isfinite(age_s) && age_s >= 0.0
        && std::isfinite(timeout_s) && timeout_s > 0.0 && age_s <= timeout_s;
}

}  // namespace avionics
