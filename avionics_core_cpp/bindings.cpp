#include "flight_safety.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(_avionics_core, module) {
    module.doc() = "Native metrics for offline civilian flight telemetry";
    module.def("closest_approach", [](const avionics::NedVector& position_a,
                                     const avionics::NedVector& velocity_a,
                                     const avionics::NedVector& position_b,
                                     const avionics::NedVector& velocity_b,
                                     double horizon_s) {
        const auto result = avionics::closest_approach(position_a, velocity_a, position_b, velocity_b, horizon_s);
        return py::make_tuple(result.time_s, result.horizontal_m, result.vertical_m);
    });
    module.def("return_energy_wh", &avionics::return_energy_wh);
    module.def("logged_setpoint_fresh", &avionics::logged_setpoint_fresh);
}
