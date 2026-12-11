# Avionics C++ verification

**PASS** on Windows AMD64 with Python 3.14.6.
Backend `cpp`. C++ results were compared with the original Python functions.

The test replays 50 Hz telemetry from two seeded `MockVehicle` instances. It compares closest approach, constant-wind return-energy margin, and logged velocity-setpoint freshness against the existing Python reference. Numeric errors must be below `1e-05` in their respective units. The native replay p99 budget is strictly below `2 ms` per frame and includes Python argument checks and the binding calls.

| Metric | Observed |
| --- | ---: |
| Replay frames | 1500 |
| Maximum CPA time error | 0 s |
| Maximum horizontal separation error | 0 m |
| Maximum vertical separation error | 0 m |
| Maximum return-energy margin error | 0 Wh |
| Freshness classification disagreements | 0 |
| Replay analysis p99 | 0.156100 ms |

## Native allocation check

Exit status 0. `native samples=10000 p99_ms=0.000100000 new_calls=0 checks=pass`

The standalone CTest executable counts ordinary C++ `new` and `new[]` calls while exercising the fixed-size kernels. Python and pybind11 can allocate when converting values at the binding boundary. Host p99 measurements cover replay execution. Live PX4 timing, flight commands, navigation fusion and RF routing are outside this report's scope.

## Reproduce

Run from the repository root with the Python interpreter you intend to use for replay.

```sh
python -m pip install "pybind11>=3"
cmake -S avionics_core_cpp -B avionics_core_cpp/.build -DCMAKE_BUILD_TYPE=Release
cmake --build avionics_core_cpp/.build --config Release
ctest --test-dir avionics_core_cpp/.build -C Release -V
cmake --install avionics_core_cpp/.build --config Release --prefix .
python tests/test_avionics_cpp_equiv.py --require-native
```

Add `--native-check` with the path to the built `avionics_native_check` executable to record its result in this report. Configure with `-DAVIONICS_BUILD_PYTHON=OFF` to run the standalone C++ checks without pybind11. The package uses the existing Python reference when the compiled extension is absent. [pybind11 build documentation](https://pybind11.readthedocs.io/en/stable/compiling.html).
