# Errors and Logging

Headers: `<cognitive/log/report.hpp>`, `<cognitive/log/logger.hpp>`.

Failed checks are logged through spdlog and thrown as standard exceptions. Messages carry a code such as `E0506`.

| Exception | Typical cause |
| --- | --- |
| `std::invalid_argument` | Bad argument, shape, type or option |
| `std::out_of_range` | Index or dimension outside its range |
| `std::length_error` | Size limits |
| `std::logic_error` | Operation not allowed in the current state |
| `std::runtime_error` | File, codec or device failures |
| `cognitive::log::critical_error` | Critical reports (derives from `std::runtime_error`) |

## Logger control

| Function (`cognitive::log`) | Effect |
| --- | --- |
| `set_level(level)` | Minimum level written; warnings and worse by default |
| `set_logger(logger)` | Use your own `spdlog::logger`; `nullptr` restores the default |
| `set_abort_on_critical(bool)` | Abort on critical reports |

```cpp
cognitive::log::set_level(spdlog::level::off);   // silence all reports
```
