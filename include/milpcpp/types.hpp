#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>

namespace milpcpp {

// ─── Handles ────────────────────────────────────────────────────────────────

struct VariableIndex {
    int32_t index = -1;

    bool is_valid()                        const { return index >= 0; }
    bool operator==(const VariableIndex&)  const = default;
    bool operator< (const VariableIndex& o) const { return index < o.index; }
};

struct ConstraintIndex {
    int32_t index = -1;

    bool is_valid()                            const { return index >= 0; }
    bool operator==(const ConstraintIndex&)    const = default;
};

// ─── Enums ───────────────────────────────────────────────────────────────────

enum class VariableType : uint8_t {
    Continuous,
    Integer,
    Binary
};

enum class ObjectiveSense : uint8_t {
    Minimize,
    Maximize
};

// Internal sense after canonicalisation. We always store constraints as
// lo <= expr <= hi (a range). For single-sided constraints one bound is ±inf.
// This enum is used for construction helpers only.
enum class ConstraintSense : uint8_t {
    LessEqual,
    Equal,
    GreaterEqual
};

// ─── Solve result ────────────────────────────────────────────────────────────

enum class SolveStatus : uint8_t {
    Optimal,
    Infeasible,
    Unbounded,
    InfeasibleOrUnbounded,
    NodeLimitReached,
    TimeLimitReached,
    SolverError,
    NotSolved
};

inline const char* to_string(SolveStatus s) {
    switch (s) {
        case SolveStatus::Optimal:                 return "Optimal";
        case SolveStatus::Infeasible:              return "Infeasible";
        case SolveStatus::Unbounded:               return "Unbounded";
        case SolveStatus::InfeasibleOrUnbounded:   return "InfeasibleOrUnbounded";
        case SolveStatus::NodeLimitReached:        return "NodeLimitReached";
        case SolveStatus::TimeLimitReached:        return "TimeLimitReached";
        case SolveStatus::SolverError:             return "SolverError";
        case SolveStatus::NotSolved:               return "NotSolved";
    }
    return "Unknown";
}

struct SolveResult {
    SolveStatus status      = SolveStatus::NotSolved;
    double      objective   = 0.0;
    double      bound       = 0.0;   // best dual bound (for MIP)
    double      mip_gap     = 0.0;   // |obj-bound|/|obj|
    double      solve_time  = 0.0;   // seconds
    int64_t     node_count  = 0;

    bool is_optimal()       const { return status == SolveStatus::Optimal; }
    bool has_solution()     const {
        return status == SolveStatus::Optimal ||
               status == SolveStatus::NodeLimitReached ||
               status == SolveStatus::TimeLimitReached;
    }
};

// ─── Solver options ───────────────────────────────────────────────────────────

struct SolveOptions {
    double      time_limit  = std::numeric_limits<double>::infinity();
    double      mip_gap_rel = 1e-4;
    int         threads     = 0;        // 0 = solver default
    int         verbosity   = 0;        // 0 = silent

    // Solver-specific escape hatch: passed verbatim to the solver's
    // set-parameter API. Key format is solver-dependent.
    // e.g. for Xpress: {"MIPRELSTOP": "1e-6", "MAXNODE": "100000"}
    std::unordered_map<std::string, std::string> raw_params;
};

// ─── Constants ────────────────────────────────────────────────────────────────

namespace inf {
    constexpr double pos = std::numeric_limits<double>::infinity();
    constexpr double neg = -std::numeric_limits<double>::infinity();
}

} // namespace milpcpp
