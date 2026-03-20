// examples/sip_bnf_framework.cpp
//
// C++ port of sip_bnf_framework.py  (gautierbureau/tests-optim)
// using milpcpp instead of pyoptinterface.
//
// ─── Problem (SIP) ────────────────────────────────────────────────────────────
//
//   min   x
//   s.t.  x >= y   for all y in [0, 0.5]
//         x >= -1
//         x in [-10, 10]
//
//   Analytical solution:  x* = 0.5
//
// ─── Algorithm: Blankenship & Falk (1976) ─────────────────────────────────────
//
//   Repeat:
//     1. Solve master (LBP):   min x  s.t. x >= -1, x >= y_i for each y_i
//     2. Solve oracle (LLP):   max y - x^k  over y in [0, 0.5]  → worst-case y*
//     3. If y* - x^k <= tol:  STOP
//     4. Add cut  x >= y*  to master

#include "milpcpp.hpp"
#include "backends/highs/highs_backend.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <optional>
#include <vector>

using namespace milpcpp;

// ─── LBP — master LP ─────────────────────────────────────────────────────────

class LBP {
public:
    LBP() : model_(std::make_unique<HiGHSBackend>()) {
        x_ = model_.add_continuous(-10.0, 10.0, "x");
        model_.set_objective(x_, ObjectiveSense::Minimize);
        model_.add_constraint(x_ >= -1.0, "base");
    }

    void solve() {
        SolveOptions opts; opts.verbosity = 0;
        auto r = model_.solve(opts);
        if (!r.is_optimal())
            throw std::runtime_error("LBP did not solve to optimality");
    }

    double get_decision_value() const { return model_.get_value(x_); }

    // add_discretization() calls add_constraint() — Model routes to
    // append_constraints() on the next solve() instead of full reload.
    void add_discretization(double y_value) {
        model_.add_constraint(x_ >= y_value);
    }

private:
    Model         model_;
    VariableIndex x_;
};

// ─── LLP — separation oracle ──────────────────────────────────────────────────

class LLP {
public:
    LLP() : model_(std::make_unique<HiGHSBackend>()), current_x_(0.0) {
        y_ = model_.add_continuous(0.0, 0.5, "y");
    }

    void update_with_lbp_solution(double x_val) {
        current_x_ = x_val;
        model_.set_objective(LinearExpr{y_, -1.0}, ObjectiveSense::Minimize);
    }

    void solve() {
        SolveOptions opts; opts.verbosity = 0;
        auto r = model_.solve(opts);
        if (!r.is_optimal())
            throw std::runtime_error("LLP did not solve to optimality");
    }

    double get_violation_point()          const { return model_.get_value(y_); }
    double get_violation_score(double x)  const { return get_violation_point() - x; }

private:
    Model         model_;
    VariableIndex y_;
    double        current_x_;
};

// ─── SIPFramework ─────────────────────────────────────────────────────────────

class SIPFramework {
public:
    SIPFramework(LBP& lbp, LLP& llp) : lbp_(lbp), llp_(llp) {}

    std::optional<double> solve(int max_iter = 20, double tol = 0.01) {
        std::cout << std::left
                  << std::setw(5)  << "Iter" << " | "
                  << std::setw(10) << "LBP x"  << " | "
                  << std::setw(10) << "LLP y*"  << " | "
                  << "Violation" << std::endl;

        std::cout << std::string(45, '-') << "" << std::endl;

        for (int i = 0; i < max_iter; ++i) {
            lbp_.solve();
            double current_x = lbp_.get_decision_value();

            llp_.update_with_lbp_solution(current_x);
            llp_.solve();
            double worst_y         = llp_.get_violation_point();
            double violation_score = llp_.get_violation_score(current_x);

            std::cout << std::fixed << std::setprecision(4)
                      << std::left
                      << std::setw(5)  << i            << " | "
                      << std::setw(10) << current_x    << " | "
                      << std::setw(10) << worst_y      << " | "
                      << std::max(0.0, violation_score) << "" << std::endl;

            if (violation_score <= tol)
                return current_x;

            lbp_.add_discretization(worst_y);
            y_grid_.push_back(worst_y);
        }
        return std::nullopt;
    }

    const std::vector<double>& y_grid() const { return y_grid_; }

private:
    LBP& lbp_;
    LLP& llp_;
    std::vector<double> y_grid_;
};

// ─── Benchmark: full reload vs append_constraints ─────────────────────────────
//
// Analytically shows the O(N²) vs O(N) difference in rows transmitted,
// then verifies live with HiGHS.

static void benchmark_transmission_cost() {
    std::cout << "=================================================" << std::endl;
    std::cout << " Transmission cost: full reload vs append" << std::endl;
    std::cout << "=================================================" << std::endl;

    const int N = 50;
    long long full_total = (long long)N * (N + 1) / 2;
    long long incr_total = N;

    std::cout << "Iterations: " << N << "" << std::endl;
    std::cout << "  Strategy        | Rows transmitted | vs full" << std::endl;
    std::cout << "  ────────────────┼──────────────────┼────────" << std::endl;
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Full reload     | " << std::setw(16) << full_total << " |   1.00x" << std::endl;
    std::cout << "  append_constr.  | " << std::setw(16) << incr_total << " |  "
              << (double)incr_total / full_total * 100.0 << "%" << std::endl;

    std::cout << "Live verification with HiGHS (" << N << " iterations):" << std::endl;

    Model m(std::make_unique<HiGHSBackend>());
    VariableIndex x = m.add_continuous(-10.0, 10.0, "x");
    m.set_objective(x, ObjectiveSense::Minimize);
    m.add_constraint(x >= -1.0);

    SolveOptions opts; opts.verbosity = 0;

    auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < N; ++k) {
        m.solve(opts);
        m.add_constraint(x >= k * 0.01);
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "  Final x = " << m.get_value(x)
              << "  (expected ≈ " << (N-1)*0.01 << ")" << std::endl;
    std::cout << "  " << N << " iterations in " << ms << " ms" << std::endl;
    std::cout << "  Each iteration used append_constraints() — O(1) row sent." << std::endl;
}

// ─── main ─────────────────────────────────────────────────────────────────────

int main() {
    std::cout << "=================================================" << std::endl;
    std::cout << " SIP — Blankenship & Falk framework" << std::endl;
    std::cout << "=================================================" << std::endl;

    std::cout << "Problem:" << std::endl;
    std::cout << "  min   x" << std::endl;
    std::cout << "  s.t.  x >= y   for all y in [0, 0.5]" << std::endl;
    std::cout << "        x >= -1" << std::endl;
    std::cout << "  Analytical solution: x* = 0.5" << std::endl;

    LBP lbp;
    LLP llp;
    SIPFramework framework(lbp, llp);

    auto result = framework.solve(20, 0.01);

    std::cout << "";
    if (result.has_value()) {
        std::cout << "Résultat final : " << std::fixed << std::setprecision(6)
                  << result.value() << "" << std::endl;
        std::cout << "Analytical    : 0.500000" << std::endl;
        std::cout << "Y grid built  : [ " << std::endl;
        for (double y : framework.y_grid()) {
            std::cout << y << " " << std::endl;
        }
        std::cout << "]" << std::endl;
    } else {
        std::cout << "Did not converge within max_iter." << std::endl;
    }

    // benchmark_transmission_cost();
    return 0;
}
