// examples/sip_chebyshev.cpp
//
// Semi-Infinite Program example: Chebyshev (L∞) approximation.
//
// Find the best linear approximation p(t) = a + b·t to f(t) = t²
// on the interval [-1, 1], minimising the maximum pointwise error.
//
// ─── SIP formulation ─────────────────────────────────────────────────────────
//
//   Decision variables:  x = (ε, a, b)
//
//   min   ε
//   s.t.  t² - a - b·t  ≤ ε   ∀t ∈ [-1, 1]       (family A: f − p ≤ ε)
//         a + b·t − t²  ≤ ε   ∀t ∈ [-1, 1]       (family B: p − f ≤ ε)
//         ε ≥ 0,  a and b free
//
// ─── Known analytical solution ───────────────────────────────────────────────
//
//   By the Chebyshev equioscillation theorem, the best approximation is:
//     a* = 1/2,   b* = 0,   ε* = 1/2
//   The error  t² − 1/2  equioscillates at t ∈ {−1, 0, 1}:
//     f(±1) − p(±1) = 1 − 1/2 =  1/2  (+ε*)
//     f(0)  − p(0)  = 0 − 1/2 = −1/2  (−ε*)
//
// ─── Oracle (analytical) ─────────────────────────────────────────────────────
//
//   V_A(t) = t² − a − b·t − ε   (violation of family A)
//   V_B(t) = a + b·t − t² − ε   (violation of family B)
//
//   Note: V_A(t) + V_B(t) = −2ε ≤ 0, so at most one family is active per t.
//
//   V_A is convex quadratic → max on [-1,1] at an endpoint.
//   V_B is concave quadratic → max at interior t* = b/2 (clamped to [-1,1]).
//
//   The oracle evaluates both families at all candidate points and returns
//   the global worst-case (t*, violation*).

#include "milpcpp.hpp"
#include "backends/highs/highs_backend.hpp"
#include "sip/sip_problem.hpp"
#include "sip/bf_solver.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

using namespace milpcpp;
using namespace sip;

// ─── ChebyshevSIP ─────────────────────────────────────────────────────────────

class ChebyshevSIP : public SIPProblem {
public:
    // ── Variable layout in the master: [eps, a, b] ───────────────────────

    static constexpr int IDX_EPS = 0;
    static constexpr int IDX_A   = 1;
    static constexpr int IDX_B   = 2;

    std::string name() const override {
        return "Chebyshev L∞ approx of f(t)=t² by a+bt on [-1,1]";
    }

    // ── Initial scenarios ────────────────────────────────────────────────
    //
    // Three points are enough to pin down (ε, a, b) uniquely (the first
    // master LP has 3 variables and 6 constraints from 3 scenarios × 2 families).
    // Using the equioscillation points {−1, 0, 1} is a good warm-start.

    std::vector<double> initial_scenarios() const override {
        return {-1.0, 0.0, 1.0};
    }

    // ── Build master LP ───────────────────────────────────────────────────
    //
    // Variables (always in this order so get_solution is consistent):
    //   idx[0] = ε  (≥ 0)
    //   idx[1] = a  (free)
    //   idx[2] = b  (free)
    //
    // For each scenario t_k:
    //   Family A: −ε − a − t_k·b  ≤ −t_k²
    //   Family B: −ε + a + t_k·b  ≤  t_k²

    void build_master(Model& model,
                       const std::vector<double>& scenarios) override {
        // Declare variables.
        idx_[IDX_EPS] = model.add_continuous(0.0,       inf::pos, "eps");
        idx_[IDX_A]   = model.add_continuous(inf::neg,  inf::pos, "a");
        idx_[IDX_B]   = model.add_continuous(inf::neg,  inf::pos, "b");

        auto eps = idx_[IDX_EPS];
        auto a   = idx_[IDX_A];
        auto b   = idx_[IDX_B];

        // Objective: min ε.
        model.set_objective(LinearExpr{eps}, ObjectiveSense::Minimize);

        // Parameterised constraints for each active scenario.
        for (double t : scenarios) {
            double t2 = t * t;

            // Family A: t² − a − b·t ≤ ε
            //   Rewritten: −ε − a − t·b ≤ −t²
            model.add_constraint(
                (-1.0)*eps + (-1.0)*a + (-t)*b <= -t2);

            // Family B: a + b·t − t² ≤ ε
            //   Rewritten: −ε + a + t·b ≤ t²
            model.add_constraint(
                (-1.0)*eps + (1.0)*a + (t)*b <= t2);
        }
    }

    // ── Extract solution ─────────────────────────────────────────────────

    std::vector<double> get_solution(const Model& model) const override {
        return {
            model.get_value(idx_[IDX_EPS]),
            model.get_value(idx_[IDX_A]),
            model.get_value(idx_[IDX_B])
        };
    }

    double get_objective_value(const Model& model) const override {
        return model.get_value(idx_[IDX_EPS]);
    }

    // ── Oracle ────────────────────────────────────────────────────────────
    //
    // x = {ε, a, b}.
    //
    // Family A violation: V_A(t) = t² − a − b·t − ε
    //   Convex quadratic in t → max on [−1,1] at endpoints.
    //
    // Family B violation: V_B(t) = a + b·t − t² − ε
    //   Concave quadratic in t → interior max at t = b/2 (clamped).
    //
    // We evaluate all candidate t values for both families and return
    // the overall worst-case.

    OracleResult oracle(const std::vector<double>& x) const override {
        double eps = x[IDX_EPS];
        double a   = x[IDX_A];
        double b   = x[IDX_B];

        // Violation lambdas (positive = constraint violated).
        auto V_A = [&](double t) { return t*t - a - b*t - eps; };
        auto V_B = [&](double t) { return a + b*t - t*t - eps; };

        // Candidate t values.
        //   A is convex  → candidates are endpoints only.
        //   B is concave → candidate is unconstrained max t = b/2, clamped.
        double t_B_interior = std::clamp(b / 2.0, -1.0, 1.0);

        std::vector<double> candidates = {-1.0, 1.0, t_B_interior};

        OracleResult best;
        best.violation = -1e30;

        for (double t : candidates) {
            // Check both families at this t.
            for (double v : {V_A(t), V_B(t)}) {
                if (v > best.violation) {
                    best.violation = v;
                    best.y_star    = t;
                }
            }
        }

        return best;
    }

    // ── Solution formatter ────────────────────────────────────────────────

    std::string format_solution(const std::vector<double>& x) const override {
        std::ostringstream os;
        os << std::fixed << std::setprecision(8)
           << "ε=" << x[IDX_EPS]
           << "  a=" << x[IDX_A]
           << "  b=" << x[IDX_B];
        return os.str();
    }

private:
    // Variable indices — set during build_master, reused by get_solution.
    mutable VariableIndex idx_[3];
};

// ─── Verification helper ──────────────────────────────────────────────────────

void verify_solution(const SIPResult& res, double tol) {
    double eps = res.x[ChebyshevSIP::IDX_EPS];
    double a   = res.x[ChebyshevSIP::IDX_A];
    double b   = res.x[ChebyshevSIP::IDX_B];

    // Known analytical solution: a*=0.5, b*=0, ε*=0.5
    const double EPS_STAR = 0.5;
    const double A_STAR   = 0.5;
    const double B_STAR   = 0.0;

    bool ok_eps = std::abs(eps - EPS_STAR) < tol;
    bool ok_a   = std::abs(a   - A_STAR)   < tol;
    bool ok_b   = std::abs(b   - B_STAR)   < tol;

    std::cout << "─── Verification against analytical solution ───────────\n";
    std::cout << std::fixed << std::setprecision(8);
    std::cout << "  ε  : got " << eps << "  expected " << EPS_STAR
              << (ok_eps ? "  ✓" : "  ✗") << "\n";
    std::cout << "  a  : got " << a   << "  expected " << A_STAR
              << (ok_a   ? "  ✓" : "  ✗") << "\n";
    std::cout << "  b  : got " << b   << "  expected " << B_STAR
              << (ok_b   ? "  ✓" : "  ✗") << "\n";

    // Verify equioscillation: |t² − a − bt| at t ∈ {−1, 0, 1} should all ≈ ε.
    std::cout << "\n  Equioscillation check:\n";
    for (double t : {-1.0, 0.0, 1.0}) {
        double err = t*t - a - b*t;
        std::cout << "    |f(" << std::setw(2) << t << ") − p(" << std::setw(2) << t << ")| = "
                  << std::abs(err) << "  (signed error = " << err << ")\n";
    }

    // Dense feasibility check over [−1,1].
    double max_err = 0.0;
    int    n_grid  = 10000;
    for (int i = 0; i <= n_grid; ++i) {
        double t   = -1.0 + 2.0 * i / n_grid;
        double err = std::abs(t*t - a - b*t);
        max_err = std::max(max_err, err);
    }
    bool feas = (max_err <= eps + tol);
    std::cout << "\n  Dense feasibility: max|f(t)−p(t)| = " << max_err
              << "  (ε = " << eps << ")"
              << (feas ? "  ✓" : "  ✗ INFEASIBLE!") << "\n";

    std::cout << "\n  Overall: "
              << ((ok_eps && ok_a && ok_b && feas) ? "ALL CHECKS PASS ✓\n"
                                                   : "SOME CHECKS FAILED ✗\n");
}

// ─── main ─────────────────────────────────────────────────────────────────────

int main() {
    std::cout << "==========================================================\n";
    std::cout << "  Semi-Infinite Programming — Blankenship-Falk algorithm\n";
    std::cout << "==========================================================\n\n";

    std::cout << "Problem: find the best linear L∞ approximation to f(t) = t²\n";
    std::cout << "         over t ∈ [-1, 1] using p(t) = a + b·t.\n\n";
    std::cout << "Analytical solution (Chebyshev equioscillation theorem):\n";
    std::cout << "  a* = 1/2,  b* = 0,  ε* = 1/2\n";
    std::cout << "  Error f−p equioscillates at t ∈ {-1, 0, +1}\n\n";

    // ── Construct problem and solver ──────────────────────────────────────

    ChebyshevSIP problem;

    BFSolver solver([]() {
        return std::make_unique<HiGHSBackend>();
    });

    // ── Run with default options (tol=1e-6, verbosity=2) ─────────────────

    BFSolver::Options opts;
    opts.tol       = 1e-8;
    opts.max_iter  = 50;
    opts.verbosity = 2;

    SIPResult res = solver.solve(problem, opts);

    // ── Verify ───────────────────────────────────────────────────────────

    verify_solution(res, 1e-6);

    // ── Show the active scenario set at convergence ───────────────────────
    //
    // With 3 initial scenarios {-1, 0, 1}, the algorithm may converge in 1
    // iteration since those are exactly the equioscillation points.
    // We demonstrate by also running from a single cold-start scenario.

    std::cout << "\n─── Cold-start from a single scenario (t=0.5) ──────────\n";

    ChebyshevSIP problem2;
    // Override initial_scenarios by subclassing anonymously via a lambda adapter.
    // Instead, just create a small wrapper.
    struct ColdStart : public ChebyshevSIP {
        std::vector<double> initial_scenarios() const override {
            return {0.5};   // deliberately poor start
        }
    } cold_problem;

    BFSolver::Options cold_opts = opts;
    cold_opts.verbosity = 2;

    SIPResult cold_res = solver.solve(cold_problem, cold_opts);

    std::cout << "Cold-start result:  ε=" << std::fixed << std::setprecision(8)
              << cold_res.x[ChebyshevSIP::IDX_EPS]
              << "  a=" << cold_res.x[ChebyshevSIP::IDX_A]
              << "  b=" << cold_res.x[ChebyshevSIP::IDX_B]
              << "  iterations=" << cold_res.iterations << "\n\n";

    // ── Tighter tolerance demo ────────────────────────────────────────────

    std::cout << "─── Tighter tolerance (1e-12) ───────────────────────────\n";
    ChebyshevSIP problem3;
    BFSolver::Options tight_opts = opts;
    tight_opts.tol       = 1e-12;
    tight_opts.verbosity = 1;   // summary only

    SIPResult tight_res = solver.solve(problem3, tight_opts);
    std::cout << "Tight result:  ε=" << std::setprecision(12)
              << tight_res.x[ChebyshevSIP::IDX_EPS]
              << "  (error vs 0.5: "
              << std::abs(tight_res.x[ChebyshevSIP::IDX_EPS] - 0.5) << ")\n\n";

    return res.converged && cold_res.converged ? 0 : 1;
}
