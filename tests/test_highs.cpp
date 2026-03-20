// tests/test_highs.cpp
//
// Integration tests: full solve round-trips using the HiGHS backend.
// Each test builds a Model, solves it, and checks the result numerically.

#include "milpcpp.hpp"
#include "backends/highs/highs_backend.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using namespace milpcpp;

// ─── Harness ──────────────────────────────────────────────────────────────────

static int tests_run    = 0;
static int tests_passed = 0;

static void check(bool cond, const std::string& label) {
    ++tests_run;
    if (cond) { ++tests_passed; std::cout << "  [PASS] " << label << "\n"; }
    else                        std::cout << "  [FAIL] " << label << "\n";
}

static void check_near(double got, double exp, const std::string& label,
                        double tol = 1e-4) {
    check(std::abs(got - exp) <= tol,
          label + "  (got=" + std::to_string(got) +
          " exp=" + std::to_string(exp) + ")");
}

static auto make_model() {
    return Model(std::make_unique<HiGHSBackend>());
}

// ─── T1: Target test case — max independent set on K3 ─────────────────────────
//
//   max  3x + 5y + 2z
//   s.t. x + y <= 1
//        y + z <= 1
//        x + z <= 1
//        x, y, z ∈ {0,1}
//
//   Optimal: y=1, x=z=0  →  obj=5

void test_max_independent_set() {
    std::cout << "\n[T1] Max independent set on K3\n";

    auto m = make_model();
    auto x = m.add_binary("x");
    auto y = m.add_binary("y");
    auto z = m.add_binary("z");

    m.set_objective(3.0*x + 5.0*y + 2.0*z, ObjectiveSense::Maximize);
    m.add_constraint(x + y <= 1.0, "xy");
    m.add_constraint(y + z <= 1.0, "yz");
    m.add_constraint(x + z <= 1.0, "xz");

    auto r = m.solve();

    check(r.is_optimal(),           "status=Optimal");
    check_near(r.objective,   5.0,  "obj=5");
    check_near(m.get_value(x), 0.0, "x=0");
    check_near(m.get_value(y), 1.0, "y=1");
    check_near(m.get_value(z), 0.0, "z=0");
}

// ─── T2: Pure LP — simplex solution + dual values ────────────────────────────
//
//   max  x + y
//   s.t. x + y <= 4        (shadow price should be 1)
//        x     <= 3
//            y <= 3
//        x, y >= 0
//
//   Optimal: x+y=4, obj=4.

void test_lp_with_duals() {
    std::cout << "\n[T2] Pure LP with dual values\n";

    auto m = make_model();
    auto x = m.add_continuous(0.0, 3.0, "x");
    auto y = m.add_continuous(0.0, 3.0, "y");

    m.set_objective(x + y, ObjectiveSense::Maximize);
    auto c = m.add_constraint(x + y <= 4.0, "budget");

    auto r = m.solve();

    check(r.is_optimal(),                     "status=Optimal");
    check_near(r.objective, 4.0,              "obj=4");
    check_near(m.get_value(x) + m.get_value(y), 4.0, "x+y=4");

    // The dual on the binding budget constraint should be 1.0
    // (adding one unit of capacity increases the objective by 1).
    check_near(m.get_dual_value(c), 1.0, "dual[budget]=1");
}

// ─── T3: 0-1 Knapsack ────────────────────────────────────────────────────────
//
//   4 items: values [4,5,3,7], weights [2,3,2,4], capacity 6
//   Optimal: items 0 and 3  (weight=6, value=11)

void test_knapsack() {
    std::cout << "\n[T3] 0-1 Knapsack\n";

    auto m = make_model();
    auto x0 = m.add_binary("x0");
    auto x1 = m.add_binary("x1");
    auto x2 = m.add_binary("x2");
    auto x3 = m.add_binary("x3");

    m.set_objective(4.0*x0 + 5.0*x1 + 3.0*x2 + 7.0*x3, ObjectiveSense::Maximize);
    m.add_constraint(2.0*x0 + 3.0*x1 + 2.0*x2 + 4.0*x3 <= 6.0, "cap");

    auto r = m.solve();

    check(r.is_optimal(),            "status=Optimal");
    check_near(r.objective, 11.0,    "obj=11");
    check_near(m.get_value(x0), 1.0, "x0=1");
    check_near(m.get_value(x1), 0.0, "x1=0");
    check_near(m.get_value(x2), 0.0, "x2=0");
    check_near(m.get_value(x3), 1.0, "x3=1");
}

// ─── T4: Range constraint ─────────────────────────────────────────────────────
//
//   min x    s.t.  3 <= x <= 7,  x integer
//   Optimal: x=3

void test_range_constraint() {
    std::cout << "\n[T4] Range constraint\n";

    auto m = make_model();
    auto x = m.add_integer(0.0, 100.0, "x");

    m.set_objective(LinearExpr{x}, ObjectiveSense::Minimize);
    m.add_constraint(between(LinearExpr{x}, 3.0, 7.0), "range");

    auto r = m.solve();

    check(r.is_optimal(),          "status=Optimal");
    check_near(r.objective,  3.0,  "obj=3");
    check_near(m.get_value(x), 3.0, "x=3");
}

// ─── T5: Equality constraint ──────────────────────────────────────────────────
//
//   min x + y    s.t.  x + y = 10,  x,y >= 0
//   Optimal: obj=10 (any point on x+y=10)

void test_equality_constraint() {
    std::cout << "\n[T5] Equality constraint\n";

    auto m = make_model();
    auto x = m.add_continuous(0.0, 20.0, "x");
    auto y = m.add_continuous(0.0, 20.0, "y");

    m.set_objective(x + y, ObjectiveSense::Minimize);
    m.add_constraint(x + y == 10.0, "eq");

    auto r = m.solve();

    check(r.is_optimal(),                        "status=Optimal");
    check_near(r.objective, 10.0,                "obj=10");
    check_near(m.get_value(x)+m.get_value(y), 10.0, "x+y=10");
}

// ─── T6: Infeasible detection ─────────────────────────────────────────────────
//
//   min x    s.t.  x >= 2,  x <= 1  (infeasible via bounds)

void test_infeasible() {
    std::cout << "\n[T6] Infeasible detection\n";

    auto m = make_model();
    auto x = m.add_continuous(0.0, 1.0, "x");

    m.set_objective(LinearExpr{x}, ObjectiveSense::Minimize);
    m.add_constraint(x >= 2.0, "lb2");

    auto r = m.solve();

    check(r.status == SolveStatus::Infeasible, "status=Infeasible");
    check(!r.has_solution(),                   "no solution");
}

// ─── T7: Unbounded LP detection ──────────────────────────────────────────────
//
//   min -x    s.t.  x >= 0   (unbounded below)

void test_unbounded() {
    std::cout << "\n[T7] Unbounded LP detection\n";

    auto m = make_model();
    auto x = m.add_continuous(0.0, inf::pos, "x");

    m.set_objective(LinearExpr{x, -1.0}, ObjectiveSense::Minimize);
    // No upper-bounding constraint — LP is unbounded.

    auto r = m.solve();

    check(r.status == SolveStatus::Unbounded ||
          r.status == SolveStatus::InfeasibleOrUnbounded,
          "status=Unbounded or InfeasibleOrUnbounded");
    check(!r.has_solution(), "no solution");
}

// ─── T8: Constant folding through the full pipeline ──────────────────────────
//
//   min x    s.t.  (x - 5) >= 0  →  x >= 5,  x in [0,100]
//   Optimal: x=5

void test_constant_folding_e2e() {
    std::cout << "\n[T8] Constant folding end-to-end\n";

    auto m = make_model();
    auto x = m.add_continuous(0.0, 100.0, "x");

    m.set_objective(LinearExpr{x}, ObjectiveSense::Minimize);
    m.add_constraint((LinearExpr{x} - 5.0) >= 0.0, "shifted");

    auto r = m.solve();

    check(r.is_optimal(),           "status=Optimal");
    check_near(r.objective,  5.0,   "obj=5");
    check_near(m.get_value(x), 5.0, "x=5");
}

// ─── T9: Larger MIP — assignment problem ─────────────────────────────────────
//
//   3 workers × 3 jobs, cost matrix:
//     C = [[9,2,7],[3,6,1],[5,8,4]]
//   min  Σ C[i][j] * x[i][j]
//   s.t. Σⱼ x[i][j] = 1  for each worker i
//        Σᵢ x[i][j] = 1  for each job    j
//        x[i][j] ∈ {0,1}
//
//   Optimal assignment: (0→1, 1→2, 2→0)  cost = 2+1+5 = 8

void test_assignment() {
    std::cout << "\n[T9] 3x3 Assignment problem\n";

    const int N = 3;
    const double cost[N][N] = {{9,2,7},{3,6,1},{5,8,4}};

    auto m = make_model();

    // x[i][j] = x[i*N + j]
    VariableIndex x[N][N];
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            x[i][j] = m.add_binary();

    // Objective
    LinearExpr obj;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            obj += cost[i][j] * x[i][j];
    m.set_objective(obj, ObjectiveSense::Minimize);

    // Each worker assigned to exactly one job
    for (int i = 0; i < N; ++i) {
        LinearExpr row;
        for (int j = 0; j < N; ++j) row += x[i][j];
        m.add_constraint(row == 1.0);
    }

    // Each job assigned to exactly one worker
    for (int j = 0; j < N; ++j) {
        LinearExpr col;
        for (int i = 0; i < N; ++i) col += x[i][j];
        m.add_constraint(col == 1.0);
    }

    auto r = m.solve();

    check(r.is_optimal(),          "status=Optimal");
    check_near(r.objective, 8.0,   "obj=8");

    // Verify it's a valid assignment (each row/col sums to 1).
    for (int i = 0; i < N; ++i) {
        double row_sum = 0;
        for (int j = 0; j < N; ++j) row_sum += m.get_value(x[i][j]);
        check_near(row_sum, 1.0, "row " + std::to_string(i) + " sum=1");
    }
    for (int j = 0; j < N; ++j) {
        double col_sum = 0;
        for (int i = 0; i < N; ++i) col_sum += m.get_value(x[i][j]);
        check_near(col_sum, 1.0, "col " + std::to_string(j) + " sum=1");
    }
}

// ─── T10: SolveOptions — raw_params ──────────────────────────────────────────
//
// Verify the solver accepts a raw param without crashing.
// We set mip_rel_gap=0.0 (tightest possible) — the solution should still
// be optimal.

void test_solve_options() {
    std::cout << "\n[T10] SolveOptions raw_params pass-through\n";

    auto m = make_model();
    auto x = m.add_binary("x");
    m.set_objective(LinearExpr{x}, ObjectiveSense::Maximize);

    SolveOptions opts;
    opts.raw_params["mip_rel_gap"] = "0.0";
    opts.verbosity = 0;

    auto r = m.solve(opts);

    check(r.is_optimal(),           "status=Optimal with raw params");
    check_near(m.get_value(x), 1.0, "x=1");
}

// ─── T11: Solve result metadata ───────────────────────────────────────────────
//
// Verify solve_time is positive and node_count >= 0 for a MIP.

void test_solve_metadata() {
    std::cout << "\n[T11] Solve result metadata\n";

    auto m = make_model();
    auto x = m.add_binary("x");
    auto y = m.add_binary("y");
    m.set_objective(x + y, ObjectiveSense::Maximize);
    m.add_constraint(x + y <= 1.0);

    auto r = m.solve();

    check(r.is_optimal(),       "status=Optimal");
    check(r.solve_time >= 0.0,  "solve_time >= 0");
    check(r.node_count >= 0,    "node_count >= 0");
    check(r.mip_gap >= 0.0,     "mip_gap >= 0");
    check_near(r.mip_gap, 0.0,  "mip_gap ≈ 0 at optimality");
}

// ─── T12: incremental objective update ───────────────────────────────────────
//
// Solve once, then update an objective coefficient and solve again
// without rebuilding the model.
//
//   Round 1: max  x + y,  x+y<=1  →  obj=1
//   After update: max  10x + y   →  obj=10  (x=1,y=0)

void test_incremental_obj_update() {
    std::cout << "\n[T12] Incremental objective coefficient update\n";

    auto m = make_model();
    auto x = m.add_continuous(0.0, 1.0, "x");
    auto y = m.add_continuous(0.0, 1.0, "y");

    m.set_objective(x + y, ObjectiveSense::Maximize);
    m.add_constraint(x + y <= 1.0, "budget");

    auto r1 = m.solve();
    check(r1.is_optimal(),           "round1: status=Optimal");
    check_near(r1.objective,   1.0,  "round1: obj=1");

    // Update x's coefficient to 10 using the incremental API.
    SolveOptions opts;
    m.backend().update_objective_coefficient(
        x.index, 10.0, m.data(), opts);

    auto r2 = m.solve();
    check(r2.is_optimal(),            "round2: status=Optimal");
    check_near(r2.objective,  10.0,   "round2: obj=10 after coeff update");
    check_near(m.get_value(x), 1.0,   "round2: x=1");
    check_near(m.get_value(y), 0.0,   "round2: y=0");
}

// ─── main ─────────────────────────────────────────────────────────────────────

int main() {
    std::cout << "=== milpcpp HiGHS integration tests ===\n";
    std::cout << "Solver: HiGHS\n";

    try {
        test_max_independent_set();
        test_lp_with_duals();
        test_knapsack();
        test_range_constraint();
        test_equality_constraint();
        test_infeasible();
        test_unbounded();
        test_constant_folding_e2e();
        test_assignment();
        test_solve_options();
        test_solve_metadata();
        test_incremental_obj_update();
    } catch (const std::exception& e) {
        std::cerr << "\nFATAL: " << e.what() << "\n";
        return 1;
    }

    std::cout << "\n=== " << tests_passed << " / " << tests_run
              << " tests passed ===\n";
    return (tests_passed == tests_run) ? 0 : 1;
}
