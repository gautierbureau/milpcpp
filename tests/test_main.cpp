// milpcpp test suite
//
// Compile & run (with Xpress):
//   cmake -B build -DXPRESS_DIR=$XPRESSDIR
//   cmake --build build
//   ./build/test_milpcpp

#include "milpcpp.hpp"
#include "backends/xpress/xpress_backend.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <string>

using namespace milpcpp;

// ─── Test helpers ─────────────────────────────────────────────────────────────

static int  tests_run    = 0;
static int  tests_passed = 0;

static void check(bool condition, const std::string& label) {
    ++tests_run;
    if (condition) {
        ++tests_passed;
        std::cout << "  [PASS] " << label << "\n";
    } else {
        std::cout << "  [FAIL] " << label << "\n";
    }
}

static void check_near(double a, double b, const std::string& label,
                        double tol = 1e-4) {
    check(std::abs(a - b) <= tol,
          label + "  (got " + std::to_string(a) + ", expected " +
          std::to_string(b) + ")");
}

// ─── Test 1: The target test case ─────────────────────────────────────────────
//
// Max independent set on a triangle graph:
//   nodes {x, y, z}, edges {xy, yz, xz}
//   max 3x + 5y + 2z
//   s.t. x + y <= 1
//        y + z <= 1
//        x + z <= 1
//        x, y, z ∈ {0, 1}
//
// Optimal: y=1, x=z=0  →  objective = 5

static void test_max_independent_set() {
    std::cout << "\n[Test 1] Max independent set (triangle)\n";

    Model model(std::make_unique<XpressBackend>());

    auto x = model.add_binary("x");
    auto y = model.add_binary("y");
    auto z = model.add_binary("z");

    model.set_objective(3.0*x + 5.0*y + 2.0*z, ObjectiveSense::Maximize);
    model.add_constraint(x + y <= 1.0, "edge_xy");
    model.add_constraint(y + z <= 1.0, "edge_yz");
    model.add_constraint(x + z <= 1.0, "edge_xz");

    auto result = model.solve();

    check(result.is_optimal(),      "status = Optimal");
    check_near(result.objective, 5.0, "objective = 5");
    check_near(model.get_value(x), 0.0, "x = 0");
    check_near(model.get_value(y), 1.0, "y = 1");
    check_near(model.get_value(z), 0.0, "z = 0");
}

// ─── Test 2: Simple LP (no integers) ─────────────────────────────────────────
//
// max  x + y
// s.t. x + y <= 4
//      x     <= 3
//          y <= 3
//      x, y >= 0
//
// Optimal: x=1, y=3 or x=3, y=1 (both give objective=4 — any point on edge)
// Actually optimal is x+y=4 anywhere on the segment, objective = 4.

static void test_simple_lp() {
    std::cout << "\n[Test 2] Simple LP\n";

    Model model(std::make_unique<XpressBackend>());

    auto x = model.add_continuous(0.0, 3.0, "x");
    auto y = model.add_continuous(0.0, 3.0, "y");

    model.set_objective(x + y, ObjectiveSense::Maximize);
    model.add_constraint(x + y <= 4.0, "budget");

    auto result = model.solve();

    check(result.is_optimal(),      "status = Optimal");
    check_near(result.objective, 4.0, "objective = 4");
    check_near(model.get_value(x) + model.get_value(y), 4.0, "x + y = 4");
}

// ─── Test 3: Knapsack ─────────────────────────────────────────────────────────
//
// 4 items: values [4, 5, 3, 7], weights [2, 3, 2, 4], capacity = 6
// max  4x0 + 5x1 + 3x2 + 7x3
// s.t. 2x0 + 3x1 + 2x2 + 4x3 <= 6
//      x0, x1, x2, x3 ∈ {0, 1}
//
// Try all 16: best is x0=1, x2=1, x3=1 → weight=8 (infeasible)
//             x0=1, x1=0, x2=1, x3=0 → weight=4, value=7
//             x0=0, x1=1, x2=0, x3=1 → weight=7 (infeasible)
//             x0=1, x1=0, x2=0, x3=1 → weight=6, value=11  ← optimal
//             x0=0, x1=1, x2=1, x3=0 → weight=5, value=8
//             x0=0, x1=0, x2=1, x3=1 → weight=6, value=10
// So optimal is x0=1, x3=1 → value=11.

static void test_knapsack() {
    std::cout << "\n[Test 3] 0-1 Knapsack\n";

    Model model(std::make_unique<XpressBackend>());

    auto first = model.add_variables(4, 0.0, 1.0, VariableType::Binary);
    auto x0 = VariableIndex{first.index + 0};
    auto x1 = VariableIndex{first.index + 1};
    auto x2 = VariableIndex{first.index + 2};
    auto x3 = VariableIndex{first.index + 3};

    model.set_objective(4.0*x0 + 5.0*x1 + 3.0*x2 + 7.0*x3,
                        ObjectiveSense::Maximize);
    model.add_constraint(2.0*x0 + 3.0*x1 + 2.0*x2 + 4.0*x3 <= 6.0,
                         "capacity");

    auto result = model.solve();

    check(result.is_optimal(),       "status = Optimal");
    check_near(result.objective, 11.0, "objective = 11");
    check_near(model.get_value(x0), 1.0, "x0 = 1");
    check_near(model.get_value(x1), 0.0, "x1 = 0");
    check_near(model.get_value(x3), 1.0, "x3 = 1");
}

// ─── Test 4: Range constraint ─────────────────────────────────────────────────
//
// Test the `between(expr, lo, hi)` builder.
// min x  s.t.  3 <= x <= 7,  x integer
// Optimal: x = 3

static void test_range_constraint() {
    std::cout << "\n[Test 4] Range constraint\n";

    Model model(std::make_unique<XpressBackend>());

    auto x = model.add_integer(0.0, 100.0, "x");

    model.set_objective(LinearExpr{x}, ObjectiveSense::Minimize);
    model.add_constraint(between(LinearExpr{x}, 3.0, 7.0), "range");

    auto result = model.solve();

    check(result.is_optimal(),      "status = Optimal");
    check_near(result.objective, 3.0, "objective = 3");
    check_near(model.get_value(x), 3.0, "x = 3");
}

// ─── Test 5: Infeasible problem ───────────────────────────────────────────────

static void test_infeasible() {
    std::cout << "\n[Test 5] Infeasible detection\n";

    Model model(std::make_unique<XpressBackend>());

    auto x = model.add_continuous(0.0, 1.0, "x");
    model.set_objective(LinearExpr{x}, ObjectiveSense::Minimize);
    model.add_constraint(x >= 2.0, "lower");   // x >= 2 but x <= 1 from bound

    auto result = model.solve();

    check(result.status == SolveStatus::Infeasible, "status = Infeasible");
    check(!result.has_solution(),                   "no solution available");
}

// ─── Test 6: Constant folding in expressions ──────────────────────────────────
//
// Verify that LinearExpr constants are correctly moved to the RHS.
// min x  s.t.  (x - 5) >= 0  →  x >= 5,  x in [0, 100]
// Optimal: x = 5

static void test_constant_folding() {
    std::cout << "\n[Test 6] Constant folding\n";

    Model model(std::make_unique<XpressBackend>());

    auto x = model.add_continuous(0.0, 100.0, "x");

    model.set_objective(LinearExpr{x}, ObjectiveSense::Minimize);
    // (x - 5) >= 0  →  internally: lo = 0+5 = 5, hi = +inf
    model.add_constraint((LinearExpr{x} - 5.0) >= 0.0, "shifted");

    auto result = model.solve();

    check(result.is_optimal(),      "status = Optimal");
    check_near(result.objective, 5.0, "objective = 5");
    check_near(model.get_value(x), 5.0, "x = 5");
}

// ─── main ─────────────────────────────────────────────────────────────────────

int main() {
    std::cout << "=== milpcpp test suite (Xpress backend) ===\n";

    try {
        test_max_independent_set();
        test_simple_lp();
        test_knapsack();
        test_range_constraint();
        test_infeasible();
        test_constant_folding();
    } catch (const std::exception& e) {
        std::cerr << "\nFATAL: " << e.what() << "\n";
        return 1;
    }

    std::cout << "\n=== " << tests_passed << " / " << tests_run
              << " tests passed ===\n";

    return (tests_passed == tests_run) ? 0 : 1;
}
