// tests/test_model_data.cpp
//
// Unit tests for the solver-agnostic core: LinearExpr operator overloads,
// ModelData CSR construction, normalisation, and CSR→CSC transpose.
// No solver is required to run these tests.

#include "milpcpp/types.hpp"
#include "milpcpp/linear_expr.hpp"
#include "milpcpp/model_data.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using namespace milpcpp;

// ─── Minimal test harness ─────────────────────────────────────────────────────

static int tests_run    = 0;
static int tests_passed = 0;

static void check(bool cond, const std::string& label) {
    ++tests_run;
    if (cond) { ++tests_passed; std::cout << "  [PASS] " << label << "\n"; }
    else                        std::cout << "  [FAIL] " << label << "\n";
}

template<typename T>
static void check_eq(T got, T expected, const std::string& label) {
    check(got == expected,
          label + "  (got " + std::to_string(got) +
          ", expected " + std::to_string(expected) + ")");
}

static void check_near(double got, double expected, const std::string& label,
                        double tol = 1e-12) {
    check(std::abs(got - expected) <= tol,
          label + "  (got " + std::to_string(got) +
          ", expected " + std::to_string(expected) + ")");
}

// ─── Helpers ─────────────────────────────────────────────────────────────────

// Build a fresh ModelData with n continuous variables [0, +inf).
static ModelData make_model(int n) {
    ModelData d;   // con_term_start initialised with {0} by ModelData itself
    for (int i = 0; i < n; ++i)
        d.add_variable(0.0, inf::pos, VariableType::Continuous);
    return d;
}

// ─── Test groups ─────────────────────────────────────────────────────────────

// ── 1. VariableIndex arithmetic ───────────────────────────────────────────────

void test_var_arithmetic() {
    std::cout << "\n[1] VariableIndex arithmetic\n";

    VariableIndex x{0}, y{1}, z{2};

    // scalar * var
    {
        auto e = 3.0 * x;
        check_eq((int)e.terms.size(), 1, "3*x: one term");
        check_near(e.terms[0].coefficient, 3.0, "3*x: coeff=3");
        check_eq(e.terms[0].var.index, 0,       "3*x: var=x");
        check_near(e.constant, 0.0,              "3*x: constant=0");
    }

    // var + var
    {
        auto e = x + y;
        check_eq((int)e.terms.size(), 2, "x+y: two terms");
        check_near(e.terms[0].coefficient, 1.0, "x+y: coeff[0]=1");
        check_near(e.terms[1].coefficient, 1.0, "x+y: coeff[1]=1");
    }

    // var - var
    {
        auto e = x - y;
        check_eq((int)e.terms.size(), 2, "x-y: two terms");
        check_near(e.terms[0].coefficient,  1.0, "x-y: coeff[0]=+1");
        check_near(e.terms[1].coefficient, -1.0, "x-y: coeff[1]=-1");
    }

    // unary negation
    {
        auto e = -x;
        check_eq((int)e.terms.size(), 1, "-x: one term");
        check_near(e.terms[0].coefficient, -1.0, "-x: coeff=-1");
    }

    // var + scalar
    {
        auto e = x + 5.0;
        check_near(e.constant, 5.0, "x+5: constant=5");
        check_eq((int)e.terms.size(), 1, "x+5: one term");
    }

    // var - scalar
    {
        auto e = x - 2.0;
        check_near(e.constant, -2.0, "x-2: constant=-2");
    }

    // chained: 2*x + 3*y - z
    {
        auto e = 2.0*x + 3.0*y - z;
        check_eq((int)e.terms.size(), 3, "2x+3y-z: three terms");
        check_near(e.constant, 0.0, "2x+3y-z: constant=0");
    }
}

// ── 2. LinearExpr compound arithmetic ────────────────────────────────────────

void test_expr_arithmetic() {
    std::cout << "\n[2] LinearExpr compound arithmetic\n";

    VariableIndex x{0}, y{1};

    // expr + expr
    {
        auto a = 2.0*x + 1.0;
        auto b = 3.0*y + 4.0;
        auto e = a + b;
        check_eq((int)e.terms.size(), 2, "(2x+1)+(3y+4): two terms");
        check_near(e.constant, 5.0,      "(2x+1)+(3y+4): constant=5");
    }

    // expr - expr
    {
        auto a = 2.0*x + 3.0;
        auto b = x + 1.0;
        auto e = a - b;
        check_eq((int)e.terms.size(), 2, "(2x+3)-(x+1): two terms (pre-merge)");
        check_near(e.constant, 2.0,      "(2x+3)-(x+1): constant=2");
    }

    // expr * scalar
    {
        auto e = (x + y) * 2.0;
        check_near(e.terms[0].coefficient, 2.0, "(x+y)*2: coeff[0]=2");
        check_near(e.terms[1].coefficient, 2.0, "(x+y)*2: coeff[1]=2");
    }

    // expr / scalar
    {
        auto e = (4.0*x) / 2.0;
        check_near(e.terms[0].coefficient, 2.0, "(4x)/2: coeff=2");
    }

    // scalar * expr
    {
        auto e = 3.0 * (x + y + 1.0);
        check_near(e.terms[0].coefficient, 3.0, "3*(x+y+1): coeff[0]=3");
        check_near(e.constant, 3.0,              "3*(x+y+1): constant=3");
    }
}

// ── 3. RangeConstraint builders ───────────────────────────────────────────────

void test_constraint_builders() {
    std::cout << "\n[3] RangeConstraint builders\n";

    VariableIndex x{0};
    auto e = 2.0*x;

    // LessEqual
    {
        auto c = e <= 10.0;
        check(c.lo == inf::neg, "<= : lo = -inf");
        check_near(c.hi, 10.0,  "<= : hi = 10");
    }

    // GreaterEqual
    {
        auto c = e >= 3.0;
        check_near(c.lo, 3.0,    ">= : lo = 3");
        check(c.hi == inf::pos,  ">= : hi = +inf");
    }

    // Equal
    {
        auto c = e == 7.0;
        check_near(c.lo, 7.0, "== : lo = 7");
        check_near(c.hi, 7.0, "== : hi = 7");
    }

    // between
    {
        auto c = between(e, 1.0, 5.0);
        check_near(c.lo, 1.0, "between: lo = 1");
        check_near(c.hi, 5.0, "between: hi = 5");
    }

    // Directly from VariableIndex
    {
        auto c = x <= 4.0;
        check(c.lo == inf::neg,  "var<=4: lo = -inf");
        check_near(c.hi, 4.0,   "var<=4: hi = 4");
    }
}

// ── 4. ModelData: variable storage ───────────────────────────────────────────

void test_model_data_vars() {
    std::cout << "\n[4] ModelData variable storage\n";

    ModelData d;
    d.con_term_start.push_back(0);

    auto x = d.add_variable(0.0, 1.0,    VariableType::Binary,     "x");
    auto y = d.add_variable(0.0, inf::pos, VariableType::Integer,  "y");
    auto z = d.add_variable(-inf::pos, inf::pos, VariableType::Continuous, "z");

    check_eq(d.n_vars(), 3, "3 variables");
    check_eq(x.index, 0, "x.index=0");
    check_eq(y.index, 1, "y.index=1");
    check_eq(z.index, 2, "z.index=2");

    check_near(d.var_lb[0], 0.0, "x.lb=0");
    check_near(d.var_ub[0], 1.0, "x.ub=1");
    check(d.var_type[0] == VariableType::Binary,     "x is Binary");
    check(d.var_type[1] == VariableType::Integer,    "y is Integer");
    check(d.var_type[2] == VariableType::Continuous, "z is Continuous");

    check(d.obj_coeff.size() == 3, "obj_coeff has 3 entries");
    check(d.validate(), "validate() passes");
}

// ── 5. Objective setting ──────────────────────────────────────────────────────

void test_set_objective() {
    std::cout << "\n[5] Objective setting\n";

    auto d = make_model(3);
    VariableIndex x{0}, y{1}, z{2};

    d.set_objective(3.0*x + 5.0*y + 2.0*z, ObjectiveSense::Maximize);

    check(d.obj_sense == ObjectiveSense::Maximize, "sense=Maximize");
    check_near(d.obj_coeff[0], 3.0, "obj[x]=3");
    check_near(d.obj_coeff[1], 5.0, "obj[y]=5");
    check_near(d.obj_coeff[2], 2.0, "obj[z]=2");

    // Duplicates in objective expression should be merged
    d.set_objective(x + x + 2.0*y, ObjectiveSense::Minimize);
    check_near(d.obj_coeff[0], 2.0, "obj[x]=2 after dup merge");
    check_near(d.obj_coeff[1], 2.0, "obj[y]=2");
    check_near(d.obj_coeff[2], 0.0, "obj[z]=0 (cleared)");
}

// ── 6. Constraint normalisation ───────────────────────────────────────────────

void test_constraint_normalisation() {
    std::cout << "\n[6] Constraint normalisation\n";

    auto d = make_model(3);
    VariableIndex x{0}, y{1}, z{2};

    // Simple constraint: 2x + 3y <= 10
    auto c0 = d.add_constraint(2.0*x + 3.0*y <= 10.0, "c0");
    check_eq(c0.index, 0, "c0.index=0");
    check_eq(d.n_constraints(), 1, "1 constraint");
    check_eq(d.n_nonzeros(), 2,    "2 nonzeros");
    check(d.con_lo[0] == inf::neg, "c0: lo=-inf");
    check_near(d.con_hi[0], 10.0,  "c0: hi=10");

    // Constant folding: (x - 5) >= 0  →  lo=5, hi=+inf
    d.add_constraint((LinearExpr{x} - 5.0) >= 0.0, "c1");
    check_near(d.con_lo[1], 5.0,    "c1: lo=5 (constant folded)");
    check(d.con_hi[1] == inf::pos,  "c1: hi=+inf");
    // The stored term should have no constant (only 1 variable term for x)
    check_eq(d.con_term_start[2] - d.con_term_start[1], 1, "c1: 1 nonzero");

    // Duplicate merging: (x + x + y) <= 5  →  2x + y <= 5
    d.add_constraint((LinearExpr{x} + x + y) <= 5.0, "c2");
    int nnz_c2 = d.con_term_start[3] - d.con_term_start[2];
    check_eq(nnz_c2, 2, "c2: duplicates merged → 2 nonzeros");
    // Find x's coefficient (var index 0)
    double coeff_x = 0.0;
    for (int k = d.con_term_start[2]; k < d.con_term_start[3]; ++k)
        if (d.con_var_index[k] == 0) coeff_x = d.con_coefficient[k];
    check_near(coeff_x, 2.0, "c2: x coefficient merged to 2");

    // Zero-term dropping: (x - x + y) <= 3
    d.add_constraint((LinearExpr{x} - x + y) <= 3.0, "c3");
    int nnz_c3 = d.con_term_start[4] - d.con_term_start[3];
    check_eq(nnz_c3, 1, "c3: zero-coeff term dropped → 1 nonzero");

    // Sorted order: add z first, then x
    d.add_constraint(LinearExpr{z} + x <= 1.0, "c4");
    int s = d.con_term_start[4];
    check(d.con_var_index[s] < d.con_var_index[s+1],
          "c4: terms sorted by variable index");

    check(d.validate(), "validate() passes after all constraints");
}

// ── 7. Range constraints ──────────────────────────────────────────────────────

void test_range_constraints() {
    std::cout << "\n[7] Range constraints\n";

    auto d = make_model(1);
    VariableIndex x{0};

    // Equality
    d.add_constraint(LinearExpr{x} == 7.0);
    check_near(d.con_lo[0], 7.0, "equality: lo=7");
    check_near(d.con_hi[0], 7.0, "equality: hi=7");

    // Explicit range via between()
    d.add_constraint(between(LinearExpr{x}, 2.0, 9.0));
    check_near(d.con_lo[1], 2.0, "range: lo=2");
    check_near(d.con_hi[1], 9.0, "range: hi=9");

    // >= constraint
    d.add_constraint(LinearExpr{x} >= 4.0);
    check_near(d.con_lo[2], 4.0,   ">= : lo=4");
    check(d.con_hi[2] == inf::pos, ">= : hi=+inf");
}

// ── 8. CSR → CSC transpose ────────────────────────────────────────────────────
//
// Manual verification of the transpose on a small 3×3 example:
//
//   Row 0:  col 0 → 1.0,  col 2 → 2.0
//   Row 1:  col 1 → 3.0
//   Row 2:  col 0 → 4.0,  col 1 → 5.0,  col 2 → 6.0
//
// Expected CSC:
//   Col 0: rows [0,2], vals [1.0, 4.0]
//   Col 1: rows [1,2], vals [3.0, 5.0]
//   Col 2: rows [0,2], vals [2.0, 6.0]

void test_csr_to_csc() {
    std::cout << "\n[8] CSR → CSC transpose\n";

    auto d = make_model(3);
    VariableIndex c0{0}, c1{1}, c2{2};

    d.add_constraint(1.0*c0 + 2.0*c2 <= 10.0);
    d.add_constraint(3.0*c1 <= 10.0);
    d.add_constraint(4.0*c0 + 5.0*c1 + 6.0*c2 <= 10.0);

    check_eq(d.n_nonzeros(), 6, "CSR: 6 nonzeros");

    auto csc = d.to_csc();

    check_eq((int)csc.col_start.size(), 4, "CSC: col_start size = n_vars+1 = 4");
    check_eq((int)csc.row_index.size(), 6, "CSC: 6 entries in row_index");
    check_eq((int)csc.value.size(),     6, "CSC: 6 entries in value");

    // Column 0 should have 2 entries (rows 0 and 2).
    int col0_nnz = csc.col_start[1] - csc.col_start[0];
    check_eq(col0_nnz, 2, "CSC col 0: 2 entries");

    // Column 1 should have 2 entries (rows 1 and 2).
    int col1_nnz = csc.col_start[2] - csc.col_start[1];
    check_eq(col1_nnz, 2, "CSC col 1: 2 entries");

    // Column 2 should have 2 entries (rows 0 and 2).
    int col2_nnz = csc.col_start[3] - csc.col_start[2];
    check_eq(col2_nnz, 2, "CSC col 2: 2 entries");

    // Verify specific values in column 0.
    // col_start[0]=0, entries at positions 0 and 1.
    double sum_col0 = 0.0;
    for (int k = csc.col_start[0]; k < csc.col_start[1]; ++k)
        sum_col0 += csc.value[k];
    check_near(sum_col0, 5.0, "CSC col 0: sum of values = 1+4 = 5");

    // Verify all 6 values are present (sum = 1+2+3+4+5+6 = 21).
    double total = 0.0;
    for (double v : csc.value) total += v;
    check_near(total, 21.0, "CSC: sum of all values = 21");

    // Round-trip check: reconstruct a value from (row,col) and compare to CSR.
    // CSR: row 2, col 1 has coefficient 5.0.
    // In CSC, column 1 entries: col_start[1] .. col_start[2]-1.
    double found = 0.0;
    for (int k = csc.col_start[1]; k < csc.col_start[2]; ++k)
        if (csc.row_index[k] == 2) { found = csc.value[k]; break; }
    check_near(found, 5.0, "CSC round-trip: (row=2, col=1) = 5");
}

// ── 9. Multi-variable objective reset ─────────────────────────────────────────

void test_objective_reset() {
    std::cout << "\n[9] Objective reset clears previous coefficients\n";

    auto d = make_model(2);
    VariableIndex x{0}, y{1};

    d.set_objective(x + y, ObjectiveSense::Minimize);
    check_near(d.obj_coeff[0], 1.0, "first set: obj[x]=1");

    // Reset to only include y.
    d.set_objective(LinearExpr{y}, ObjectiveSense::Minimize);
    check_near(d.obj_coeff[0], 0.0, "after reset: obj[x]=0");
    check_near(d.obj_coeff[1], 1.0, "after reset: obj[y]=1");
}

// ── 10. add_variables bulk allocation ─────────────────────────────────────────

void test_bulk_add_variables() {
    std::cout << "\n[10] Bulk add_variables\n";

    ModelData d;

    // Add 5 binary variables.
    VariableIndex first = d.add_variable(0.0, 1.0, VariableType::Binary);
    for (int i = 1; i < 5; ++i)
        d.add_variable(0.0, 1.0, VariableType::Binary);

    check_eq(d.n_vars(), 5, "5 variables added");
    check_eq(first.index, 0, "first index = 0");

    // They should be contiguous: first+4 is valid.
    VariableIndex last{first.index + 4};
    check(last.index >= 0 && last.index < d.n_vars(), "last index in range");
    check(d.var_type[last.index] == VariableType::Binary, "last is Binary");
    check(d.validate(), "validate() after bulk add");
}

// ─── main ─────────────────────────────────────────────────────────────────────

int main() {
    std::cout << "=== milpcpp core unit tests (no solver required) ===\n";

    test_var_arithmetic();
    test_expr_arithmetic();
    test_constraint_builders();
    test_model_data_vars();
    test_set_objective();
    test_constraint_normalisation();
    test_range_constraints();
    test_csr_to_csc();
    test_objective_reset();
    test_bulk_add_variables();

    std::cout << "\n=== " << tests_passed << " / " << tests_run
              << " tests passed ===\n";

    return (tests_passed == tests_run) ? 0 : 1;
}
