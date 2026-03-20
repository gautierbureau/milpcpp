#pragma once

#include "types.hpp"
#include "linear_expr.hpp"

#include <vector>
#include <string>
#include <algorithm>
#include <cassert>
#include <cmath>

namespace milpcpp {

// ─── ModelData ────────────────────────────────────────────────────────────────
//
// Internal representation of the MILP model, kept solver-agnostic.
// The constraint matrix is stored in CSR (Compressed Sparse Row) format.
//
// Layout:
//   constraint i occupies rows con_term_start[i] .. con_term_start[i+1]-1
//   in the flat arrays con_var_index[] / con_coefficient[].
//
// All expressions are normalised before insertion:
//   - constant terms are folded into con_lo / con_hi
//   - duplicate variable indices are merged (coefficients summed)
//   - zero-coefficient terms are dropped
//   - terms are sorted by variable index (helps solver pre-processing)

struct ModelData {

    // ── Variables ─────────────────────────────────────────────────────────

    std::vector<double>       var_lb;
    std::vector<double>       var_ub;
    std::vector<VariableType> var_type;
    std::vector<std::string>  var_names;

    // Dense objective coefficient vector, indexed by variable index.
    // Initialised to 0 on variable addition.
    std::vector<double>       obj_coeff;
    ObjectiveSense            obj_sense = ObjectiveSense::Minimize;

    // ── Constraints (CSR) ─────────────────────────────────────────────────

    // con_term_start has size (n_constraints + 1); the last element equals
    // the total number of non-zeros.
    // con_term_start[0] = 0 always; each add_constraint appends end-of-row nnz.
    std::vector<int32_t> con_term_start = {0};   // row pointer (CSR)
    std::vector<int32_t> con_var_index;    // column indices (flat)
    std::vector<double>  con_coefficient;  // values (flat)
    std::vector<double>  con_lo;           // range lower bound per constraint
    std::vector<double>  con_hi;           // range upper bound per constraint
    std::vector<std::string> con_names;

    // ── Construction helpers ──────────────────────────────────────────────

    int32_t n_vars()        const { return static_cast<int32_t>(var_lb.size()); }
    int32_t n_constraints() const { return static_cast<int32_t>(con_lo.size()); }
    int32_t n_nonzeros()    const { return static_cast<int32_t>(con_var_index.size()); }

    // Add a variable; returns its index.
    VariableIndex add_variable(double lb, double ub,
                               VariableType type,
                               std::string name = "") {
        VariableIndex idx{n_vars()};
        var_lb.push_back(lb);
        var_ub.push_back(ub);
        var_type.push_back(type);
        var_names.push_back(std::move(name));
        obj_coeff.push_back(0.0);
        return idx;
    }

    // Set objective from a LinearExpr.
    // The constant part of the expression is ignored (solvers don't need it).
    void set_objective(const LinearExpr& expr, ObjectiveSense sense) {
        obj_sense = sense;
        std::fill(obj_coeff.begin(), obj_coeff.end(), 0.0);
        for (const auto& t : expr.terms) {
            assert(t.var.index >= 0 && t.var.index < n_vars());
            obj_coeff[t.var.index] += t.coefficient;
        }
    }

    // Add a normalised constraint. Returns the new ConstraintIndex.
    // CSR invariant: con_term_start[0]=0 (set at construction), and each call
    // appends con_term_start[i+1] = total nnz AFTER row i is inserted.
    // Size is always n_constraints+1.
    ConstraintIndex add_constraint(RangeConstraint con, std::string name = "") {
        ConstraintIndex idx{n_constraints()};

        // Fold the expression constant into the bounds.
        // If expr = Σcᵢxᵢ + k and user wrote lo <= expr <= hi,
        // the solver sees lo-k <= Σcᵢxᵢ <= hi-k.
        double k  = con.expr.constant;
        double lo = (con.lo == inf::neg) ? inf::neg : con.lo - k;
        double hi = (con.hi == inf::pos) ? inf::pos : con.hi - k;

        // Snapshot flat-array position BEFORE pushing any new terms.
        int32_t row_start = n_nonzeros();

        // Normalise terms: sort by variable index, merge duplicates, drop zeros.
        auto& terms = con.expr.terms;
        std::sort(terms.begin(), terms.end(),
                  [](const LinearTerm& a, const LinearTerm& b){
                      return a.var.index < b.var.index;
                  });

        int32_t cur_idx = -1;
        for (const auto& t : terms) {
            assert(t.var.index >= 0 && t.var.index < n_vars());
            if (t.var.index == cur_idx) {
                con_coefficient.back() += t.coefficient;
            } else {
                cur_idx = t.var.index;
                con_var_index.push_back(t.var.index);
                con_coefficient.push_back(t.coefficient);
            }
        }

        // Drop zero-coefficient terms produced by merging.
        int32_t write = row_start;
        for (int32_t r = row_start; r < n_nonzeros(); ++r) {
            if (std::abs(con_coefficient[r]) > 1e-300) {
                con_var_index[write]    = con_var_index[r];
                con_coefficient[write]  = con_coefficient[r];
                ++write;
            }
        }
        con_var_index.resize(write);
        con_coefficient.resize(write);

        // Append the END of this row: con_term_start[n_constraints+1] = total nnz.
        con_term_start.push_back(n_nonzeros());

        con_lo.push_back(lo);
        con_hi.push_back(hi);
        con_names.push_back(std::move(name));

        return idx;
    }

    // ── CSR → CSC transpose ───────────────────────────────────────────────
    //
    // Several solver APIs (HiGHS, CPLEX) want the matrix in column-major
    // (CSC) format. This is a standard O(nnz) counting-sort transpose.

    struct CscMatrix {
        std::vector<int32_t> col_start;   // size n_vars+1
        std::vector<int32_t> row_index;   // size nnz
        std::vector<double>  value;       // size nnz
    };

    CscMatrix to_csc() const {
        int32_t nv  = n_vars();
        int32_t nnz = n_nonzeros();

        CscMatrix csc;
        csc.col_start.assign(nv + 1, 0);
        csc.row_index.resize(nnz);
        csc.value.resize(nnz);

        // Count entries per column.
        for (int32_t j : con_var_index)
            ++csc.col_start[j + 1];

        // Prefix sum.
        for (int32_t j = 0; j < nv; ++j)
            csc.col_start[j + 1] += csc.col_start[j];

        // Fill column arrays using a copy of col_start as write pointers.
        std::vector<int32_t> wp(csc.col_start.begin(), csc.col_start.begin() + nv);

        int32_t nc = n_constraints();
        for (int32_t i = 0; i < nc; ++i) {
            for (int32_t k = con_term_start[i]; k < con_term_start[i + 1]; ++k) {
                int32_t j = con_var_index[k];
                int32_t pos = wp[j]++;
                csc.row_index[pos] = i;
                csc.value[pos]     = con_coefficient[k];
            }
        }

        return csc;
    }

    // ── Validation (debug builds) ─────────────────────────────────────────

    bool validate() const {
        if (obj_coeff.size() != var_lb.size()) return false;
        if (con_term_start.size() != static_cast<size_t>(n_constraints() + 1)) return false;
        for (int32_t idx : con_var_index)
            if (idx < 0 || idx >= n_vars()) return false;
        return true;
    }
};

} // namespace milpcpp
