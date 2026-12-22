#include <algorithm>
#include <climits>
#include <stdexcept>
#include "vdjtools/core.hpp"
#include "vdjtools/inext.hpp"
#include "vdjtools/kmer.hpp"
#include "vdjtools/model.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace vdjtools;

PYBIND11_MODULE(_core, m) {
    m.doc() = "vdjtools native core (C++): packed V(D)J model + Pgen / EM hot loops, and the "
              "iNEXT size-based diversity kernel (curve + bootstrap + batch).";

    m.def("version", &vdjtools::version, "Native core version string.");

    // --- Packed V(D)J recombination model + Pgen / EM (Phase 1) ---
    // PackedModel is built field-by-field from Python (see model/native.py) and passed to the
    // hot loops. Fields are read/write so the Python packer can populate them directly.
    py::class_<PackedModel>(m, "PackedModel")
        .def(py::init<>())
        .def_readwrite("vdj", &PackedModel::vdj)
        .def_readwrite("maxpal_v3", &PackedModel::maxpal_v3)
        .def_readwrite("maxpal_j5", &PackedModel::maxpal_j5)
        .def_readwrite("maxpal_d5", &PackedModel::maxpal_d5)
        .def_readwrite("maxpal_d3", &PackedModel::maxpal_d3)
        .def_readwrite("germline_v_end", &PackedModel::germline_v_end)
        .def_readwrite("germline_j_start", &PackedModel::germline_j_start)
        .def_readwrite("germline_d_start", &PackedModel::germline_d_start)
        .def_readwrite("germline_d_end", &PackedModel::germline_d_end)
        .def_readwrite("cut_v", &PackedModel::cut_v)
        .def_readwrite("cut_j", &PackedModel::cut_j)
        .def_readwrite("cut_d", &PackedModel::cut_d)
        .def_readwrite("func_v", &PackedModel::func_v)
        .def_readwrite("func_j", &PackedModel::func_j)
        .def_readwrite("func_d", &PackedModel::func_d)
        .def_readwrite("pv", &PackedModel::pv)
        .def_readwrite("pj", &PackedModel::pj)
        .def_readwrite("pjv", &PackedModel::pjv)
        .def_readwrite("pd_given_j", &PackedModel::pd_given_j)
        .def_readwrite("nbins_v", &PackedModel::nbins_v)
        .def_readwrite("nbins_j", &PackedModel::nbins_j)
        .def_readwrite("nbins_d5", &PackedModel::nbins_d5)
        .def_readwrite("nbins_d3", &PackedModel::nbins_d3)
        .def_readwrite("del_v", &PackedModel::del_v)
        .def_readwrite("del_j", &PackedModel::del_j)
        .def_readwrite("del_d", &PackedModel::del_d)
        .def_readwrite("ins_vd", &PackedModel::ins_vd)
        .def_readwrite("ins_dj", &PackedModel::ins_dj)
        .def_readwrite("ins_vj", &PackedModel::ins_vj)
        .def_readwrite("R_vd", &PackedModel::R_vd)
        .def_readwrite("R_dj", &PackedModel::R_dj)
        .def_readwrite("R_vj", &PackedModel::R_vj)
        .def_readwrite("bias_vd", &PackedModel::bias_vd)
        .def_readwrite("bias_dj", &PackedModel::bias_dj)
        .def_readwrite("bias_vj", &PackedModel::bias_vj)
        .def_readwrite("dd", &PackedModel::dd)
        .def_readwrite("p_nd1", &PackedModel::p_nd1)
        .def_readwrite("p_nd2", &PackedModel::p_nd2)
        .def_readwrite("pd2_given_d1", &PackedModel::pd2_given_d1)
        .def_readwrite("joint_history", &PackedModel::joint_history)
        .def_readwrite("q_tandem", &PackedModel::q_tandem)
        .def_readwrite("del_d_tandem", &PackedModel::del_d_tandem)
        .def_readwrite("tandem_forbidden_dj", &PackedModel::tandem_forbidden_dj)
        .def_readwrite("tandem_forbidden_dd", &PackedModel::tandem_forbidden_dd)
        .def_readwrite("del_d2", &PackedModel::del_d2)
        .def_readwrite("ins_dd", &PackedModel::ins_dd)
        .def_readwrite("R_dd", &PackedModel::R_dd)
        .def_readwrite("bias_dd", &PackedModel::bias_dd);

    m.def("pgen_nt", &vdjtools::pgen_nt, py::arg("model"), py::arg("cdr3"),
          py::arg("v_idx") = -1, py::arg("j_idx") = -1,
          py::call_guard<py::gil_scoped_release>(),
          "Generation probability of an int-coded nt CDR3; v_idx/j_idx = -1 sums over all genes.");
    m.def("pgen_aa", &vdjtools::pgen_aa, py::arg("model"), py::arg("aa"),
          py::arg("v_idx") = -1, py::arg("j_idx") = -1,
          py::call_guard<py::gil_scoped_release>(),
          "Generation probability of an amino-acid CDR3; v_idx/j_idx = -1 sums over all genes.");
    m.def("pgen_aa_hamming1", &vdjtools::pgen_aa_hamming1, py::arg("model"), py::arg("aa"),
          py::arg("v_idx") = -1, py::arg("j_idx") = -1,
          py::call_guard<py::gil_scoped_release>(),
          "Total Pgen of the amino-acid CDR3 and all its Hamming-1 neighbours (one substitution).");
    m.def("pgen_aa_degenerate", &vdjtools::pgen_aa_degenerate, py::arg("model"), py::arg("allowed"),
          py::arg("v_idx") = -1, py::arg("j_idx") = -1,
          py::arg("n_region_start") = -1, py::arg("n_region_end") = -1,
          py::arg("origin_position") = -1, py::arg("origin_pattern") = -1,
          py::call_guard<py::gil_scoped_release>(),
          "Total Pgen of every amino-acid CDR3 matching a motif: allowed[c] is the string of "
          "residues permitted at position c ('' or a set containing 'X' = wildcard). The codon "
          "masks are built here, never in Python; a non-amino-acid character raises ValueError.");
    m.def("pgen_aa_degenerate_batch", &vdjtools::pgen_aa_degenerate_batch, py::arg("model"),
          py::arg("allowed"), py::arg("v_idxs") = std::vector<int>{},
          py::arg("j_idxs") = std::vector<int>{}, py::arg("threads") = 0,
          py::arg("n_regions") = std::vector<std::pair<int,int>>{},
          py::arg("origin_codons") = std::vector<std::pair<int,int>>{},
          py::call_guard<py::gil_scoped_release>(),
          "Batch pgen_aa_degenerate over many motifs, parallelized across queries and "
          "bitwise-identical to the per-query calls; threads=0 -> serial (Python APIs resolve allocation).");
    m.def("codon_origin_amino_acids", &vdjtools::codon_origin_amino_acids,
          py::arg("patterns"),py::call_guard<py::gil_scoped_release>(),
          "Genetic-code possibilities under local immutable-letter patterns; no model probability or selection.");
    m.def("codon_origin_posterior_batch",
          [](const PackedModel& model, const std::vector<std::string>& seqs,
             const std::vector<std::vector<int>>& positions, const std::vector<int>& v_idxs,
             const std::vector<int>& j_idxs, int threads) {
              CodonOriginPosteriorBatch b;
              {
                  py::gil_scoped_release nogil;
                  b=vdjtools::codon_origin_posterior_batch(model,seqs,positions,v_idxs,j_idxs,threads);
              }
              py::dict out;
              auto ints=[](const std::vector<int>& v) { return py::array_t<int>(v.size(),v.data()); };
              out["row"]=ints(b.row); out["position"]=ints(b.position); out["pattern"]=ints(b.pattern);
              out["probability"]=py::array_t<double>(b.probability.size(),b.probability.data());
              return out;
          }, py::arg("model"),py::arg("seqs"),py::arg("positions"),
          py::arg("v_idxs")=std::vector<int>{},py::arg("j_idxs")=std::vector<int>{},py::arg("threads")=0,
          "Exact sparse local G/P/N and immutable-letter posterior from the existing masked engine.");
    m.def("n_region_posterior_batch", &vdjtools::n_region_posterior_batch,
          py::arg("model"), py::arg("seqs"), py::arg("positions"),
          py::arg("v_idxs") = std::vector<int>{}, py::arg("j_idxs") = std::vector<int>{},
          py::arg("threads") = 0, py::call_guard<py::gil_scoped_release>(),
          "Exact pure-N codon posterior from existing sum-product recurrences; NaN for unsupported AA queries.");
    m.def("pgen_aa_batch", &vdjtools::pgen_aa_batch, py::arg("model"), py::arg("seqs"),
          py::arg("v_idxs") = std::vector<int>{}, py::arg("j_idxs") = std::vector<int>{},
          py::arg("mismatches") = 0, py::arg("threads") = 0, py::arg("anchored_only") = false,
          py::arg("approximate_tandem") = false,
          py::call_guard<py::gil_scoped_release>(),
          "Batch aa Pgen over many CDR3s, parallelized across sequences (mismatches=1 -> Hamming-1 "
          "ball). Exact by default; approximate_tandem explicitly requests supported rank-one history weights. "
          "Threads preserve outputs within a mode; threads=0 -> serial (Python APIs resolve allocation).");

    m.def("pgen_weighted",
          [](const vdjtools::PackedModel& model, const std::vector<double>& weights,
             int v_idx, int j_idx, bool stop_free) {
              if (weights.empty() || weights.size() % 4 != 0)
                  throw std::invalid_argument("weights must be junction-length by 4");
              for (double x : weights)
                  if (!std::isfinite(x) || x < 0.0)
                      throw std::invalid_argument("emission weights must be finite and nonnegative");
              return vdjtools::pgen_weighted(model, weights.data(),
                                             static_cast<int>(weights.size()) / 4, v_idx, j_idx,
                                             stop_free);
          },
          py::arg("model"), py::arg("weights"), py::arg("v_idx") = -1, py::arg("j_idx") = -1,
          py::arg("stop_free") = true, py::call_guard<py::gil_scoped_release>(),
          "Weighted-emission nucleotide Pgen: sum over every junction the model can generate, each "
          "weighted by the product of its per-position base weights (row-major, length 4N).");
    m.def("pgen_weighted_batch", &vdjtools::pgen_weighted_batch, py::arg("model"),
          py::arg("weights"), py::arg("v_idxs") = std::vector<int>{},
          py::arg("j_idxs") = std::vector<int>{}, py::arg("stop_free") = true,
          py::arg("threads") = 0, py::call_guard<py::gil_scoped_release>(),
          "Batch pgen_weighted, parallelized across queries; bitwise-identical to the serial loop.");

    // Admission counts packed capacities and all simultaneously live DP families.
    // The model already exists: including it is conservative for remaining-memory guards.
    m.def("_selection_workspace_bytes", [](const PackedModel& model, size_t max_aa,
                                           size_t queries, int threads) {
        if (threads < 0 || max_aa > static_cast<size_t>(INT_MAX / 3))
            throw std::invalid_argument("invalid selection workspace dimensions");
        size_t total = sizeof(PackedModel);
        auto add = [&](size_t count, size_t width) {
            if (width && count > (SIZE_MAX - total) / width)
                throw std::length_error("selection workspace size overflows");
            total += count * width;
        };
        auto product = [](size_t a, size_t b) {
            if (b && a > SIZE_MAX / b) throw std::length_error("selection workspace size overflows");
            return a * b;
        };
        auto vector_bytes = [&](const auto& values) { add(values.capacity(), sizeof(values[0])); };
        for (const auto* v : {&model.pv, &model.pj, &model.pjv, &model.pd_given_j,
             &model.del_v, &model.del_j, &model.del_d, &model.ins_vd, &model.ins_dj,
             &model.ins_vj, &model.R_vd, &model.R_dj, &model.R_vj, &model.bias_vd,
             &model.bias_dj, &model.bias_vj, &model.q_tandem, &model.del_d_tandem,
             &model.pd2_given_d1, &model.del_d2, &model.ins_dd, &model.R_dd, &model.bias_dd})
            vector_bytes(*v);
        vector_bytes(model.func_v); vector_bytes(model.func_j); vector_bytes(model.func_d);
        vector_bytes(model.tandem_forbidden_dj); vector_bytes(model.tandem_forbidden_dd);
        size_t longest_d = 0;
        for (const auto* cuts : {&model.cut_v, &model.cut_j, &model.cut_d}) {
            vector_bytes(*cuts);
            for (const auto& cut : *cuts) vector_bytes(cut);
        }
        for (const auto& cut : model.cut_d) longest_d = std::max(longest_d, cut.size());
        // Prefix tables and the retained-D table still use signed-int indices.
        if (max_aa * 3 + 1 > static_cast<size_t>(INT_MAX) / std::max(size_t{100}, longest_d + 1))
            throw std::invalid_argument("selection query exceeds kernel indexing capacity");
        const size_t V = model.nV(), J = model.nJ(), D = model.nD();
        // Python cross-join/weights plus native input and J-specific V choices.
        add(product(V, J), 128 + sizeof(double) * 2);
        add(product(J, D), sizeof(double) * 2);
        add(D, sizeof(long double) * 2);
        // Python/native strings, masks, output vectors and list/array elements.
        add(queries, max_aa * 16 + 512);
        const size_t boundaries = max_aa * 3 + 1;
        const size_t workers = std::min(queries, static_cast<size_t>(std::max(1, threads)));
        // Left/right/seed/middle/coefficient matrices, two prefix preparations,
        // single-D retained-length table, reductions and per-boundary flags.
        // Sum the sequential phase families rather than assuming they overlap less.
        const size_t doubles_per_boundary = 25 * (D + J + 12) + 2 * 116 + longest_d + 1 + 21 + 4;
        const size_t bytes_before_workers = total;
        add(boundaries, doubles_per_boundary * sizeof(double) + 128);
        add(D + J + 64, 256);
        add(longest_d + 1, 32);
        add(1, 16384);
        const size_t per_worker = total - bytes_before_workers;
        total = bytes_before_workers;
        add(workers, per_worker);
        return total;
    }, py::arg("model"), py::arg("max_aa"), py::arg("queries"), py::arg("threads"));

    m.def("selection_pgen_aa_batch", &vdjtools::selection_pgen_aa_batch,
          py::arg("model"), py::arg("seqs"), py::arg("vj_weights"), py::arg("threads") = 0,
          py::call_guard<py::gil_scoped_release>(),
          "Gene-selection-weighted AA mass in one batch; source parameters remain unchanged.");

    py::class_<vdjtools::AaScenario>(m, "AaScenario")
        .def_readonly("w", &vdjtools::AaScenario::w)
        .def_readonly("v", &vdjtools::AaScenario::v)
        .def_readonly("len_v", &vdjtools::AaScenario::len_v)
        .def_readonly("j", &vdjtools::AaScenario::j)
        .def_readonly("len_j", &vdjtools::AaScenario::len_j)
        .def_readonly("d", &vdjtools::AaScenario::d)
        .def_readonly("idx5", &vdjtools::AaScenario::idx5)
        .def_readonly("idx3", &vdjtools::AaScenario::idx3)
        .def_readonly("pos", &vdjtools::AaScenario::pos)
        .def_readonly("d2", &vdjtools::AaScenario::d2)
        .def_readonly("idx5_2", &vdjtools::AaScenario::idx5_2)
        .def_readonly("idx3_2", &vdjtools::AaScenario::idx3_2)
        .def_readonly("pos2", &vdjtools::AaScenario::pos2);
    m.def("translate_junctions", &vdjtools::translate_junctions, py::arg("seqs"),
          py::arg("threads") = 0, py::call_guard<py::gil_scoped_release>(),
          "Translate junction nucleotides the legacy-converter way and collapse the non-coding "
          "runs, for a whole column at once: to_unified_cdr3aa(translate(nt)). An out-of-frame "
          "junction is translated inward from both ends with the untranslatable middle collapsed "
          "to '_'. threads=0 -> serial (Python APIs resolve allocation).");

    m.def("pgen_nt_batch", &vdjtools::pgen_nt_batch, py::arg("model"), py::arg("seqs"),
          py::arg("v_idxs") = std::vector<int>{}, py::arg("j_idxs") = std::vector<int>{},
          py::arg("threads") = 0, py::call_guard<py::gil_scoped_release>(),
          "Batch nucleotide Pgen over many sequences, parallelized across sequences and identical "
          "to the per-sequence calls at any thread count. Raises on a non-ACGT base. threads=0 -> "
          "auto.");

    m.def("best_aa_scenarios", &vdjtools::best_aa_scenarios, py::arg("model"), py::arg("aa"),
          py::arg("v_idx") = -1, py::arg("j_idx") = -1, py::arg("k") = 8,
          py::call_guard<py::gil_scoped_release>(),
          "Top-k recombination scenarios for an amino-acid CDR3 by joint max-product weight — the "
          "argmax counterpart of pgen_aa, over the same Pi_L*Pi_R transfer matrix.");
    m.def("best_aa_scenarios_batch",
          [](const PackedModel& mm, const std::vector<std::string>& seqs,
             const std::vector<int>& v_idxs, const std::vector<int>& j_idxs, int k, int threads) {
              AaScenarioBatch b;
              {
                  py::gil_scoped_release nogil;
                  b = vdjtools::best_aa_scenarios_batch(mm, seqs, v_idxs, j_idxs, k, threads);
              }
              // One numpy column per field, so k scenarios per query never become Python objects.
              py::dict out;
              auto ints = [](const std::vector<int>& v) { return py::array_t<int>(v.size(), v.data()); };
              out["row"] = ints(b.row);
              out["rank"] = ints(b.rank);
              out["w"] = py::array_t<double>(b.w.size(), b.w.data());
              out["v"] = ints(b.v);
              out["len_v"] = ints(b.len_v);
              out["j"] = ints(b.j);
              out["len_j"] = ints(b.len_j);
              out["d"] = ints(b.d);
              out["idx5"] = ints(b.idx5);
              out["idx3"] = ints(b.idx3);
              out["pos"] = ints(b.pos);
              out["d2"] = ints(b.d2); out["idx5_2"] = ints(b.idx5_2);
              out["idx3_2"] = ints(b.idx3_2); out["pos2"] = ints(b.pos2);
              return out;
          },
          py::arg("model"), py::arg("seqs"), py::arg("v_idxs") = std::vector<int>{},
          py::arg("j_idxs") = std::vector<int>{}, py::arg("k") = 8, py::arg("threads") = 0,
          "Batch best_aa_scenarios over many CDR3s, parallelized across sequences and identical to "
          "the per-sequence calls; returns one numpy column per scenario field, with 'row' indexing "
          "seqs and 'rank' the position within that row's top-k. threads=0 -> serial (Python APIs resolve allocation).");

    m.def("infer_nt_batch",
          [](const PackedModel& mm, const std::vector<std::string>& aas,
             const std::vector<std::vector<int>>& v_alts,
             const std::vector<std::vector<int>>& j_alts, int k, int threads) {
              std::vector<vdjtools::InferNt> got;
              {
                  py::gil_scoped_release nogil;
                  got = vdjtools::infer_nt_batch(mm, aas, v_alts, j_alts, k, threads);
              }
              // One column per field: a declined row is present with ok=false, never absent, so
              // the caller can join positionally without working out which rows went missing.
              size_t n = got.size();
              std::vector<int8_t> ok(n);
              std::vector<std::string> nt(n);
              std::vector<int> v(n), len_v(n), j(n), len_j(n), d(n), d_start(n), d_end(n), nc(n);
              std::vector<int> d2(n), d2_start(n), d2_end(n);
              std::vector<double> pgen(n), scen_p(n), runner(n);
              for (size_t i = 0; i < n; ++i) {
                  const auto& r = got[i];
                  ok[i] = static_cast<int8_t>(r.ok);
                  nt[i] = r.nt;
                  v[i] = r.v; len_v[i] = r.len_v; j[i] = r.j; len_j[i] = r.len_j;
                  d[i] = r.d; d_start[i] = r.d_start; d_end[i] = r.d_end;
                  d2[i] = r.d2; d2_start[i] = r.d2_start; d2_end[i] = r.d2_end;
                  nc[i] = r.n_candidates;
                  pgen[i] = r.pgen; scen_p[i] = r.scenario_p; runner[i] = r.runner_up_pgen;
              }
              auto ints = [](const std::vector<int>& x) {
                  return py::array_t<int>(x.size(), x.data());
              };
              auto dbls = [](const std::vector<double>& x) {
                  return py::array_t<double>(x.size(), x.data());
              };
              py::dict out;
              out["ok"] = py::array_t<int8_t>(ok.size(), ok.data());
              out["cdr3_nt"] = py::cast(nt);
              out["v"] = ints(v); out["len_v"] = ints(len_v);
              out["j"] = ints(j); out["len_j"] = ints(len_j);
              out["d"] = ints(d); out["d_start"] = ints(d_start); out["d_end"] = ints(d_end);
              out["d2"] = ints(d2); out["d2_start"] = ints(d2_start); out["d2_end"] = ints(d2_end);
              out["n_candidates"] = ints(nc);
              out["pgen"] = dbls(pgen); out["scenario_p"] = dbls(scen_p);
              out["runner_up_pgen"] = dbls(runner);
              return out;
          },
          py::arg("model"), py::arg("aas"), py::arg("v_alts"), py::arg("j_alts"),
          py::arg("k") = 8, py::arg("threads") = 0,
          "infer_nt over a whole table: scenario search, codon reconstruction and the exact "
          "marginal re-score, all native and parallelized across rows. v_alts[i]/j_alts[i] are the "
          "gene indices to search for row i (one = a pin, several = search all, [-1] or empty = "
          "marginalize); an empty aas[i] declines that row. threads=0 -> serial (Python APIs resolve allocation).");

    m.def("align_init_votes",
          [](const PackedModel& mm, const std::vector<std::string>& seqs, bool joint) {
              vdjtools::AlignVotes a;
              {
                  py::gil_scoped_release nogil;
                  a = vdjtools::align_init_votes(mm, seqs, joint);
              }
              py::dict out;
              auto dbl = [](const std::vector<double>& x) {
                  return py::array_t<double>(x.size(), x.data());
              };
              out["v"] = dbl(a.v); out["j"] = dbl(a.j); out["vj"] = dbl(a.vj);
              return out;
          },
          py::arg("model"), py::arg("seqs"), py::arg("joint") = false,
          // NOTE: no call_guard -- the lambda releases the GIL itself, and doing both asserts
          // inside pybind11 (`PyGILState_Check` in gil.h).
          "Alignment-vote seeding for EM: each read votes its longest-matching V and J germline, "
          "the vote split across every gene tied for the longest match. Accumulated in read order, "
          "so the result is bitwise-identical to the Python reference.");

    m.def("generate_batch",
          [](const PackedModel& mm, int n, uint64_t seed, bool productive_only, int threads) {
              vdjtools::GenBatch b;
              {
                  py::gil_scoped_release nogil;
                  b = vdjtools::generate_batch(mm, n, seed, productive_only, threads);
              }
              auto ints = [](const std::vector<int>& x) {
                  return py::array_t<int>(x.size(), x.data());
              };
              py::dict out;
              out["junction_nt"] = py::cast(b.nt);
              out["junction_aa"] = py::cast(b.aa);
              out["v"] = ints(b.v); out["d"] = ints(b.d);
              out["d2"] = ints(b.d2); out["j"] = ints(b.j);
              out["productive"] = py::array_t<int8_t>(b.productive.size(), b.productive.data());
              return out;
          },
          py::arg("model"), py::arg("n"), py::arg("seed") = 0, py::arg("productive_only") = false,
          py::arg("threads") = 0,
          "Ancestral sampling from the model, natively. Every draw is seeded from (seed, slot), so "
          "the result depends on the seed and the row index alone and never on the thread count. A "
          "DIFFERENT random stream from the Python reference sampler: the two agree in "
          "distribution, not sequence by sequence.");

    py::class_<Counts>(m, "Counts")
        .def_readonly("n_scoreable", &Counts::n_scoreable)
        .def_readonly("error_mismatches", &Counts::error_mismatches)
        .def_readonly("error_nt", &Counts::error_nt)
        .def_readonly("pruned_mass_fraction_sum", &Counts::pruned_mass_fraction_sum)
        .def_readonly("pruned_mass_fraction_max", &Counts::pruned_mass_fraction_max)
        .def_readonly("n_pruned_observations", &Counts::n_pruned_observations)
        .def_readonly("v_choice", &Counts::v_choice)
        .def_readonly("j_choice", &Counts::j_choice)
        .def_readonly("d_gene", &Counts::d_gene)
        .def_readonly("v_3_del", &Counts::v_3_del)
        .def_readonly("j_5_del", &Counts::j_5_del)
        .def_readonly("d_del", &Counts::d_del)
        .def_readonly("ins_vd", &Counts::ins_vd)
        .def_readonly("ins_dj", &Counts::ins_dj)
        .def_readonly("ins_vj", &Counts::ins_vj)
        .def_readonly("dinucl_vd", &Counts::dinucl_vd)
        .def_readonly("dinucl_dj", &Counts::dinucl_dj)
        .def_readonly("dinucl_vj", &Counts::dinucl_vj)
        .def_readonly("first_vd", &Counts::first_vd)
        .def_readonly("first_dj", &Counts::first_dj)
        .def_readonly("first_vj", &Counts::first_vj)
        .def_readonly("first_dd", &Counts::first_dd)
        .def_readonly("history_single", &Counts::history_single)
        .def_readonly("history_tandem", &Counts::history_tandem)
        .def_readonly("d_tandem_del", &Counts::d_tandem_del)
        .def_readonly("n_d", &Counts::n_d)
        .def_readonly("d2_gene", &Counts::d2_gene)
        .def_readonly("d2_del", &Counts::d2_del)
        .def_readonly("ins_dd", &Counts::ins_dd)
        .def_readonly("dinucl_dd", &Counts::dinucl_dd);

    m.def("make_counts", &vdjtools::make_counts, py::arg("model"));
    m.def("estep_batch", &vdjtools::estep_batch, py::arg("model"), py::arg("seqs"),
          py::arg("vmasks"), py::arg("jmasks"), py::arg("dmasks"), py::arg("counts"),
          py::arg("threads") = 0, py::arg("dd_allowed") = std::vector<int>{},
          py::arg("d2masks") = std::vector<std::vector<int>>{},
          py::arg("error_rate") = 0.0, py::arg("prune_ratio") = 0.0,
          py::call_guard<py::gil_scoped_release>(),
          "One EM E-step: accumulate soft counts, return summed log-likelihood over scoreable reads. "
          "error_rate enables retained-germline substitution emissions (default 0: exact). "
          "Observations must contain ACGT indices 0..3; sequencing IUPAC normalization belongs to Python ingress. "
          "prune_ratio=0 is exact; otherwise conservative complete-scenario cell pruning records actual omitted mass. "
          "threads=0 -> serial (Python APIs resolve allocation); "
          "dd_allowed (per-read 0/1, empty=all) gates the n_D=2 tandem E-step. "
          "d2masks optionally restrict D2 separately; absent/empty means unrestricted.");

    // --- iNEXT size-based diversity kernel (Phase 2) ---
    py::class_<vdjtools::InextCurve>(m, "InextCurve")
        .def_readonly("qD", &vdjtools::InextCurve::qD)
        .def_readonly("coverage", &vdjtools::InextCurve::coverage);

    py::class_<vdjtools::InextSample>(m, "InextSample")
        .def_readonly("qD", &vdjtools::InextSample::qD)
        .def_readonly("coverage", &vdjtools::InextSample::coverage)
        .def_readonly("se", &vdjtools::InextSample::se);

    m.def("inext_digamma", &vdjtools::digamma, py::arg("x"),
          "Digamma (psi) function; matches scipy.special.digamma.");

    m.def("inext_curve", &vdjtools::inext_curve,
          py::arg("counts"), py::arg("q_list"), py::arg("sizes"),
          py::call_guard<py::gil_scoped_release>(),
          "Deterministic size-based R/E point curve + sample coverage. Returns an "
          "InextCurve with .qD ([n_orders][n_sizes]) and .coverage ([n_sizes]).");

    m.def("inext_bootstrap", &vdjtools::inext_bootstrap,
          py::arg("counts"), py::arg("q_list"), py::arg("sizes"),
          py::arg("nboot"), py::arg("seed"),
          py::call_guard<py::gil_scoped_release>(),
          "Bootstrap standard errors of qD(m) via the augmented assemblage; returns "
          "an [n_orders][n_sizes] SE matrix.");

    m.def("inext_batch", &vdjtools::inext_batch,
          py::arg("samples"), py::arg("sample_sizes"), py::arg("q_list"),
          py::arg("nboot"), py::arg("seed"), py::arg("threads"),
          py::call_guard<py::gil_scoped_release>(),
          "Point curve + bootstrap SE for many samples, parallelized across samples. "
          "Returns a list of InextSample (one per input sample).");

    // --- (V gene x k-mer) sparse profile kernel ---
    py::class_<KmerRow>(m, "KmerRow")
        .def_readonly("codes", &vdjtools::KmerRow::codes)
        .def_readonly("weights", &vdjtools::KmerRow::weights);

    m.def("kmer_code_space", &vdjtools::kmer_code_space,
          py::arg("pattern"), py::arg("n_alphabet"), py::arg("n_v"),
          "Size of the (V x k-mer) code space for a pattern/alphabet/V configuration. Raises "
          "rather than wrapping: an overflow would alias distinct k-mers onto one code.");

    m.def("kmer_row", &vdjtools::kmer_row,
          py::arg("junctions"), py::arg("v_codes"), py::arg("weights"), py::arg("pattern"),
          py::arg("alphabet"), py::arg("n_alphabet"), py::arg("n_v"), py::arg("flank"),
          py::call_guard<py::gil_scoped_release>(),
          "Aggregated sparse (V, k-mer) profile of one repertoire, without materialising the "
          "k-mer explosion. Returns a KmerRow with sorted unique .codes and aligned .weights.");

    m.def("kmer_rows", &vdjtools::kmer_rows,
          py::arg("junctions"), py::arg("v_codes"), py::arg("weights"), py::arg("pattern"),
          py::arg("alphabet"), py::arg("n_alphabet"), py::arg("n_v"), py::arg("flank"),
          py::arg("threads"),
          py::call_guard<py::gil_scoped_release>(),
          "kmer_row over many repertoires, parallelized across samples; input order preserved.");

    // `lookup`, `v_codes` and `weights` come in as numpy buffers and are read in place. Bound as
    // std::vector pybind11 would copy them on every call; for an 8.16M-entry lookup that alone
    // was 5x the kernel's own cost.
    m.def("kmer_gather",
          [](const std::vector<std::string>& junctions,
             py::array_t<int32_t, py::array::c_style | py::array::forcecast> v_codes,
             py::array_t<double, py::array::c_style | py::array::forcecast> weights,
             const std::vector<uint8_t>& pattern, const std::vector<int8_t>& alphabet,
             py::array_t<int32_t, py::array::c_style | py::array::forcecast> lookup,
             int32_t n_alphabet, int32_t n_v, int32_t flank, int32_t n_columns) {
              if (v_codes.ndim() != 1 || weights.ndim() != 1 || lookup.ndim() != 1)
                  throw std::invalid_argument("v_codes, weights and lookup must be 1-D");
              if (v_codes.shape(0) != weights.shape(0))
                  throw std::invalid_argument("v_codes and weights must be the same length");
              const int32_t* vptr = v_codes.data();
              const double* wptr = weights.data();
              const int32_t* lptr = lookup.data();
              const auto n = static_cast<std::size_t>(v_codes.shape(0));
              const auto lsize = static_cast<int64_t>(lookup.shape(0));
              py::gil_scoped_release release;
              return vdjtools::kmer_gather(junctions, vptr, wptr, n, pattern, alphabet, lptr,
                                           lsize, n_alphabet, n_v, flank, n_columns);
          },
          py::arg("junctions"), py::arg("v_codes"), py::arg("weights"), py::arg("pattern"),
          py::arg("alphabet"), py::arg("lookup"), py::arg("n_alphabet"), py::arg("n_v"),
          py::arg("flank"), py::arg("n_columns"),
          "Accumulate one repertoire directly onto a frozen vocabulary: one array lookup and "
          "one add per k-mer occurrence, no sort. The scoring hot path.");

    m.def("kmer_document_frequency", &vdjtools::kmer_document_frequency,
          py::arg("rows"), py::arg("n_codes"),
          py::call_guard<py::gil_scoped_release>(),
          "Per-code count of how many rows contain it -- the corpus statistic a vocabulary cut "
          "and an IDF are built from.");
}
