#include <algorithm>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include "fft-tn-quadp/fft_tn.hpp"
#include "TensorQuadOperation/generic_construction.hpp"
#include "type_int128.h"
#include "fft-tn-quadp/test_common.hpp"

using fft_tn_quadp::FFTmps;
namespace fft_tn_test = fft_tn_quadp::fft_tn_test;

namespace {

std::vector<std::size_t> make_sampled_fft_indices(
    std::size_t N,
    std::size_t sample_count)
{
    std::vector<std::size_t> indices{
        0, 1, N / 2 - 1, N / 2, N / 2 + 1, N - 2, N - 1
    };

    std::mt19937_64 rng(42);
    std::uniform_int_distribution<std::size_t> dist(0, N - 1);
    while (indices.size() < sample_count) {
        const std::size_t index = dist(rng);
        if (std::find(indices.begin(), indices.end(), index) == indices.end())
            indices.push_back(index);
    }

    std::sort(indices.begin(), indices.end());
    return indices;
}

} // namespace

TEST_CASE("FFT discontinuities use the original grid's interior indices", "[fft][double][discontinuities]")
{
    using Complex = std::complex<double>;
    using Sint = util::i128;
    using TensorQuadOperation::analytic_mps_construction::make_one_mps;
    const bool loopless = GENERATE(false, true);
    const int padding = GENERATE(0, 1);
    CAPTURE(loopless, padding);

    auto transform = [&](int bits, const std::vector<double>& points) {
        // Substitute the identity for the QFT to inspect the corrected MSB-first samples.
        const auto identity = TensorQuadOperation::MPO<Complex>::from_mps(
            make_one_mps<Complex>(bits + padding));
        FFTmps<Complex, Sint> fft(make_one_mps<Complex>(bits), {0., 1., bits}, identity, padding);
        const std::vector<Complex> left_limits(points.size(), Complex(3));
        if (loopless)
            fft.fft_discontinuous_loopless(points, left_limits, 1., /*do_shift=*/false);
        else
            fft.fft_discontinuous_with_loop(points, left_limits, 1., /*do_shift=*/false);
        return fft;
    };

    SECTION("adding half to an exact odd index would round it up") {
        constexpr int bits = 53;
        constexpr Sint index = (Sint(1) << 52) + 1;
        const qtgrid::QTGrid<double, Sint> grid(0., 1., bits);
        const auto fft = transform(bits, {grid.index_to_coord(index)});
        const double scale = std::sqrt(std::ldexp(1., bits + padding)) * grid.get_dx() / (2 * pi<double>());
        auto sample = [&](Sint i) {
            auto id = grid.index_to_id(i);
            id.resize(bits + padding, 0);
            std::reverse(id.begin(), id.end());
            return fft.eval(id) / scale;
        };
        REQUIRE(std::abs(sample(index) - 2.) < 1e-6);
        REQUIRE(std::abs(sample(index + 1) - 1.) < 1e-6);
    }

    SECTION("endpoints, padding and duplicate slots are not interior discontinuities") {
        for (double x : {0., 0.01, 0.9375, 1., 1.25}) {
            CAPTURE(x);
            REQUIRE_THROWS_AS(transform(3, {x}), std::invalid_argument);
        }
        REQUIRE_THROWS_AS(transform(3, {0.5, 0.51}), std::invalid_argument);
        REQUIRE_THROWS_AS(transform(3, {0.5, 0.25}), std::invalid_argument);
    }
}

TEST_CASE("FFT error reports distinguish zero matches from mismatches", "[fft][double][errors]")
{
    using Complex = std::complex<double>;
    using TensorQuadOperation::analytic_mps_construction::make_basis_mps;
    const qtgrid::QTGrid<double, long long> grid(0., 1., 2);
    auto reference = make_basis_mps<Complex>({0, 1});
    reference *= 2.;
    auto actual = make_basis_mps<Complex>({1, 0});
    actual *= Complex(3., -4.);
    const fft_tn_test::FFTReference<Complex> dense{4, {0., .25, .5, .75}, {0., 0., 2., 0.}};
    const fft_tn_test::SampledFFTReference<Complex> sampled{4, {0, 1, 2}, {0., .25, .5}, {0., 0., 2.}};
    const double inf = std::numeric_limits<double>::infinity();
    auto check = [&](const auto& error) {
        REQUIRE(error.abs_rel[0] == 0.);
        REQUIRE(error.abs_abs[1] == 5.);
        REQUIRE(error.real_rel[1] == -inf);
        REQUIRE(error.imag_rel[1] == inf);
        REQUIRE(error.abs_rel[1] == inf);
        REQUIRE(error.abs_rel[2] == 1.);
        REQUIRE(error.abs_rel_max == inf);
        REQUIRE(error.abs_rel_mean == inf);
    };
    check(fft_tn_test::error_reference_fft_mps(dense, actual));
    check(fft_tn_test::error_sampled_reference_fft_mps(sampled, actual));
    check(fft_tn_test::error_TT_on_grid_point(reference, actual, grid, 4));
}

TEST_CASE("FFT error sampling uses exact grid IDs and reports their coordinates", "[fft][double][errors]")
{
    using Complex = std::complex<double>;
    using Grid = qtgrid::QTGrid<double, util::i128>;
    using namespace TensorQuadOperation::analytic_mps_construction;
    using fft_tn_test::error_TT_on_grid_point;

    SECTION("wide indices survive coordinate aliasing") {
        const Grid grid(0., 1., 126);
        const auto id = grid.index_to_id((grid.get_N() - 1) / 3);
        REQUIRE(grid.coord_to_id(grid.id_to_coord(id)) != id);
        const auto basis = make_basis_mps<Complex>(id);
        const auto error = error_TT_on_grid_point(basis, make_one_mps<Complex>(126), grid, 4);
        REQUIRE(error.l_ref == std::vector<Complex>{0., 1., 0., 0.});
    }

    const auto ones = make_one_mps<Complex>(3);
    const Grid grid(1., 9., 3);
    SECTION("uniform indices round ties upward and may repeat") {
        const auto uniform = error_TT_on_grid_point(ones, ones, grid, 3);
        REQUIRE(uniform.l_point == std::vector<double>{1., 5., 8.});
        const auto repeated = error_TT_on_grid_point(ones, ones, grid, 9);
        REQUIRE(repeated.l_point == std::vector<double>{1., 2., 3., 4., 5., 5., 6., 7., 8.});
    }
    SECTION("logarithmic samples report the snapped coordinates") {
        const auto logarithmic = error_TT_on_grid_point(ones, ones, grid, 3, true);
        REQUIRE(logarithmic.l_point == std::vector<double>{1., 3., 8.});
        REQUIRE_THROWS_AS(error_TT_on_grid_point(ones, ones, Grid(0., 1., 3), 3, true),
                          std::invalid_argument);
    }
    SECTION("one sample uses the first grid point; zero samples are invalid") {
        for (bool logarithmic : {false, true}) {
            REQUIRE(error_TT_on_grid_point(ones, ones, grid, 1, logarithmic).l_point ==
                    std::vector<double>{1.});
            REQUIRE_THROWS_AS(error_TT_on_grid_point(ones, ones, grid, 0, logarithmic),
                              std::invalid_argument);
        }
    }
}

TEST_CASE("double FFT test data can be saved and reloaded", "[fft][double]")
{
    using Sint = util::i128;
    using RealT = double;
    using ComplexT = std::complex<RealT>;

    constexpr int n_bit = 14;
    constexpr int n_iter = 10;
    constexpr int padding_bit = 10;
    constexpr std::size_t N = std::size_t(1) << n_bit;
    constexpr std::size_t padded_N = N << padding_bit;
    constexpr std::size_t padded_sample_count = 128;
    const std::string output_path = "test/output/fft-tn-quadp/fft_test";

    std::filesystem::create_directories(output_path);

    const auto& functions =
        fft_tn_test::fft_test_functions<ComplexT>();

    // Catch2 re-enters the test case for every SECTION. Generate the shared
    // TCI data only once per test process.
    static bool data_initialized = false;
    if (!data_initialized) {
        for (const auto& function : functions) {
            fft_tn_test::tci_function_for_test<ComplexT, Sint>(
                output_path, "double", function, n_bit, n_iter);
        }
        data_initialized = true;
    }

    for (const auto& function : functions) {
        DYNAMIC_SECTION("function: " << function.name)
        {
            auto data = fft_tn_test::load_mps_and_grid<ComplexT, Sint>(
                output_path, "double", std::string(function.name), n_bit);

            REQUIRE_NOTHROW(
                fft_tn_test::verify_loaded_data(data, function, n_bit));

            const std::string prefix = output_path
                                     + "/double/"
                                     + std::string(function.name)
                                     + "_nB"
                                     + std::to_string(n_bit);

            const auto& discontinuities = data.discontinuities;
            const auto& left_values = data.f_discontinuities;

            const RealT tolerance =
                std::numeric_limits<RealT>::epsilon() * RealT(170);
            const RealT loop_tolerance =
                std::numeric_limits<RealT>::epsilon() * RealT(200);
            const RealT loopless_tolerance =
                std::numeric_limits<RealT>::epsilon() * RealT(132);
            const RealT padded_tolerance =
                std::numeric_limits<RealT>::epsilon() * RealT(1150);

            const std::vector<std::string> contraction_methods{
                "zip-up", "qrsvd", "optimize"
            };
            const std::size_t total_fft_cases =
                functions.size() * contraction_methods.size() * 8;
            for (const auto& contraction_method : contraction_methods) {
                DYNAMIC_SECTION("contraction method: " << contraction_method)
                {
                    auto check_error = [&](const char* fft_method,
                                           const auto& error,
                                           RealT tol) {
                        const std::size_t case_index =
                            fft_tn_test::next_fft_case_index();
                        std::cout << "\n[FFT case " << case_index << '/'
                                  << total_fft_cases << "; "
                                  << total_fft_cases - case_index
                                  << " remaining] " << function.name << " / "
                                  << contraction_method << " / " << fft_method
                                  << '\n';
                        std::cout << fft_method << " [" << contraction_method
                                  << "] reference error for " << function.name
                                  << ":\n" << error;
                        INFO(error);
                        std::ostringstream recap;
                        recap << std::scientific << std::setprecision(6)
                              << error.abs_abs_max << " <= " << tol;
                        INFO("FFT_RECAP " << recap.str());
                        REQUIRE(error.abs_abs_max <= tol);
                    };

                    SECTION("FFT without padding")
            {
                SECTION("Vanilla")
                {
                    const auto reference =
                        fft_tn_test::compute_reference_fft(function, N);
                    FFTmps<ComplexT, Sint> fft(prefix, "mpo_data/data/");
                    fft_tn_test::time_mpo_mps_case(contraction_method, [&] {
                        fft.fft_vanilla(/*do_shift=*/true, contraction_method);
                    });
                    const auto error = fft_tn_test::error_reference_fft_mps(
                        reference, fft.get_mps());
                    check_error("Vanilla FFT", error, tolerance);
                }

                SECTION("Trapezoid")
                {
                    const auto reference =
                        fft_tn_test::compute_trapezoid_reference_fft(function, N);
                    FFTmps<ComplexT, Sint> fft(prefix, "mpo_data/data/");
                    fft_tn_test::time_mpo_mps_case(contraction_method, [&] {
                        fft.fft_trapez(
                            data.f_b, /*do_shift=*/true, contraction_method);
                    });
                    const auto error = fft_tn_test::error_reference_fft_mps(
                        reference, fft.get_mps());
                    check_error("Trapezoid FFT", error, tolerance);
                }

                SECTION("Discontinuous with loop")
                {
                    const auto reference =
                        fft_tn_test::compute_discontinuous_reference_fft(
                            function, N, discontinuities, left_values);
                    FFTmps<ComplexT, Sint> fft(prefix, "mpo_data/data/");
                    fft_tn_test::time_mpo_mps_case(contraction_method, [&] {
                        fft.fft_discontinuous_with_loop(
                            discontinuities, left_values, data.f_b,
                            /*do_shift=*/true, contraction_method);
                    });
                    const auto error = fft_tn_test::error_reference_fft_mps(
                        reference, fft.get_mps());
                    check_error(
                        "Discontinuous FFT with loop", error, loop_tolerance);
                }

                SECTION("Discontinuous loopless")
                {
                    const auto reference =
                        fft_tn_test::compute_discontinuous_reference_fft(
                            function, N, discontinuities, left_values);
                    FFTmps<ComplexT, Sint> fft(prefix, "mpo_data/data/");
                    fft_tn_test::time_mpo_mps_case(contraction_method, [&] {
                        fft.fft_discontinuous_loopless(
                            discontinuities, left_values, data.f_b,
                            /*do_shift=*/true, contraction_method);
                    });
                    const auto error = fft_tn_test::error_reference_fft_mps(
                        reference, fft.get_mps());
                    check_error(
                        "Discontinuous loopless FFT", error, loopless_tolerance);
                }
            }

            SECTION("FFT with 10 padding bits")
            {
                const auto sampled_indices = make_sampled_fft_indices(
                    padded_N, padded_sample_count);

                SECTION("Vanilla")
                {
                    const auto reference =
                        fft_tn_test::compute_sampled_padded_reference_fft(
                            function, N, padding_bit, sampled_indices);
                    FFTmps<ComplexT, Sint> fft(
                        prefix, "mpo_data/data/", padding_bit);
                    fft_tn_test::time_mpo_mps_case(contraction_method, [&] {
                        fft.fft_vanilla(/*do_shift=*/true, contraction_method);
                    });
                    const auto error =
                        fft_tn_test::error_sampled_reference_fft_mps(
                            reference, fft.get_mps());
                    check_error("Padded vanilla FFT", error, padded_tolerance);
                }

                SECTION("Trapezoid")
                {
                    const auto reference =
                        fft_tn_test::compute_sampled_padded_reference_fft(
                            function, N, padding_bit, sampled_indices,
                            /*do_shift=*/true, /*use_trapezoid=*/true);
                    FFTmps<ComplexT, Sint> fft(
                        prefix, "mpo_data/data/", padding_bit);
                    fft_tn_test::time_mpo_mps_case(contraction_method, [&] {
                        fft.fft_trapez(
                            data.f_b, /*do_shift=*/true, contraction_method);
                    });
                    const auto error =
                        fft_tn_test::error_sampled_reference_fft_mps(
                            reference, fft.get_mps());
                    check_error("Padded trapezoid FFT", error, padded_tolerance);
                }

                SECTION("Discontinuous with loop")
                {
                    const auto reference =
                        fft_tn_test::compute_sampled_padded_reference_fft(
                            function, N, padding_bit, sampled_indices,
                            /*do_shift=*/true, /*use_trapezoid=*/true,
                            discontinuities, left_values);
                    FFTmps<ComplexT, Sint> fft(
                        prefix, "mpo_data/data/", padding_bit);
                    fft_tn_test::time_mpo_mps_case(contraction_method, [&] {
                        fft.fft_discontinuous_with_loop(
                            discontinuities, left_values, data.f_b,
                            /*do_shift=*/true, contraction_method);
                    });
                    const auto error =
                        fft_tn_test::error_sampled_reference_fft_mps(
                            reference, fft.get_mps());
                    check_error(
                        "Padded discontinuous FFT with loop",
                        error, padded_tolerance);
                }

                SECTION("Discontinuous loopless")
                {
                    const auto reference =
                        fft_tn_test::compute_sampled_padded_reference_fft(
                            function, N, padding_bit, sampled_indices,
                            /*do_shift=*/true, /*use_trapezoid=*/true,
                            discontinuities, left_values);
                    FFTmps<ComplexT, Sint> fft(
                        prefix, "mpo_data/data/", padding_bit);
                    fft_tn_test::time_mpo_mps_case(contraction_method, [&] {
                        fft.fft_discontinuous_loopless(
                            discontinuities, left_values, data.f_b,
                            /*do_shift=*/true, contraction_method);
                    });
                    const auto error =
                        fft_tn_test::error_sampled_reference_fft_mps(
                            reference, fft.get_mps());
                    check_error(
                        "Padded discontinuous loopless FFT",
                        error, padded_tolerance);
                }
            }
                }
            }
        }
    }
}
