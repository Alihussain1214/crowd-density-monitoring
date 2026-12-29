#include "hybrid_processor.h"

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <mpi.h>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

using crowd_hybrid::BoundingBox;
using crowd_hybrid::DensityThresholds;
using crowd_hybrid::Detection;
using crowd_hybrid::FrameInput;
using crowd_hybrid::HybridProcessor;
using crowd_hybrid::HybridStats;

namespace {

Detection make_person(double x1, double y1, double x2, double y2, double conf = 0.85) {
    Detection det;
    det.class_id = 0;
    det.class_name = "person";
    det.confidence = conf;
    det.bbox = BoundingBox{x1, y1, x2, y2};
    return det;
}

FrameInput make_four_person_frame(int idx) {
    FrameInput f;
    f.frame_index = idx;
    f.filename = "frame_" + std::to_string(idx) + ".jpg";
    f.image_width = 320;
    f.image_height = 240;
    f.detections = {
        make_person(10, 10, 50, 50),
        make_person(60, 20, 100, 60),
        make_person(200, 10, 240, 70),
        make_person(20, 150, 60, 210),
    };
    return f;
}

}  // namespace

int main(int argc, char* argv[]) {
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    assert(provided >= MPI_THREAD_FUNNELED);
    const std::string level_str = HybridProcessor::mpi_thread_level_name(provided);

    int omp_threads = 2;
    if (argc >= 2) {
        omp_threads = std::atoi(argv[1]);
    }
    if (omp_threads <= 0) {
        omp_threads = omp_get_max_threads();
    }

    DensityThresholds thresh;
    HybridStats stats;

    if (rank == 0) {
        std::cout << "=== Stage 10: C++ Hybrid MPI+OpenMP Test Suite ("
                  << world_size << "P x " << omp_threads << "T, " << level_str << ") ===\n";
    }

    // 1. MPI init, rank, world_size, thread support
    assert(rank >= 0 && rank < world_size && world_size >= 1);
    assert(omp_get_max_threads() >= 1);
    if (rank == 0) {
        std::cout << "  [PASS] 1. Hybrid init, rank, world_size, MPI_Init_thread verified\n";
    }

    // 2. Empty input
    {
        std::vector<FrameInput> empty;
        auto res = HybridProcessor::process_hybrid(
            empty, 2, 2, thresh, omp_threads, level_str, MPI_COMM_WORLD, stats);
        if (rank == 0) {
            assert(res.empty());
            assert(stats.total_frames_processed == 0);
            std::cout << "  [PASS] 2. Empty input handled safely\n";
        }
    }

    // 3. Single frame (tests zero-frame ranks when world_size > 1)
    {
        std::vector<FrameInput> one;
        if (rank == 0) {
            FrameInput f = make_four_person_frame(9);
            Detection car;
            car.class_id = 2;
            car.class_name = "car";
            car.confidence = 0.91;
            car.bbox = BoundingBox{200, 150, 300, 220};
            f.detections.push_back(car);
            one.push_back(std::move(f));
        }
        auto res = HybridProcessor::process_hybrid(
            one, 2, 2, thresh, omp_threads, level_str, MPI_COMM_WORLD, stats);
        if (rank == 0) {
            assert(res.size() == 1);
            assert(stats.total_frames_processed == 1);
            const auto& r = res[0];
            assert(r.frame_index == 9);
            assert(r.total_people == 4);
            assert(std::abs(r.overall_density - 5.21) < 1e-6);
            assert(r.overall_level == "Medium");
            assert(r.regions[0].area_pixels == 19200);
            assert(std::abs(r.regions[0].normalized_density - 10.42) < 1e-6);
            assert(r.owner_rank == 0 && r.thread_id >= 0);
            std::cout << "  [PASS] 3. Single frame math, non-person filter & zero-frame ranks\n";
        }
    }

    // 4. Multiple unequal frames (203 frames) + order + race safety + thread IDs
    {
        std::vector<FrameInput> frames;
        int expected_people = 0;
        if (rank == 0) {
            for (int i = 0; i < 203; ++i) {
                FrameInput f;
                f.frame_index = 50 + i;
                f.filename = "hybrid_" + std::to_string(i) + ".jpg";
                f.image_width = 320;
                f.image_height = 240;
                const int pcount = i % 5;
                for (int p = 0; p < pcount; ++p) {
                    f.detections.push_back(make_person(10 + p * 20, 10, 25 + p * 20, 50));
                }
                expected_people += pcount;
                frames.push_back(std::move(f));
            }
        }
        auto res = HybridProcessor::process_hybrid(
            frames, 2, 2, thresh, omp_threads, level_str, MPI_COMM_WORLD, stats);
        if (rank == 0) {
            assert(res.size() == 203);
            assert(stats.total_frames_processed == 203);
            int rank_sum = 0;
            for (const auto& rs : stats.rank_stats) {
                assert(rs.frames_assigned == rs.frames_processed);
                assert(rs.actual_omp_threads >= 1);
                rank_sum += rs.frames_processed;
            }
            assert(rank_sum == 203);

            int actual_people = 0;
            for (int i = 0; i < 203; ++i) {
                const auto& r = res[static_cast<size_t>(i)];
                assert(r.frame_index == 50 + i);
                assert(r.filename == "hybrid_" + std::to_string(i) + ".jpg");
                assert(r.total_people == (i % 5));
                assert(r.owner_rank >= 0 && r.owner_rank < world_size);
                assert(r.thread_id >= 0 && r.thread_id < omp_threads);
                actual_people += r.total_people;
            }
            assert(actual_people == expected_people);
            std::cout << "  [PASS] 4. 203 unequal frames ordered, race-safe, actual_workers="
                      << stats.total_workers_actual << "\n";
        }
    }

    // 5. Invalid bounding box handling (deadlock-free)
    {
        std::vector<FrameInput> bad;
        if (rank == 0) {
            FrameInput f;
            f.frame_index = 0;
            f.filename = "bad.jpg";
            f.image_width = 320;
            f.image_height = 240;
            f.detections.push_back(make_person(120, 10, 40, 60));
            bad.push_back(std::move(f));
        }
        bool threw = false;
        try {
            (void)HybridProcessor::process_hybrid(
                bad, 2, 2, thresh, omp_threads, level_str, MPI_COMM_WORLD, stats);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        if (rank == 0) {
            assert(threw);
            std::cout << "  [PASS] 5. Invalid bounding box rejected cleanly without deadlock\n";
        }
    }

    if (rank == 0) {
        std::cout << "ALL C++ HYBRID MPI+OPENMP TESTS PASSED ("
                  << world_size << "P x " << omp_threads << "T)!\n";
    }

    MPI_Finalize();
    return 0;
}
