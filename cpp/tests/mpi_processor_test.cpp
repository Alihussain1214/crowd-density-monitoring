#include "mpi_processor.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <mpi.h>
#include <stdexcept>
#include <string>
#include <vector>

using crowd_mpi::BoundingBox;
using crowd_mpi::DensityThresholds;
using crowd_mpi::Detection;
using crowd_mpi::FrameInput;
using crowd_mpi::MPIProcessor;
using crowd_mpi::MPIStats;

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
        make_person(10, 10, 50, 50),    // TL
        make_person(60, 20, 100, 60),   // TL
        make_person(200, 10, 240, 70),  // TR
        make_person(20, 150, 60, 210),  // BL
    };
    return f;
}

}  // namespace

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    DensityThresholds thresh;
    MPIStats stats;

    if (rank == 0) {
        std::cout << "=== Stage 9: C++ OpenMPI Processor Test Suite (world_size="
                  << world_size << ") ===\n";
    }

    // Test 1: Rank & world_size identification
    assert(rank >= 0 && rank < world_size);
    assert(world_size >= 1);
    if (rank == 0) {
        std::cout << "  [PASS] 1. MPI init, rank, and world_size verified\n";
    }

    // Test 2: Balanced distribution helper (including unequal & ranks > frames)
    {
        std::vector<int> counts, displs;
        MPIProcessor::compute_balanced_distribution(6, 4, counts, displs);
        assert(counts == (std::vector<int>{2, 2, 1, 1}));
        assert(displs == (std::vector<int>{0, 2, 4, 5}));

        MPIProcessor::compute_balanced_distribution(3, 5, counts, displs);
        assert(counts == (std::vector<int>{1, 1, 1, 0, 0}));
        if (rank == 0) {
            std::cout << "  [PASS] 2. Balanced distribution (6/4 & 3/5) verified\n";
        }
    }

    // Test 3: Empty input
    {
        std::vector<FrameInput> empty;
        auto res = MPIProcessor::process_distributed(empty, 2, 2, thresh, MPI_COMM_WORLD, stats);
        if (rank == 0) {
            assert(res.empty());
            assert(stats.total_frames_processed == 0);
            std::cout << "  [PASS] 3. Empty input handled safely\n";
        }
    }

    // Test 4: Single-frame input (tests more MPI ranks than frames whenever world_size > 1!)
    {
        std::vector<FrameInput> one;
        if (rank == 0) {
            FrameInput f = make_four_person_frame(7);
            // Add non-person car — must be ignored!
            Detection car;
            car.class_id = 2;
            car.class_name = "car";
            car.confidence = 0.92;
            car.bbox = BoundingBox{200, 150, 300, 220};
            f.detections.push_back(car);
            one.push_back(std::move(f));
        }
        auto res = MPIProcessor::process_distributed(one, 2, 2, thresh, MPI_COMM_WORLD, stats);
        if (rank == 0) {
            assert(res.size() == 1);
            assert(stats.total_frames_processed == 1);
            const auto& r = res[0];
            assert(r.frame_index == 7);
            assert(r.total_people == 4);
            assert(std::abs(r.overall_density - 5.21) < 1e-6);
            assert(r.overall_level == "Medium");
            assert(r.regions[0].region_name == "Top Left" && r.regions[0].people_count == 2);
            assert(r.regions[0].area_pixels == 19200);
            assert(std::abs(r.regions[0].normalized_density - 10.42) < 1e-6);
            assert(r.regions[1].people_count == 1);
            assert(r.regions[2].people_count == 1);
            assert(r.regions[3].people_count == 0);
            std::cout << "  [PASS] 4. Single frame math, non-person filter & ranks>frames safe\n";
        }
    }

    // Test 5: Unequal multiple frames (17 frames across all ranks) + order & no duplicates
    {
        std::vector<FrameInput> frames;
        int expected_total = 0;
        if (rank == 0) {
            for (int i = 0; i < 17; ++i) {
                FrameInput f;
                f.frame_index = 100 + i;
                f.filename = "ordered_" + std::to_string(i) + ".jpg";
                f.image_width = 320;
                f.image_height = 240;
                const int pcount = i % 5;
                for (int p = 0; p < pcount; ++p) {
                    f.detections.push_back(make_person(10 + p * 20, 10, 25 + p * 20, 50));
                }
                expected_total += pcount;
                frames.push_back(std::move(f));
            }
        }
        auto res = MPIProcessor::process_distributed(frames, 2, 2, thresh, MPI_COMM_WORLD, stats);
        if (rank == 0) {
            assert(res.size() == 17);
            assert(stats.total_frames_processed == 17);
            int actual_total = 0;
            int rank_sum = 0;
            for (const auto& rs : stats.rank_stats) {
                assert(rs.frames_assigned == rs.frames_processed);
                rank_sum += rs.frames_processed;
            }
            assert(rank_sum == 17);
            for (int i = 0; i < 17; ++i) {
                assert(res[static_cast<size_t>(i)].frame_index == 100 + i);
                assert(res[static_cast<size_t>(i)].filename == "ordered_" + std::to_string(i) + ".jpg");
                assert(res[static_cast<size_t>(i)].total_people == (i % 5));
                actual_total += res[static_cast<size_t>(i)].total_people;
            }
            assert(actual_total == expected_total);
            std::cout << "  [PASS] 5. 17 unequal frames ordered, zero loss/duplicates\n";
        }
    }

    // Test 6: Invalid bounding box handling (no deadlock across ranks!)
    {
        std::vector<FrameInput> bad;
        if (rank == 0) {
            FrameInput f;
            f.frame_index = 0;
            f.filename = "bad.jpg";
            f.image_width = 320;
            f.image_height = 240;
            f.detections.push_back(make_person(90, 10, 40, 60));  // inverted x2 <= x1
            bad.push_back(std::move(f));
        }
        bool threw = false;
        try {
            (void)MPIProcessor::process_distributed(bad, 2, 2, thresh, MPI_COMM_WORLD, stats);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        if (rank == 0) {
            assert(threw);
            std::cout << "  [PASS] 6. Invalid bounding box rejected cleanly without deadlock\n";
        }
    }

    if (rank == 0) {
        std::cout << "ALL C++ OPENMPI PROCESSOR TESTS PASSED (world_size="
                  << world_size << ")!\n";
    }

    MPI_Finalize();
    return 0;
}
