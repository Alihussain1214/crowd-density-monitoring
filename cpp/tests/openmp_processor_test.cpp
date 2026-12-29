#include "openmp_processor.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

using crowd::BoundingBox;
using crowd::DensityThresholds;
using crowd::Detection;
using crowd::FrameDensityResult;
using crowd::FrameInput;
using crowd::OpenMPProcessor;
using crowd::OpenMPStats;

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

void assert_results_equal(
    const std::vector<FrameDensityResult>& a,
    const std::vector<FrameDensityResult>& b) {
    assert(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        assert(a[i].frame_index == b[i].frame_index);
        assert(a[i].filename == b[i].filename);
        assert(a[i].total_people == b[i].total_people);
        assert(std::abs(a[i].overall_density - b[i].overall_density) < 1e-6);
        assert(a[i].overall_level == b[i].overall_level);
        assert(a[i].regions.size() == b[i].regions.size());
        for (size_t j = 0; j < a[i].regions.size(); ++j) {
            assert(a[i].regions[j].region_name == b[i].regions[j].region_name);
            assert(a[i].regions[j].people_count == b[i].regions[j].people_count);
            assert(a[i].regions[j].area_pixels == b[i].regions[j].area_pixels);
            assert(std::abs(a[i].regions[j].normalized_density -
                            b[i].regions[j].normalized_density) < 1e-6);
            assert(a[i].regions[j].density_level == b[i].regions[j].density_level);
        }
    }
}

void test_init_and_invalid_config() {
    OpenMPProcessor proc(2, 2);
    assert(proc.get_rows() == 2);
    assert(proc.get_columns() == 2);
    assert(OpenMPProcessor::get_max_available_threads() >= 1);

    bool threw_rows = false;
    try {
        OpenMPProcessor bad(0, 2);
        (void)bad;
    } catch (const std::invalid_argument&) {
        threw_rows = true;
    }
    assert(threw_rows);

    bool threw_thresh = false;
    try {
        OpenMPProcessor bad(2, 2, DensityThresholds{20.0, 10.0, 30.0});
        (void)bad;
    } catch (const std::invalid_argument&) {
        threw_thresh = true;
    }
    assert(threw_thresh);
    std::cout << "  [PASS] 1. Initialization & invalid config rejection\n";
}

void test_empty_input() {
    OpenMPProcessor proc(2, 2);
    OpenMPStats stats;
    auto results = proc.process_frames({}, 4, stats);
    assert(results.empty());
    assert(stats.actual_threads_used == 0);
    std::cout << "  [PASS] 2. Empty input handled safely\n";
}

void test_single_frame_and_math() {
    OpenMPProcessor proc(2, 2);
    FrameInput f = make_four_person_frame(42);
    // Add non-person object (car) — must be ignored!
    Detection car;
    car.class_id = 2;
    car.class_name = "car";
    car.confidence = 0.95;
    car.bbox = BoundingBox{200, 150, 300, 220};
    f.detections.push_back(car);

    OpenMPStats stats;
    auto results = proc.process_frames({f}, 1, stats);
    assert(results.size() == 1);
    const auto& r = results[0];
    assert(r.frame_index == 42);
    assert(r.total_people == 4);
    assert(std::abs(r.overall_density - 5.21) < 1e-6);
    assert(r.overall_level == "Medium");
    assert(r.regions.size() == 4);
    assert(r.regions[0].region_name == "Top Left" && r.regions[0].people_count == 2);
    assert(r.regions[0].area_pixels == 19200);
    assert(std::abs(r.regions[0].normalized_density - 10.42) < 1e-6);
    assert(r.regions[1].region_name == "Top Right" && r.regions[1].people_count == 1);
    assert(r.regions[2].region_name == "Bottom Left" && r.regions[2].people_count == 1);
    assert(r.regions[3].region_name == "Bottom Right" && r.regions[3].people_count == 0);
    std::cout << "  [PASS] 3. Single frame density math & non-person filter\n";
}

void test_multiple_frames_and_ordering() {
    OpenMPProcessor proc(2, 2);
    std::vector<FrameInput> frames;
    for (int i = 0; i < 200; ++i) {
        FrameInput f;
        f.frame_index = i;
        f.filename = "ordered_" + std::to_string(i) + ".jpg";
        f.image_width = 320;
        f.image_height = 240;
        const int count = i % 5;
        for (int p = 0; p < count; ++p) {
            f.detections.push_back(make_person(10 + p * 20, 10, 25 + p * 20, 50));
        }
        frames.push_back(std::move(f));
    }

    OpenMPStats stats;
    auto results = proc.process_frames(frames, 4, stats);
    assert(results.size() == frames.size());
    for (int i = 0; i < 200; ++i) {
        assert(results[static_cast<size_t>(i)].frame_index == i);
        assert(results[static_cast<size_t>(i)].filename == "ordered_" + std::to_string(i) + ".jpg");
        assert(results[static_cast<size_t>(i)].total_people == (i % 5));
    }
    std::cout << "  [PASS] 4. Multiple frames & exact order preservation (200 frames)\n";
}

void test_thread_counts_and_race_safety() {
    OpenMPProcessor proc(2, 2);
    const int max_t = OpenMPProcessor::get_max_available_threads();
    std::vector<FrameInput> frames;
    int expected_total_people = 0;
    for (int i = 0; i < 1000; ++i) {
        auto f = make_four_person_frame(i);
        expected_total_people += 4;
        frames.push_back(std::move(f));
    }

    OpenMPStats s1;
    auto ref = proc.process_frames(frames, 1, s1);
    assert(s1.actual_threads_used == 1);

    const std::vector<int> thread_counts = {2, 4, max_t};
    for (int tc : thread_counts) {
        OpenMPStats stats;
        auto par = proc.process_frames(frames, tc, stats);
        assert(stats.actual_threads_used >= 1);
        assert_results_equal(ref, par);

        int sum_people = 0;
        for (const auto& r : par) {
            sum_people += r.total_people;
        }
        assert(sum_people == expected_total_people);
        std::cout << "  [PASS] Threads requested=" << tc
                  << ", actual=" << stats.actual_threads_used
                  << ", compute_time=" << stats.compute_time_ms << " ms"
                  << " (1000 frames match 1-thread baseline)\n";
    }
}

void test_invalid_inputs() {
    OpenMPProcessor proc(2, 2);
    OpenMPStats stats;

    // Negative image dimensions
    FrameInput bad_dim;
    bad_dim.filename = "bad_dim.jpg";
    bad_dim.image_width = -320;
    bad_dim.image_height = 240;
    bool threw_dim = false;
    try {
        (void)proc.process_frames({bad_dim}, 2, stats);
    } catch (const std::invalid_argument&) {
        threw_dim = true;
    }
    assert(threw_dim);

    // Inverted bbox (x2 <= x1)
    FrameInput bad_box;
    bad_box.filename = "bad_box.jpg";
    bad_box.image_width = 320;
    bad_box.image_height = 240;
    bad_box.detections.push_back(make_person(80, 10, 40, 60));
    bool threw_box = false;
    try {
        (void)proc.process_frames({bad_box}, 2, stats);
    } catch (const std::invalid_argument&) {
        threw_box = true;
    }
    assert(threw_box);

    // Negative bbox coordinate
    FrameInput neg_box;
    neg_box.filename = "neg_box.jpg";
    neg_box.image_width = 320;
    neg_box.image_height = 240;
    neg_box.detections.push_back(make_person(-5, 10, 40, 60));
    bool threw_neg = false;
    try {
        (void)proc.process_frames({neg_box}, 2, stats);
    } catch (const std::invalid_argument&) {
        threw_neg = true;
    }
    assert(threw_neg);

    std::cout << "  [PASS] 6. Invalid input handling (dims, inverted bbox, negative bbox)\n";
}

}  // namespace

int main() {
    std::cout << "=== Stage 8: C++ OpenMPProcessor Test Suite ===\n";
    std::cout << "omp_get_max_threads(): " << OpenMPProcessor::get_max_available_threads() << "\n";

    test_init_and_invalid_config();
    test_empty_input();
    test_single_frame_and_math();
    test_multiple_frames_and_ordering();
    test_thread_counts_and_race_safety();
    test_invalid_inputs();

    std::cout << "\nALL C++ OPENMP PROCESSOR TESTS PASSED!\n";
    return 0;
}
