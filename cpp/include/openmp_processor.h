#ifndef OPENMP_PROCESSOR_H
#define OPENMP_PROCESSOR_H

#include <cstdint>
#include <string>
#include <vector>

namespace crowd {

// Represents a single axis-aligned bounding box from YOLO detection.
struct BoundingBox {
    double x1 = 0.0;
    double y1 = 0.0;
    double x2 = 0.0;
    double y2 = 0.0;
};

// Represents one object detection produced by Stage 4 (PersonDetector).
struct Detection {
    int class_id = 0;          // COCO class 0 == "person"
    std::string class_name = "person";
    double confidence = 0.0;
    BoundingBox bbox;
};

// Input data for one video frame passed to the OpenMP processor.
struct FrameInput {
    int frame_index = 0;       // Preserved so output order always matches input
    std::string filename;
    int image_width = 0;
    int image_height = 0;
    std::vector<Detection> detections;
};

// Experimental normalized density thresholds (people per 100,000 pixels).
struct DensityThresholds {
    double medium_min = 5.0;
    double high_min = 15.0;
    double critical_min = 30.0;
};

// Density metrics for a single grid cell (region).
struct RegionDensity {
    std::string region_name;
    int people_count = 0;
    int64_t area_pixels = 0;
    double raw_density = 0.0;
    double normalized_density = 0.0;
    std::string density_level;
};

// Complete density result for one video frame.
struct FrameDensityResult {
    int frame_index = 0;
    std::string filename;
    int image_width = 0;
    int image_height = 0;
    int total_people = 0;
    double overall_raw_density = 0.0;
    double overall_density = 0.0;
    std::string overall_level;
    int grid_rows = 2;
    int grid_cols = 2;
    std::vector<RegionDensity> regions;
    int thread_id = 0;         // OpenMP thread that processed this frame
};

// Runtime diagnostics returned by an OpenMP processing call.
struct OpenMPStats {
    int requested_threads = 0;
    int max_threads_available = 1;
    int actual_threads_used = 0;
    double compute_time_ms = 0.0;
    std::string schedule_type = "static";
};

// C++17 OpenMP grid-based crowd density processor.
// Each frame is independent, so `#pragma omp parallel for schedule(static)`
// processes frames concurrently with zero shared mutable state and preserves
// the exact original frame ordering by writing to pre-allocated `results[i]`.
class OpenMPProcessor {
public:
    OpenMPProcessor(
        int rows = 2,
        int columns = 2,
        DensityThresholds thresholds = DensityThresholds{});

    int get_rows() const { return rows_; }
    int get_columns() const { return columns_; }
    const DensityThresholds& get_thresholds() const { return thresholds_; }

    // Wraps omp_get_max_threads() to report runtime OpenMP thread capacity.
    static int get_max_available_threads();

    // Classifies normalized density (per 100,000 px) into Low/Medium/High/Critical.
    static std::string classify_density(
        double normalized_density,
        const DensityThresholds& thresholds);

    // Validates one frame's dimensions and bounding boxes.
    static void validate_frame(const FrameInput& frame);

    // Processes a single frame sequentially (used internally per thread).
    FrameDensityResult process_single_frame(const FrameInput& frame) const;

    // Processes multiple frames in parallel using OpenMP while preserving order.
    // If `requested_threads <= 0`, uses omp_get_max_threads().
    std::vector<FrameDensityResult> process_frames(
        const std::vector<FrameInput>& frames,
        int requested_threads,
        OpenMPStats& stats_out) const;

private:
    int rows_;
    int columns_;
    DensityThresholds thresholds_;

    std::string region_name(int row, int col) const;
    static bool is_person_detection(const Detection& det);
};

// Helper functions for the simple text-input / JSON-output CLI bridge.
struct ParsedJob {
    int rows = 2;
    int columns = 2;
    DensityThresholds thresholds;
    std::vector<FrameInput> frames;
};

ParsedJob parse_input_file(const std::string& input_path);
std::string serialize_results_json(
    const std::vector<FrameDensityResult>& results,
    const OpenMPStats& stats,
    int rows,
    int columns,
    const DensityThresholds& thresholds);

}  // namespace crowd

#endif  // OPENMP_PROCESSOR_H
