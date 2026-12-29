#ifndef HYBRID_PROCESSOR_H
#define HYBRID_PROCESSOR_H

#include <cstdint>
#include <mpi.h>
#include <string>
#include <vector>

namespace crowd_hybrid {

// Axis-aligned bounding box from Stage 4 YOLO detection.
struct BoundingBox {
    double x1 = 0.0;
    double y1 = 0.0;
    double x2 = 0.0;
    double y2 = 0.0;
};

// One object detection entry.
struct Detection {
    int class_id = 0;           // COCO class 0 == "person"
    std::string class_name = "person";
    double confidence = 0.0;
    BoundingBox bbox;
};

// Input data for one video frame.
struct FrameInput {
    int frame_index = 0;        // Preserved through MPI_Scatterv/Gatherv & OpenMP
    std::string filename;
    int image_width = 0;
    int image_height = 0;
    std::vector<Detection> detections;
};

// Configurable experimental normalized density thresholds (per 100,000 px).
struct DensityThresholds {
    double medium_min = 5.0;
    double high_min = 15.0;
    double critical_min = 30.0;
};

// Density metrics for one grid region.
struct RegionDensity {
    std::string region_name;
    int people_count = 0;
    int64_t area_pixels = 0;
    double raw_density = 0.0;
    double normalized_density = 0.0;
    std::string density_level;
};

// Complete density result for one frame, recording both MPI rank & OpenMP thread.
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
    int owner_rank = 0;         // Level 1: MPI rank that processed this frame
    int thread_id = 0;          // Level 2: OpenMP thread inside that rank
};

// Per-rank diagnostics gathered back to rank 0.
struct HybridRankStat {
    int rank = 0;
    int frames_assigned = 0;
    int frames_processed = 0;
    int requested_omp_threads = 1;
    int max_omp_threads = 1;
    int actual_omp_threads = 1;
    double compute_time_ms = 0.0;
};

// Aggregate runtime diagnostics returned on rank 0.
struct HybridStats {
    int world_size = 1;
    int requested_omp_threads = 1;
    int total_workers_requested = 1;
    int total_workers_actual = 1;
    int total_frames_input = 0;
    int total_frames_processed = 0;
    std::string mpi_thread_level = "unknown";
    std::string omp_schedule = "static";
    double mpi_bcast_time_ms = 0.0;
    double mpi_scatter_time_ms = 0.0;
    double mpi_compute_time_ms = 0.0;   // Max local OpenMP compute time across ranks
    double mpi_gather_time_ms = 0.0;
    double mpi_comm_time_ms = 0.0;      // bcast + scatter + gather
    double hybrid_total_time_ms = 0.0;  // Outer distributed+threaded wall clock
    std::vector<HybridRankStat> rank_stats;
};

// Two-level Hybrid MPI + OpenMP crowd density processor:
//   Level 1 (MPI)    : Main thread ONLY performs MPI_Bcast / MPI_Scatterv / MPI_Gatherv.
//   Level 2 (OpenMP) : Each rank processes its assigned frames in parallel using
//                      `#pragma omp parallel for schedule(static)`.
//
// Thread-safety rule: OpenMP worker threads NEVER call any MPI routine.
class HybridProcessor {
public:
    static std::string mpi_thread_level_name(int level);
    static std::string classify_density(
        double normalized_density,
        const DensityThresholds& thresholds);
    static std::string region_name(int row, int col, int rows, int cols);

    static void validate_config(int rows, int cols, const DensityThresholds& thresholds);
    static void validate_frame(const FrameInput& frame);

    static void compute_balanced_distribution(
        int total_frames,
        int world_size,
        std::vector<int>& counts,
        std::vector<int>& displs);

    // Executes Hybrid MPI + OpenMP processing across `comm`.
    // `requested_omp_threads <= 0` defaults to `omp_get_max_threads()`.
    static std::vector<FrameDensityResult> process_hybrid(
        const std::vector<FrameInput>& input_frames,
        int rows,
        int cols,
        const DensityThresholds& thresholds,
        int requested_omp_threads,
        const std::string& mpi_thread_level,
        MPI_Comm comm,
        HybridStats& stats_out);
};

struct ParsedJob {
    int rows = 2;
    int columns = 2;
    DensityThresholds thresholds;
    std::vector<FrameInput> frames;
};

ParsedJob parse_input_file(const std::string& input_path);
std::string serialize_results_json(
    const std::vector<FrameDensityResult>& results,
    const HybridStats& stats,
    int rows,
    int columns,
    const DensityThresholds& thresholds);

}  // namespace crowd_hybrid

#endif  // HYBRID_PROCESSOR_H
