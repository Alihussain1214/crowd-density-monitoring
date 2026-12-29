#ifndef MPI_PROCESSOR_H
#define MPI_PROCESSOR_H

#include <cstdint>
#include <mpi.h>
#include <string>
#include <vector>

namespace crowd_mpi {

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
    int frame_index = 0;        // Original index preserved after MPI_Gatherv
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

// Complete density result for one frame.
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
    int owner_rank = 0;         // MPI rank that computed this frame
};

// Per-rank workload and timing record gathered back to rank 0.
struct RankStat {
    int rank = 0;
    int frames_assigned = 0;
    int frames_processed = 0;
    double compute_time_ms = 0.0;
};

// Aggregate runtime diagnostics returned on rank 0.
struct MPIStats {
    int world_size = 1;
    int total_frames_input = 0;
    int total_frames_processed = 0;
    double mpi_bcast_time_ms = 0.0;
    double mpi_scatter_time_ms = 0.0;
    double mpi_compute_time_ms = 0.0;   // Max compute time across ranks
    double mpi_gather_time_ms = 0.0;
    double mpi_comm_time_ms = 0.0;      // bcast + scatter + gather
    double mpi_total_time_ms = 0.0;     // Outer distributed execution wall time
    std::vector<RankStat> rank_stats;
};

// Pure MPI (NO OpenMP) grid-based crowd density processor.
//
// Communication pattern (rank 0 = coordinator):
// 1. MPI_Bcast    : Broadcast grid config, thresholds, frame count, and status.
// 2. MPI_Scatterv : Distribute balanced contiguous frame headers (4 ints/frame)
//                   and variable-length detection arrays (6 doubles/detection).
// 3. Local work   : Each rank computes 2x2 (or RxC) density independently.
// 4. MPI_Gatherv  : Gather fixed-stride result doubles back to rank 0.
// 5. Reconstruct  : Rank 0 validates count/no duplicates and restores order.
class MPIProcessor {
public:
    static std::string classify_density(
        double normalized_density,
        const DensityThresholds& thresholds);

    static std::string region_name(int row, int col, int rows, int cols);

    static void validate_config(int rows, int cols, const DensityThresholds& thresholds);
    static void validate_frame(const FrameInput& frame);

    // Computes balanced frame counts and displacements across `world_size` ranks.
    // Example: 6 frames, 4 ranks -> counts={2, 2, 1, 1}, displs={0, 2, 4, 5}.
    // Example: 6 frames, 8 ranks -> counts={1, 1, 1, 1, 1, 1, 0, 0}.
    static void compute_balanced_distribution(
        int total_frames,
        int world_size,
        std::vector<int>& counts,
        std::vector<int>& displs);

    // Executes distributed frame processing across `comm`.
    // Only rank 0 needs populated `input_frames`, `rows`, `cols`, and `thresholds`.
    // Returns ordered results and stats on rank 0 (empty vector on non-zero ranks).
    // Throws std::exception on rank 0 if input validation fails (after broadcasting
    // an abort flag so all ranks exit cleanly without deadlock).
    static std::vector<FrameDensityResult> process_distributed(
        const std::vector<FrameInput>& input_frames,
        int rows,
        int cols,
        const DensityThresholds& thresholds,
        MPI_Comm comm,
        MPIStats& stats_out);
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
    const MPIStats& stats,
    int rows,
    int columns,
    const DensityThresholds& thresholds);

}  // namespace crowd_mpi

#endif  // MPI_PROCESSOR_H
