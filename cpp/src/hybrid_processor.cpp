#include "hybrid_processor.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace crowd_hybrid {

namespace {

constexpr int kPersonClassId = 0;
constexpr int kHeaderIntsPerFrame = 4;    // [frame_index, width, height, num_dets]
constexpr int kDoublesPerDetection = 6;   // [class_id, confidence, x1, y1, x2, y2]
constexpr int kOutputHeaderDoubles = 6;   // [frame_index, total_people, overall_raw, overall_norm, owner_rank, thread_id]
constexpr int kOutputRegionDoubles = 4;   // [people_count, area_pixels, raw_density, norm_density]

std::string to_lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return value;
}

double round_to(double value, int decimals) {
    const double factor = std::pow(10.0, decimals);
    return std::round(value * factor) / factor;
}

std::string escape_json(const std::string& input) {
    std::ostringstream out;
    for (char ch : input) {
        switch (ch) {
            case '\"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default: out << ch; break;
        }
    }
    return out.str();
}

// Thread-safe per-frame density calculation called from OpenMP worker threads.
// Writes strictly into `out_ptr` (unique per frame index) — zero shared mutable state!
// NEVER calls any MPI function.
void compute_frame_packed(
    int frame_index,
    int width,
    int height,
    int num_dets,
    const double* det_ptr,
    int rows,
    int cols,
    int owner_rank,
    int thread_id,
    double* out_ptr) {
    const int num_regions = rows * cols;
    std::vector<int> counts(static_cast<size_t>(num_regions), 0);
    int total_people = 0;

    for (int d = 0; d < num_dets; ++d) {
        const double* entry = det_ptr + static_cast<size_t>(d) * kDoublesPerDetection;
        const int class_id = static_cast<int>(std::llround(entry[0]));
        if (class_id != kPersonClassId) {
            continue;
        }

        const double x1 = entry[2];
        const double y1 = entry[3];
        const double x2 = entry[4];
        const double y2 = entry[5];

        double center_x = (x1 + x2) / 2.0;
        double center_y = (y1 + y2) / 2.0;

        if (center_x >= static_cast<double>(width)) {
            center_x = static_cast<double>(width) - 1e-6;
        }
        if (center_y >= static_cast<double>(height)) {
            center_y = static_cast<double>(height) - 1e-6;
        }

        const int col_idx = std::min(
            cols - 1,
            static_cast<int>((center_x * cols) / static_cast<double>(width)));
        const int row_idx = std::min(
            rows - 1,
            static_cast<int>((center_y * rows) / static_cast<double>(height)));

        counts[static_cast<size_t>(row_idx * cols + col_idx)] += 1;
        total_people += 1;
    }

    const int64_t total_area = static_cast<int64_t>(width) * static_cast<int64_t>(height);
    const double overall_raw =
        (total_area > 0) ? (static_cast<double>(total_people) / static_cast<double>(total_area)) : 0.0;
    const double overall_norm = overall_raw * 100000.0;

    out_ptr[0] = static_cast<double>(frame_index);
    out_ptr[1] = static_cast<double>(total_people);
    out_ptr[2] = overall_raw;
    out_ptr[3] = overall_norm;
    out_ptr[4] = static_cast<double>(owner_rank);
    out_ptr[5] = static_cast<double>(thread_id);

    double* reg_cursor = out_ptr + kOutputHeaderDoubles;
    for (int r = 0; r < rows; ++r) {
        const int y_start = (r * height) / rows;
        const int y_end = ((r + 1) * height) / rows;
        const int64_t reg_h = static_cast<int64_t>(y_end - y_start);

        for (int c = 0; c < cols; ++c) {
            const int x_start = (c * width) / cols;
            const int x_end = ((c + 1) * width) / cols;
            const int64_t reg_w = static_cast<int64_t>(x_end - x_start);
            const int64_t area = reg_w * reg_h;

            const int p_count = counts[static_cast<size_t>(r * cols + c)];
            const double raw_d =
                (area > 0) ? (static_cast<double>(p_count) / static_cast<double>(area)) : 0.0;
            const double norm_d = raw_d * 100000.0;

            reg_cursor[0] = static_cast<double>(p_count);
            reg_cursor[1] = static_cast<double>(area);
            reg_cursor[2] = raw_d;
            reg_cursor[3] = norm_d;
            reg_cursor += kOutputRegionDoubles;
        }
    }
}

}  // namespace

std::string HybridProcessor::mpi_thread_level_name(int level) {
    switch (level) {
        case MPI_THREAD_SINGLE: return "MPI_THREAD_SINGLE";
        case MPI_THREAD_FUNNELED: return "MPI_THREAD_FUNNELED";
        case MPI_THREAD_SERIALIZED: return "MPI_THREAD_SERIALIZED";
        case MPI_THREAD_MULTIPLE: return "MPI_THREAD_MULTIPLE";
        default: return "UNKNOWN";
    }
}

std::string HybridProcessor::classify_density(
    double normalized_density,
    const DensityThresholds& thresholds) {
    if (!std::isfinite(normalized_density) || normalized_density < 0.0) {
        throw std::invalid_argument("normalized_density must be non-negative and finite.");
    }
    if (normalized_density < thresholds.medium_min) return "Low";
    if (normalized_density < thresholds.high_min) return "Medium";
    if (normalized_density < thresholds.critical_min) return "High";
    return "Critical";
}

std::string HybridProcessor::region_name(int row, int col, int rows, int cols) {
    if (rows == 2 && cols == 2) {
        if (row == 0 && col == 0) return "Top Left";
        if (row == 0 && col == 1) return "Top Right";
        if (row == 1 && col == 0) return "Bottom Left";
        return "Bottom Right";
    }
    return "Row " + std::to_string(row + 1) + ", Col " + std::to_string(col + 1);
}

void HybridProcessor::validate_config(int rows, int cols, const DensityThresholds& thresholds) {
    if (rows < 1) {
        throw std::invalid_argument("Grid rows must be >= 1.");
    }
    if (cols < 1) {
        throw std::invalid_argument("Grid columns must be >= 1.");
    }
    if (!std::isfinite(thresholds.medium_min) ||
        !std::isfinite(thresholds.high_min) ||
        !std::isfinite(thresholds.critical_min) ||
        !(0.0 < thresholds.medium_min &&
          thresholds.medium_min < thresholds.high_min &&
          thresholds.high_min < thresholds.critical_min)) {
        throw std::invalid_argument(
            "Thresholds must satisfy 0 < medium_min < high_min < critical_min.");
    }
}

void HybridProcessor::validate_frame(const FrameInput& frame) {
    if (frame.image_width <= 0 || frame.image_height <= 0) {
        throw std::invalid_argument(
            "Invalid image dimensions for frame '" + frame.filename + "'.");
    }
    for (const auto& det : frame.detections) {
        const bool is_person =
            (det.class_id == kPersonClassId) &&
            (det.class_name.empty() || to_lower(det.class_name) == "person");
        if (!is_person) {
            continue;
        }
        const auto& b = det.bbox;
        if (!std::isfinite(b.x1) || !std::isfinite(b.y1) ||
            !std::isfinite(b.x2) || !std::isfinite(b.y2)) {
            throw std::invalid_argument("Bounding box contains non-finite coordinate.");
        }
        if (b.x1 < 0.0 || b.y1 < 0.0) {
            throw std::invalid_argument("Bounding box coordinates cannot be negative.");
        }
        if (b.x2 <= b.x1 || b.y2 <= b.y1) {
            throw std::invalid_argument(
                "Invalid bounding box bounds (require x2 > x1 and y2 > y1).");
        }
    }
}

void HybridProcessor::compute_balanced_distribution(
    int total_frames,
    int world_size,
    std::vector<int>& counts,
    std::vector<int>& displs) {
    counts.assign(static_cast<size_t>(world_size), 0);
    displs.assign(static_cast<size_t>(world_size), 0);

    if (total_frames <= 0 || world_size <= 0) {
        return;
    }

    const int base = total_frames / world_size;
    const int rem = total_frames % world_size;
    int offset = 0;

    for (int r = 0; r < world_size; ++r) {
        const int c = base + (r < rem ? 1 : 0);
        counts[static_cast<size_t>(r)] = c;
        displs[static_cast<size_t>(r)] = offset;
        offset += c;
    }
}

std::vector<FrameDensityResult> HybridProcessor::process_hybrid(
    const std::vector<FrameInput>& input_frames,
    int rows,
    int cols,
    const DensityThresholds& thresholds,
    int requested_omp_threads,
    const std::string& mpi_thread_level,
    MPI_Comm comm,
    HybridStats& stats_out) {
    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &world_size);

    const int local_max_omp = omp_get_max_threads();
    const int eff_omp_threads =
        (requested_omp_threads > 0) ? requested_omp_threads : local_max_omp;

    stats_out = HybridStats{};
    stats_out.world_size = world_size;
    stats_out.requested_omp_threads = eff_omp_threads;
    stats_out.total_workers_requested = world_size * eff_omp_threads;
    stats_out.mpi_thread_level = mpi_thread_level;
    stats_out.omp_schedule = "static";

    const double wall_start = MPI_Wtime();

    // LEVEL 1 (MPI): Rank 0 validates config & frames, broadcasts error flag so
    // all ranks exit cleanly without deadlock on invalid input.
    int error_flag = 0;
    std::string error_msg;
    double bcast_buf[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    if (rank == 0) {
        try {
            validate_config(rows, cols, thresholds);
            for (const auto& frame : input_frames) {
                validate_frame(frame);
            }
            bcast_buf[0] = static_cast<double>(rows);
            bcast_buf[1] = static_cast<double>(cols);
            bcast_buf[2] = thresholds.medium_min;
            bcast_buf[3] = thresholds.high_min;
            bcast_buf[4] = thresholds.critical_min;
            bcast_buf[5] = static_cast<double>(input_frames.size());
        } catch (const std::exception& exc) {
            error_flag = 1;
            error_msg = exc.what();
        }
    }

    const double t_bcast0 = MPI_Wtime();
    MPI_Bcast(&error_flag, 1, MPI_INT, 0, comm);
    if (error_flag != 0) {
        if (rank == 0) {
            throw std::invalid_argument(error_msg);
        }
        return {};
    }

    MPI_Bcast(bcast_buf, 6, MPI_DOUBLE, 0, comm);
    const double t_bcast1 = MPI_Wtime();
    const double bcast_ms = (t_bcast1 - t_bcast0) * 1000.0;

    const int eff_rows = static_cast<int>(std::llround(bcast_buf[0]));
    const int eff_cols = static_cast<int>(std::llround(bcast_buf[1]));
    const DensityThresholds eff_thresholds{bcast_buf[2], bcast_buf[3], bcast_buf[4]};
    const int total_frames = static_cast<int>(std::llround(bcast_buf[5]));

    stats_out.total_frames_input = total_frames;
    stats_out.mpi_bcast_time_ms = bcast_ms;

    // Empty input collective-safe fast path.
    if (total_frames == 0) {
        stats_out.total_frames_processed = 0;
        stats_out.total_workers_actual = 0;
        stats_out.mpi_comm_time_ms = bcast_ms;
        stats_out.hybrid_total_time_ms = (MPI_Wtime() - wall_start) * 1000.0;
        if (rank == 0) {
            stats_out.rank_stats.reserve(static_cast<size_t>(world_size));
            for (int r = 0; r < world_size; ++r) {
                stats_out.rank_stats.push_back(
                    HybridRankStat{r, 0, 0, eff_omp_threads, local_max_omp, 0, 0.0});
            }
        }
        return {};
    }

    // Balanced distribution across MPI ranks.
    std::vector<int> frame_counts;
    std::vector<int> frame_displs;
    compute_balanced_distribution(total_frames, world_size, frame_counts, frame_displs);

    std::vector<int> header_counts(static_cast<size_t>(world_size), 0);
    std::vector<int> header_displs(static_cast<size_t>(world_size), 0);
    for (int r = 0; r < world_size; ++r) {
        header_counts[static_cast<size_t>(r)] = frame_counts[static_cast<size_t>(r)] * kHeaderIntsPerFrame;
        header_displs[static_cast<size_t>(r)] = frame_displs[static_cast<size_t>(r)] * kHeaderIntsPerFrame;
    }

    std::vector<int> all_headers(1, 0);
    std::vector<double> all_dets(1, 0.0);
    std::vector<int> det_counts(static_cast<size_t>(world_size), 0);
    std::vector<int> det_displs(static_cast<size_t>(world_size), 0);

    if (rank == 0) {
        all_headers.assign(static_cast<size_t>(total_frames) * kHeaderIntsPerFrame, 0);
        int total_dets = 0;
        for (const auto& f : input_frames) {
            total_dets += static_cast<int>(f.detections.size());
        }
        all_dets.assign(std::max(1, total_dets * kDoublesPerDetection), 0.0);

        int det_cursor = 0;
        for (int r = 0; r < world_size; ++r) {
            const int f_start = frame_displs[static_cast<size_t>(r)];
            const int f_count = frame_counts[static_cast<size_t>(r)];
            det_displs[static_cast<size_t>(r)] = det_cursor * kDoublesPerDetection;
            int rank_det_total = 0;

            for (int k = 0; k < f_count; ++k) {
                const auto& f = input_frames[static_cast<size_t>(f_start + k)];
                int* hdr = all_headers.data() + static_cast<size_t>(f_start + k) * kHeaderIntsPerFrame;
                hdr[0] = f.frame_index;
                hdr[1] = f.image_width;
                hdr[2] = f.image_height;
                hdr[3] = static_cast<int>(f.detections.size());

                for (const auto& det : f.detections) {
                    const bool is_person =
                        (det.class_id == kPersonClassId) &&
                        (det.class_name.empty() || to_lower(det.class_name) == "person");
                    double* dptr = all_dets.data() + static_cast<size_t>(det_cursor) * kDoublesPerDetection;
                    dptr[0] = is_person ? 0.0 : static_cast<double>(det.class_id);
                    dptr[1] = det.confidence;
                    dptr[2] = det.bbox.x1;
                    dptr[3] = det.bbox.y1;
                    dptr[4] = det.bbox.x2;
                    dptr[5] = det.bbox.y2;
                    det_cursor += 1;
                    rank_det_total += 1;
                }
            }
            det_counts[static_cast<size_t>(r)] = rank_det_total * kDoublesPerDetection;
        }
    }

    const int local_frames = frame_counts[static_cast<size_t>(rank)];
    std::vector<int> local_headers(std::max(1, local_frames * kHeaderIntsPerFrame), 0);

    // Main thread ONLY calls MPI_Scatterv / MPI_Bcast.
    const double t_scat0 = MPI_Wtime();
    MPI_Scatterv(
        all_headers.data(), header_counts.data(), header_displs.data(), MPI_INT,
        local_headers.data(), local_frames * kHeaderIntsPerFrame, MPI_INT,
        0, comm);

    MPI_Bcast(det_counts.data(), world_size, MPI_INT, 0, comm);
    const int local_det_doubles = det_counts[static_cast<size_t>(rank)];
    std::vector<double> local_dets(std::max(1, local_det_doubles), 0.0);

    MPI_Scatterv(
        all_dets.data(), det_counts.data(), det_displs.data(), MPI_DOUBLE,
        local_dets.data(), local_det_doubles, MPI_DOUBLE,
        0, comm);
    const double t_scat1 = MPI_Wtime();
    const double scatter_ms = (t_scat1 - t_scat0) * 1000.0;

    // Precompute per-frame detection offsets locally so OpenMP threads can index
    // directly into `local_dets` without any loop-carried dependency!
    std::vector<int> local_det_offsets(static_cast<size_t>(local_frames), 0);
    int running_det_offset = 0;
    for (int i = 0; i < local_frames; ++i) {
        local_det_offsets[static_cast<size_t>(i)] = running_det_offset;
        running_det_offset += local_headers[static_cast<size_t>(i) * kHeaderIntsPerFrame + 3];
    }

    // LEVEL 2 (OpenMP): Each rank processes its assigned frames in parallel using
    // multiple OpenMP worker threads. Zero MPI calls inside the parallel region!
    const int num_regions = eff_rows * eff_cols;
    const int out_stride = kOutputHeaderDoubles + num_regions * kOutputRegionDoubles;
    std::vector<double> local_results(std::max(1, local_frames * out_stride), 0.0);
    int actual_omp_threads = 0;
    double local_compute_ms = 0.0;

    if (local_frames > 0) {
        const double t_comp0 = omp_get_wtime();

        #pragma omp parallel num_threads(eff_omp_threads) default(none) \
            shared(local_frames, local_headers, local_det_offsets, local_dets, \
                   eff_rows, eff_cols, rank, out_stride, local_results, actual_omp_threads)
        {
            #pragma omp single
            {
                actual_omp_threads = omp_get_num_threads();
            }

            #pragma omp for schedule(static)
            for (int i = 0; i < local_frames; ++i) {
                const int tid = omp_get_thread_num();
                const int* hdr = local_headers.data() + static_cast<size_t>(i) * kHeaderIntsPerFrame;
                const int f_idx = hdr[0];
                const int width = hdr[1];
                const int height = hdr[2];
                const int num_dets = hdr[3];
                const double* det_ptr =
                    local_dets.data() + static_cast<size_t>(local_det_offsets[static_cast<size_t>(i)]) * kDoublesPerDetection;
                double* out_ptr =
                    local_results.data() + static_cast<size_t>(i) * out_stride;

                compute_frame_packed(
                    f_idx, width, height, num_dets, det_ptr,
                    eff_rows, eff_cols, rank, tid, out_ptr);
            }
        }

        const double t_comp1 = omp_get_wtime();
        local_compute_ms = (t_comp1 - t_comp0) * 1000.0;
    }

    // Back on main thread: MPI_Gatherv collects all results to rank 0.
    std::vector<int> recv_counts(static_cast<size_t>(world_size), 0);
    std::vector<int> recv_displs(static_cast<size_t>(world_size), 0);
    for (int r = 0; r < world_size; ++r) {
        recv_counts[static_cast<size_t>(r)] = frame_counts[static_cast<size_t>(r)] * out_stride;
        recv_displs[static_cast<size_t>(r)] = frame_displs[static_cast<size_t>(r)] * out_stride;
    }

    std::vector<double> all_results(
        (rank == 0) ? static_cast<size_t>(total_frames) * out_stride : 1, 0.0);
    std::vector<double> all_compute_ms(
        (rank == 0) ? static_cast<size_t>(world_size) : 1, 0.0);
    std::vector<int> all_processed(
        (rank == 0) ? static_cast<size_t>(world_size) : 1, 0);
    std::vector<int> all_actual_omp(
        (rank == 0) ? static_cast<size_t>(world_size) : 1, 0);
    std::vector<int> all_max_omp(
        (rank == 0) ? static_cast<size_t>(world_size) : 1, 0);

    const double t_gath0 = MPI_Wtime();
    MPI_Gatherv(
        local_results.data(), local_frames * out_stride, MPI_DOUBLE,
        all_results.data(), recv_counts.data(), recv_displs.data(), MPI_DOUBLE,
        0, comm);

    MPI_Gather(&local_compute_ms, 1, MPI_DOUBLE, all_compute_ms.data(), 1, MPI_DOUBLE, 0, comm);
    MPI_Gather(&local_frames, 1, MPI_INT, all_processed.data(), 1, MPI_INT, 0, comm);
    MPI_Gather(&actual_omp_threads, 1, MPI_INT, all_actual_omp.data(), 1, MPI_INT, 0, comm);
    MPI_Gather(&local_max_omp, 1, MPI_INT, all_max_omp.data(), 1, MPI_INT, 0, comm);
    const double t_gath1 = MPI_Wtime();
    const double gather_ms = (t_gath1 - t_gath0) * 1000.0;

    const double wall_end = MPI_Wtime();

    if (rank != 0) {
        return {};
    }

    // Rank 0 reconstructs exact original frame order and verifies counts.
    std::vector<FrameDensityResult> results(static_cast<size_t>(total_frames));
    for (int i = 0; i < total_frames; ++i) {
        const double* rec = all_results.data() + static_cast<size_t>(i) * out_stride;
        const auto& src = input_frames[static_cast<size_t>(i)];

        FrameDensityResult res;
        res.frame_index = static_cast<int>(std::llround(rec[0]));
        res.filename = src.filename;
        res.image_width = src.image_width;
        res.image_height = src.image_height;
        res.total_people = static_cast<int>(std::llround(rec[1]));
        res.overall_raw_density = round_to(rec[2], 8);
        res.overall_density = round_to(rec[3], 2);
        res.overall_level = classify_density(rec[3], eff_thresholds);
        res.grid_rows = eff_rows;
        res.grid_cols = eff_cols;
        res.owner_rank = static_cast<int>(std::llround(rec[4]));
        res.thread_id = static_cast<int>(std::llround(rec[5]));

        res.regions.reserve(static_cast<size_t>(num_regions));
        const double* reg_ptr = rec + kOutputHeaderDoubles;
        for (int r = 0; r < eff_rows; ++r) {
            for (int c = 0; c < eff_cols; ++c) {
                RegionDensity reg;
                reg.region_name = region_name(r, c, eff_rows, eff_cols);
                reg.people_count = static_cast<int>(std::llround(reg_ptr[0]));
                reg.area_pixels = static_cast<int64_t>(std::llround(reg_ptr[1]));
                reg.raw_density = round_to(reg_ptr[2], 8);
                reg.normalized_density = round_to(reg_ptr[3], 2);
                reg.density_level = classify_density(reg_ptr[3], eff_thresholds);
                res.regions.push_back(std::move(reg));
                reg_ptr += kOutputRegionDoubles;
            }
        }
        results[static_cast<size_t>(i)] = std::move(res);
    }

    int total_processed = 0;
    int total_workers_actual = 0;
    double max_rank_compute_ms = 0.0;
    stats_out.rank_stats.reserve(static_cast<size_t>(world_size));
    for (int r = 0; r < world_size; ++r) {
        const int assigned = frame_counts[static_cast<size_t>(r)];
        const int processed = all_processed[static_cast<size_t>(r)];
        const int actual_t = all_actual_omp[static_cast<size_t>(r)];
        const int max_t = all_max_omp[static_cast<size_t>(r)];
        const double r_ms = all_compute_ms[static_cast<size_t>(r)];
        total_processed += processed;
        total_workers_actual += actual_t;
        max_rank_compute_ms = std::max(max_rank_compute_ms, r_ms);
        stats_out.rank_stats.push_back(
            HybridRankStat{r, assigned, processed, eff_omp_threads, max_t, actual_t, r_ms});
    }

    if (total_processed != total_frames) {
        throw std::runtime_error("Hybrid frame accounting mismatch after MPI_Gatherv.");
    }

    stats_out.total_frames_processed = total_processed;
    stats_out.total_workers_actual = total_workers_actual;
    stats_out.mpi_scatter_time_ms = scatter_ms;
    stats_out.mpi_compute_time_ms = max_rank_compute_ms;
    stats_out.mpi_gather_time_ms = gather_ms;
    stats_out.mpi_comm_time_ms = bcast_ms + scatter_ms + gather_ms;
    stats_out.hybrid_total_time_ms = (wall_end - wall_start) * 1000.0;

    return results;
}

ParsedJob parse_input_file(const std::string& input_path) {
    std::ifstream in(input_path);
    if (!in.is_open()) {
        throw std::runtime_error("Could not open input file: " + input_path);
    }

    ParsedJob job;
    if (!(in >> job.rows >> job.columns >>
          job.thresholds.medium_min >> job.thresholds.high_min >> job.thresholds.critical_min)) {
        throw std::invalid_argument("Invalid header line in input file.");
    }

    int num_frames = 0;
    if (!(in >> num_frames) || num_frames < 0) {
        throw std::invalid_argument("Invalid frame count in input file.");
    }

    job.frames.reserve(static_cast<size_t>(num_frames));
    for (int f = 0; f < num_frames; ++f) {
        std::string tag;
        FrameInput frame;
        int num_dets = 0;
        if (!(in >> tag >> frame.frame_index >> frame.filename >>
              frame.image_width >> frame.image_height >> num_dets) ||
            tag != "FRAME" || num_dets < 0) {
            throw std::invalid_argument("Malformed FRAME entry at index " + std::to_string(f));
        }

        frame.detections.reserve(static_cast<size_t>(num_dets));
        for (int d = 0; d < num_dets; ++d) {
            std::string dtag;
            Detection det;
            if (!(in >> dtag >> det.class_id >> det.class_name >> det.confidence >>
                  det.bbox.x1 >> det.bbox.y1 >> det.bbox.x2 >> det.bbox.y2) ||
                dtag != "DET") {
                throw std::invalid_argument(
                    "Malformed DET entry in frame '" + frame.filename + "'.");
            }
            frame.detections.push_back(std::move(det));
        }
        job.frames.push_back(std::move(frame));
    }
    return job;
}

std::string serialize_results_json(
    const std::vector<FrameDensityResult>& results,
    const HybridStats& stats,
    int rows,
    int columns,
    const DensityThresholds& thresholds) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(6);
    out << "{\n";
    out << "  \"world_size\": " << stats.world_size << ",\n";
    out << "  \"requested_omp_threads\": " << stats.requested_omp_threads << ",\n";
    out << "  \"total_workers_requested\": " << stats.total_workers_requested << ",\n";
    out << "  \"total_workers_actual\": " << stats.total_workers_actual << ",\n";
    out << "  \"mpi_thread_level\": \"" << escape_json(stats.mpi_thread_level) << "\",\n";
    out << "  \"omp_schedule\": \"" << escape_json(stats.omp_schedule) << "\",\n";
    out << "  \"total_frames_input\": " << stats.total_frames_input << ",\n";
    out << "  \"total_frames_processed\": " << stats.total_frames_processed << ",\n";
    out << "  \"mpi_bcast_time_ms\": " << stats.mpi_bcast_time_ms << ",\n";
    out << "  \"mpi_scatter_time_ms\": " << stats.mpi_scatter_time_ms << ",\n";
    out << "  \"mpi_compute_time_ms\": " << stats.mpi_compute_time_ms << ",\n";
    out << "  \"mpi_gather_time_ms\": " << stats.mpi_gather_time_ms << ",\n";
    out << "  \"mpi_comm_time_ms\": " << stats.mpi_comm_time_ms << ",\n";
    out << "  \"hybrid_total_time_ms\": " << stats.hybrid_total_time_ms << ",\n";
    out << "  \"grid\": {\"rows\": " << rows << ", \"columns\": " << columns << "},\n";
    out << "  \"thresholds\": {\n";
    out << "    \"medium_min\": " << thresholds.medium_min << ",\n";
    out << "    \"high_min\": " << thresholds.high_min << ",\n";
    out << "    \"critical_min\": " << thresholds.critical_min << "\n";
    out << "  },\n";
    out << "  \"rank_stats\": [\n";
    for (size_t i = 0; i < stats.rank_stats.size(); ++i) {
        const auto& rs = stats.rank_stats[i];
        out << "    {\"rank\": " << rs.rank
            << ", \"frames_assigned\": " << rs.frames_assigned
            << ", \"frames_processed\": " << rs.frames_processed
            << ", \"requested_omp_threads\": " << rs.requested_omp_threads
            << ", \"max_omp_threads\": " << rs.max_omp_threads
            << ", \"actual_omp_threads\": " << rs.actual_omp_threads
            << ", \"compute_time_ms\": " << rs.compute_time_ms << "}"
            << (i + 1 < stats.rank_stats.size() ? "," : "") << "\n";
    }
    out << "  ],\n";
    out << "  \"frames\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        out << "    {\n";
        out << "      \"frame_index\": " << r.frame_index << ",\n";
        out << "      \"filename\": \"" << escape_json(r.filename) << "\",\n";
        out << "      \"image_width\": " << r.image_width << ",\n";
        out << "      \"image_height\": " << r.image_height << ",\n";
        out << "      \"total_people\": " << r.total_people << ",\n";
        out << std::setprecision(8);
        out << "      \"overall_raw_density\": " << r.overall_raw_density << ",\n";
        out << std::setprecision(2);
        out << "      \"overall_density\": " << r.overall_density << ",\n";
        out << "      \"overall_level\": \"" << escape_json(r.overall_level) << "\",\n";
        out << "      \"grid\": {\"rows\": " << r.grid_rows << ", \"columns\": " << r.grid_cols << "},\n";
        out << "      \"owner_rank\": " << r.owner_rank << ",\n";
        out << "      \"thread_id\": " << r.thread_id << ",\n";
        out << "      \"regions\": [\n";
        for (size_t j = 0; j < r.regions.size(); ++j) {
            const auto& reg = r.regions[j];
            out << "        {\n";
            out << "          \"region_name\": \"" << escape_json(reg.region_name) << "\",\n";
            out << "          \"people_count\": " << reg.people_count << ",\n";
            out << "          \"area_pixels\": " << reg.area_pixels << ",\n";
            out << std::setprecision(8);
            out << "          \"raw_density\": " << reg.raw_density << ",\n";
            out << std::setprecision(2);
            out << "          \"normalized_density\": " << reg.normalized_density << ",\n";
            out << "          \"density_level\": \"" << escape_json(reg.density_level) << "\"\n";
            out << "        }" << (j + 1 < r.regions.size() ? "," : "") << "\n";
        }
        out << "      ]\n";
        out << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
    return out.str();
}

}  // namespace crowd_hybrid

#ifndef HYBRID_PROCESSOR_NO_MAIN
int main(int argc, char* argv[]) {
    // Request MPI_THREAD_FUNNELED: only the main thread ever calls MPI routines;
    // OpenMP worker threads perform pure local computation.
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const std::string level_str = crowd_hybrid::HybridProcessor::mpi_thread_level_name(provided);

    if (provided < MPI_THREAD_FUNNELED) {
        if (rank == 0) {
            std::cerr << "Error: MPI runtime provided " << level_str
                      << ", below required MPI_THREAD_FUNNELED.\n";
        }
        MPI_Finalize();
        return 1;
    }

    if (argc < 3 || argc > 4) {
        if (rank == 0) {
            std::cerr << "Usage: mpirun -np <P> hybrid_processor <input.txt> <output.json> [omp_threads]\n";
        }
        MPI_Finalize();
        return 1;
    }

    const std::string input_path = argv[1];
    const std::string output_path = argv[2];
    int requested_threads = 0;
    if (argc == 4) {
        try {
            requested_threads = std::stoi(argv[3]);
        } catch (const std::exception&) {
            if (rank == 0) {
                std::cerr << "Error: omp_threads must be an integer.\n";
            }
            MPI_Finalize();
            return 1;
        }
    }

    int parse_error = 0;
    std::string parse_err_msg;
    crowd_hybrid::ParsedJob job;
    if (rank == 0) {
        try {
            job = crowd_hybrid::parse_input_file(input_path);
        } catch (const std::exception& exc) {
            parse_error = 1;
            parse_err_msg = exc.what();
        }
    }

    MPI_Bcast(&parse_error, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (parse_error != 0) {
        if (rank == 0) {
            std::cerr << "Error: " << parse_err_msg << "\n";
        }
        MPI_Finalize();
        return 1;
    }

    int exit_code = 0;
    try {
        crowd_hybrid::HybridStats stats;
        const auto results = crowd_hybrid::HybridProcessor::process_hybrid(
            job.frames, job.rows, job.columns, job.thresholds,
            requested_threads, level_str, MPI_COMM_WORLD, stats);

        if (rank == 0) {
            const std::string json_text = crowd_hybrid::serialize_results_json(
                results, stats, job.rows, job.columns, job.thresholds);
            std::ofstream out(output_path);
            if (!out.is_open()) {
                std::cerr << "Error: Could not open output file: " << output_path << "\n";
                exit_code = 1;
            } else {
                out << json_text;
            }
        }
    } catch (const std::exception& exc) {
        if (rank == 0) {
            std::cerr << "Error: " << exc.what() << "\n";
        }
        exit_code = 1;
    }

    MPI_Bcast(&exit_code, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return exit_code;
}
#endif
