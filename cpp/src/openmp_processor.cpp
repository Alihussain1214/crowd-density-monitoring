#include "openmp_processor.h"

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

namespace crowd {

namespace {

// COCO class ID for "person".
constexpr int kPersonClassId = 0;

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

}  // namespace

OpenMPProcessor::OpenMPProcessor(int rows, int columns, DensityThresholds thresholds)
    : rows_(rows), columns_(columns), thresholds_(thresholds) {
    if (rows_ < 1) {
        throw std::invalid_argument("Grid rows must be >= 1.");
    }
    if (columns_ < 1) {
        throw std::invalid_argument("Grid columns must be >= 1.");
    }
    if (!std::isfinite(thresholds_.medium_min) ||
        !std::isfinite(thresholds_.high_min) ||
        !std::isfinite(thresholds_.critical_min) ||
        !(0.0 < thresholds_.medium_min &&
          thresholds_.medium_min < thresholds_.high_min &&
          thresholds_.high_min < thresholds_.critical_min)) {
        throw std::invalid_argument(
            "Thresholds must satisfy 0 < medium_min < high_min < critical_min.");
    }
}

int OpenMPProcessor::get_max_available_threads() {
    return omp_get_max_threads();
}

std::string OpenMPProcessor::classify_density(
    double normalized_density,
    const DensityThresholds& thresholds) {
    if (!std::isfinite(normalized_density) || normalized_density < 0.0) {
        throw std::invalid_argument("normalized_density must be non-negative and finite.");
    }
    if (normalized_density < thresholds.medium_min) {
        return "Low";
    }
    if (normalized_density < thresholds.high_min) {
        return "Medium";
    }
    if (normalized_density < thresholds.critical_min) {
        return "High";
    }
    return "Critical";
}

bool OpenMPProcessor::is_person_detection(const Detection& det) {
    if (det.class_id != kPersonClassId) {
        return false;
    }
    if (!det.class_name.empty() && to_lower(det.class_name) != "person") {
        return false;
    }
    return true;
}

void OpenMPProcessor::validate_frame(const FrameInput& frame) {
    if (frame.image_width <= 0 || frame.image_height <= 0) {
        throw std::invalid_argument(
            "Invalid image dimensions for frame '" + frame.filename + "'.");
    }
    for (const auto& det : frame.detections) {
        if (!is_person_detection(det)) {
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

std::string OpenMPProcessor::region_name(int row, int col) const {
    if (rows_ == 2 && columns_ == 2) {
        if (row == 0 && col == 0) return "Top Left";
        if (row == 0 && col == 1) return "Top Right";
        if (row == 1 && col == 0) return "Bottom Left";
        return "Bottom Right";
    }
    return "Row " + std::to_string(row + 1) + ", Col " + std::to_string(col + 1);
}

FrameDensityResult OpenMPProcessor::process_single_frame(const FrameInput& frame) const {
    validate_frame(frame);

    const int width = frame.image_width;
    const int height = frame.image_height;
    const int num_regions = rows_ * columns_;

    std::vector<int> counts(static_cast<size_t>(num_regions), 0);
    int total_people = 0;

    for (const auto& det : frame.detections) {
        if (!is_person_detection(det)) {
            continue;
        }

        double center_x = (det.bbox.x1 + det.bbox.x2) / 2.0;
        double center_y = (det.bbox.y1 + det.bbox.y2) / 2.0;

        // Clamp centers on the exact right/bottom edge into valid grid bounds.
        if (center_x >= static_cast<double>(width)) {
            center_x = static_cast<double>(width) - 1e-6;
        }
        if (center_y >= static_cast<double>(height)) {
            center_y = static_cast<double>(height) - 1e-6;
        }

        int col_idx = std::min(
            columns_ - 1,
            static_cast<int>((center_x * columns_) / static_cast<double>(width)));
        int row_idx = std::min(
            rows_ - 1,
            static_cast<int>((center_y * rows_) / static_cast<double>(height)));

        const int flat_idx = row_idx * columns_ + col_idx;
        counts[static_cast<size_t>(flat_idx)] += 1;
        total_people += 1;
    }

    FrameDensityResult result;
    result.frame_index = frame.frame_index;
    result.filename = frame.filename;
    result.image_width = width;
    result.image_height = height;
    result.total_people = total_people;
    result.grid_rows = rows_;
    result.grid_cols = columns_;
    result.regions.reserve(static_cast<size_t>(num_regions));

    for (int r = 0; r < rows_; ++r) {
        const int y_start = (r * height) / rows_;
        const int y_end = ((r + 1) * height) / rows_;
        const int64_t reg_h = static_cast<int64_t>(y_end - y_start);

        for (int c = 0; c < columns_; ++c) {
            const int x_start = (c * width) / columns_;
            const int x_end = ((c + 1) * width) / columns_;
            const int64_t reg_w = static_cast<int64_t>(x_end - x_start);
            const int64_t area = reg_w * reg_h;

            const int flat_idx = r * columns_ + c;
            const int p_count = counts[static_cast<size_t>(flat_idx)];
            const double raw_density =
                (area > 0) ? (static_cast<double>(p_count) / static_cast<double>(area)) : 0.0;
            const double norm_density = raw_density * 100000.0;

            RegionDensity reg;
            reg.region_name = region_name(r, c);
            reg.people_count = p_count;
            reg.area_pixels = area;
            reg.raw_density = round_to(raw_density, 8);
            reg.normalized_density = round_to(norm_density, 2);
            reg.density_level = classify_density(norm_density, thresholds_);
            result.regions.push_back(std::move(reg));
        }
    }

    const int64_t total_area = static_cast<int64_t>(width) * static_cast<int64_t>(height);
    const double overall_raw =
        (total_area > 0) ? (static_cast<double>(total_people) / static_cast<double>(total_area)) : 0.0;
    const double overall_norm = overall_raw * 100000.0;

    result.overall_raw_density = round_to(overall_raw, 8);
    result.overall_density = round_to(overall_norm, 2);
    result.overall_level = classify_density(overall_norm, thresholds_);
    result.thread_id = omp_get_thread_num();
    return result;
}

std::vector<FrameDensityResult> OpenMPProcessor::process_frames(
    const std::vector<FrameInput>& frames,
    int requested_threads,
    OpenMPStats& stats_out) const {
    const int max_available = get_max_available_threads();
    const int effective_threads =
        (requested_threads > 0) ? requested_threads : max_available;

    stats_out = OpenMPStats{};
    stats_out.requested_threads = effective_threads;
    stats_out.max_threads_available = max_available;
    stats_out.schedule_type = "static";

    if (frames.empty()) {
        stats_out.actual_threads_used = 0;
        stats_out.compute_time_ms = 0.0;
        return {};
    }

    // Validate every frame before entering the parallel region so exceptions
    // never escape across OpenMP thread boundaries.
    for (const auto& frame : frames) {
        validate_frame(frame);
    }

    // Pre-allocate output vector so each thread writes to a unique index
    // results[i] — eliminating race conditions and preserving frame order.
    std::vector<FrameDensityResult> results(frames.size());
    int actual_threads = 1;

    const double t_start = omp_get_wtime();

    // schedule(static): every frame performs very similar grid-counting work,
    // so equal contiguous chunks minimize scheduling overhead.
    #pragma omp parallel num_threads(effective_threads) default(none) shared(frames, results, actual_threads)
    {
        #pragma omp single
        {
            actual_threads = omp_get_num_threads();
        }

        #pragma omp for schedule(static)
        for (int i = 0; i < static_cast<int>(frames.size()); ++i) {
            results[static_cast<size_t>(i)] = process_single_frame(frames[static_cast<size_t>(i)]);
        }
    }

    const double t_end = omp_get_wtime();
    stats_out.actual_threads_used = actual_threads;
    stats_out.compute_time_ms = (t_end - t_start) * 1000.0;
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
    const OpenMPStats& stats,
    int rows,
    int columns,
    const DensityThresholds& thresholds) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(6);
    out << "{\n";
    out << "  \"requested_threads\": " << stats.requested_threads << ",\n";
    out << "  \"max_threads_available\": " << stats.max_threads_available << ",\n";
    out << "  \"actual_threads_used\": " << stats.actual_threads_used << ",\n";
    out << "  \"schedule\": \"" << escape_json(stats.schedule_type) << "\",\n";
    out << "  \"compute_time_ms\": " << stats.compute_time_ms << ",\n";
    out << "  \"grid\": {\"rows\": " << rows << ", \"columns\": " << columns << "},\n";
    out << "  \"thresholds\": {\n";
    out << "    \"medium_min\": " << thresholds.medium_min << ",\n";
    out << "    \"high_min\": " << thresholds.high_min << ",\n";
    out << "    \"critical_min\": " << thresholds.critical_min << "\n";
    out << "  },\n";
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

}  // namespace crowd

#ifndef OPENMP_PROCESSOR_NO_MAIN
int main(int argc, char* argv[]) {
    if (argc < 3 || argc > 4) {
        std::cerr << "Usage: openmp_processor <input.txt> <output.json> [num_threads]\n";
        return 1;
    }

    const std::string input_path = argv[1];
    const std::string output_path = argv[2];
    int requested_threads = 0;  // 0 => omp_get_max_threads()
    if (argc == 4) {
        try {
            requested_threads = std::stoi(argv[3]);
        } catch (const std::exception&) {
            std::cerr << "Error: num_threads must be an integer.\n";
            return 1;
        }
    }

    try {
        const auto job = crowd::parse_input_file(input_path);
        crowd::OpenMPProcessor processor(job.rows, job.columns, job.thresholds);
        crowd::OpenMPStats stats;
        const auto results = processor.process_frames(job.frames, requested_threads, stats);

        const std::string json_text = crowd::serialize_results_json(
            results, stats, job.rows, job.columns, job.thresholds);

        std::ofstream out(output_path);
        if (!out.is_open()) {
            std::cerr << "Error: Could not open output file: " << output_path << "\n";
            return 1;
        }
        out << json_text;
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "Error: " << exc.what() << "\n";
        return 1;
    }
}
#endif
