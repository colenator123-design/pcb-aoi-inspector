#pragma once

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace aoi {

struct InspectorConfig {
    int difference_threshold = 20;
    int blur_kernel_size = 5;
    int morphology_kernel_size = 3;
    int morphology_iterations = 1;
    int bounding_box_padding = 15;
    double minimum_defect_area = 10.0;
    bool enable_alignment = true;
};

struct Defect {
    cv::Rect bounding_box;
    double contour_area = 0.0;
    double mean_difference = 0.0;
    int class_id = -1;
    std::string defect_type = "unknown";
};

struct InspectionResult {
    bool passed = true;
    bool alignment_succeeded = false;
    bool classification_performed = false;
    double processing_time_ms = 0.0;
    double classification_time_ms = 0.0;
    std::vector<Defect> defects;
    cv::Mat aligned_image;
    cv::Mat difference_image;
    cv::Mat defect_mask;
    cv::Mat annotated_image;
};

void render_annotation(InspectionResult& result);

class Inspector {
public:
    explicit Inspector(InspectorConfig config = {});

    InspectionResult inspect(
        const cv::Mat& reference_image,
        const cv::Mat& inspected_image
    ) const;

private:
    InspectorConfig config_;
};

}  // namespace aoi

