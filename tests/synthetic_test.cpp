#include "aoi/classifier.hpp"
#include "aoi/inspector.hpp"

#include <opencv2/imgproc.hpp>

#include <iostream>

int main()
{
    cv::Mat reference(300, 400, CV_8UC3, cv::Scalar(230, 230, 230));
    cv::rectangle(reference, cv::Rect(60, 80, 260, 130), cv::Scalar(30, 80, 30), -1);
    cv::circle(reference, cv::Point(120, 145), 18, cv::Scalar(220, 220, 220), -1);

    cv::Mat inspected = reference.clone();
    cv::rectangle(inspected, cv::Rect(220, 125, 32, 18), cv::Scalar(240, 240, 240), -1);

    aoi::InspectorConfig config;
    config.enable_alignment = false;
    config.difference_threshold = 25;
    config.minimum_defect_area = 30.0;

    const aoi::Inspector inspector(config);
    const aoi::InspectionResult clean_result = inspector.inspect(reference, reference);
    if (!clean_result.passed || !clean_result.defects.empty()) {
        std::cerr << "Expected identical images to PASS\n";
        return 1;
    }

    const aoi::InspectionResult result = inspector.inspect(reference, inspected);

    if (result.passed) {
        std::cerr << "Expected FAIL but received PASS\n";
        return 1;
    }
    if (result.defects.empty()) {
        std::cerr << "Expected at least one detected defect\n";
        return 1;
    }

    const cv::Rect expected(215, 120, 42, 28);
    if ((result.defects.front().bounding_box & expected).area() == 0) {
        std::cerr << "Detected box does not overlap the synthetic defect\n";
        return 1;
    }

    const aoi::DefectClassifier feature_extractor;
    const auto features = feature_extractor.compute_features(
        result.difference_image,
        result.defects.front().bounding_box
    );
    if (features.empty()) {
        std::cerr << "Expected non-empty HOG features\n";
        return 1;
    }

    std::cout << "Synthetic AOI test passed\n";
    return 0;
}
