#include "aoi/inspector.hpp"

#include <opencv2/core/version.hpp>
#if CV_VERSION_MAJOR >= 5
#include <opencv2/geometry.hpp>
#endif
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <stdexcept>

namespace {

cv::Mat to_grayscale(const cv::Mat& image)
{
    if (image.channels() == 1) {
        return image.clone();
    }

    cv::Mat gray;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    return gray;
}

int valid_odd_kernel(int value)
{
    value = std::max(value, 1);
    return value % 2 == 0 ? value + 1 : value;
}

std::vector<aoi::Defect> merge_overlapping_defects(
    const std::vector<aoi::Defect>& defects
)
{
    std::vector<aoi::Defect> merged;
    for (const auto& defect : defects) {
        aoi::Defect candidate = defect;
        std::size_t index = 0;
        while (index < merged.size()) {
            if ((candidate.bounding_box & merged[index].bounding_box).area() == 0) {
                ++index;
                continue;
            }

            const double combined_area = candidate.contour_area + merged[index].contour_area;
            const double weighted_difference =
                candidate.mean_difference * candidate.contour_area
                + merged[index].mean_difference * merged[index].contour_area;
            candidate.bounding_box = candidate.bounding_box | merged[index].bounding_box;
            candidate.contour_area = combined_area;
            candidate.mean_difference = combined_area > 0.0
                ? weighted_difference / combined_area
                : 0.0;
            merged.erase(merged.begin() + static_cast<std::ptrdiff_t>(index));
            index = 0;
        }
        merged.push_back(candidate);
    }
    return merged;
}

cv::Mat align_to_reference(
    const cv::Mat& reference_gray,
    const cv::Mat& inspected_image,
    const cv::Mat& inspected_gray,
    bool& succeeded
)
{
    const double scale = std::min(
        1.0,
        1000.0 / std::max(reference_gray.cols, reference_gray.rows)
    );
    cv::Mat reference_small;
    cv::Mat inspected_small;
    cv::resize(reference_gray, reference_small, cv::Size(), scale, scale, cv::INTER_AREA);
    cv::resize(inspected_gray, inspected_small, cv::Size(), scale, scale, cv::INTER_AREA);

    cv::Mat initial_difference;
    cv::absdiff(reference_small, inspected_small, initial_difference);
    if (cv::mean(initial_difference)[0] < 8.0) {
        succeeded = true;
        return inspected_image.clone();
    }

    cv::Mat warp_matrix = cv::Mat::eye(2, 3, CV_32F);
    const cv::TermCriteria criteria(
        cv::TermCriteria::COUNT | cv::TermCriteria::EPS,
        100,
        1e-6
    );

    try {
        cv::findTransformECC(
            reference_small,
            inspected_small,
            warp_matrix,
            cv::MOTION_EUCLIDEAN,
            criteria
        );

        warp_matrix.at<float>(0, 2) /= static_cast<float>(scale);
        warp_matrix.at<float>(1, 2) /= static_cast<float>(scale);

        cv::Mat aligned;
        cv::warpAffine(
            inspected_image,
            aligned,
            warp_matrix,
            reference_gray.size(),
            cv::INTER_LINEAR | cv::WARP_INVERSE_MAP,
            cv::BORDER_REPLICATE
        );
        succeeded = true;
        return aligned;
    } catch (const cv::Exception&) {
        succeeded = false;
        return inspected_image.clone();
    }
}

}  // namespace

namespace aoi {

void render_annotation(InspectionResult& result)
{
    if (result.aligned_image.channels() == 1) {
        cv::cvtColor(result.aligned_image, result.annotated_image, cv::COLOR_GRAY2BGR);
    } else {
        result.annotated_image = result.aligned_image.clone();
    }

    for (std::size_t index = 0; index < result.defects.size(); ++index) {
        const auto& defect = result.defects[index];
        cv::rectangle(result.annotated_image, defect.bounding_box, cv::Scalar(0, 0, 255), 2);
        std::string label = defect.defect_type == "unknown"
            ? "DEFECT " + std::to_string(index + 1)
            : defect.defect_type;
        std::replace(label.begin(), label.end(), '_', ' ');
        std::transform(
            label.begin(),
            label.end(),
            label.begin(),
            [](unsigned char character) {
                return static_cast<char>(std::toupper(character));
            }
        );
        cv::putText(
            result.annotated_image,
            label,
            cv::Point(defect.bounding_box.x, std::max(defect.bounding_box.y - 6, 15)),
            cv::FONT_HERSHEY_SIMPLEX,
            0.45,
            cv::Scalar(0, 0, 255),
            1,
            cv::LINE_AA
        );
    }

    cv::putText(
        result.annotated_image,
        result.passed ? "PASS" : "FAIL",
        cv::Point(16, 32),
        cv::FONT_HERSHEY_SIMPLEX,
        0.9,
        result.passed ? cv::Scalar(0, 180, 0) : cv::Scalar(0, 0, 255),
        2,
        cv::LINE_AA
    );
}

Inspector::Inspector(InspectorConfig config)
    : config_(config)
{
    if (config_.difference_threshold < 0 || config_.difference_threshold > 255) {
        throw std::invalid_argument("difference_threshold must be in [0, 255]");
    }
    if (config_.minimum_defect_area < 0.0) {
        throw std::invalid_argument("minimum_defect_area must be non-negative");
    }
}

InspectionResult Inspector::inspect(
    const cv::Mat& reference_image,
    const cv::Mat& inspected_image
) const
{
    if (reference_image.empty() || inspected_image.empty()) {
        throw std::invalid_argument("reference and inspected images must not be empty");
    }
    if (reference_image.size() != inspected_image.size()) {
        throw std::invalid_argument("reference and inspected images must have the same size");
    }

    const auto started_at = std::chrono::steady_clock::now();
    InspectionResult result;

    const cv::Mat reference_gray = to_grayscale(reference_image);
    const cv::Mat inspected_gray = to_grayscale(inspected_image);

    if (config_.enable_alignment) {
        result.aligned_image = align_to_reference(
            reference_gray,
            inspected_image,
            inspected_gray,
            result.alignment_succeeded
        );
    } else {
        result.aligned_image = inspected_image.clone();
    }

    cv::Mat aligned_gray = to_grayscale(result.aligned_image);
    const int blur_size = valid_odd_kernel(config_.blur_kernel_size);
    cv::Mat reference_blurred;
    cv::Mat inspected_blurred;
    cv::GaussianBlur(reference_image, reference_blurred, cv::Size(blur_size, blur_size), 0.0);
    cv::GaussianBlur(result.aligned_image, inspected_blurred, cv::Size(blur_size, blur_size), 0.0);

    cv::Mat color_difference;
    cv::absdiff(reference_blurred, inspected_blurred, color_difference);
    if (color_difference.channels() == 1) {
        result.difference_image = color_difference;
    } else {
        std::vector<cv::Mat> channels;
        cv::split(color_difference, channels);
        cv::max(channels[0], channels[1], result.difference_image);
        cv::max(result.difference_image, channels[2], result.difference_image);
    }
    cv::threshold(
        result.difference_image,
        result.defect_mask,
        config_.difference_threshold,
        255,
        cv::THRESH_BINARY
    );

    const int morphology_size = valid_odd_kernel(config_.morphology_kernel_size);
    const cv::Mat kernel = cv::getStructuringElement(
        cv::MORPH_RECT,
        cv::Size(morphology_size, morphology_size)
    );
    cv::morphologyEx(
        result.defect_mask,
        result.defect_mask,
        cv::MORPH_CLOSE,
        kernel,
        cv::Point(-1, -1),
        config_.morphology_iterations
    );

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(
        result.defect_mask.clone(),
        contours,
        cv::RETR_EXTERNAL,
        cv::CHAIN_APPROX_SIMPLE
    );

    for (const auto& contour : contours) {
        const double area = cv::contourArea(contour);
        if (area < config_.minimum_defect_area) {
            continue;
        }

        const cv::Rect raw_box = cv::boundingRect(contour);
        const int padding = std::max(config_.bounding_box_padding, 0);
        const cv::Rect image_bounds(
            0,
            0,
            result.difference_image.cols,
            result.difference_image.rows
        );
        const cv::Rect padded_box(
            std::max(raw_box.x - padding, 0),
            std::max(raw_box.y - padding, 0),
            raw_box.width + padding * 2,
            raw_box.height + padding * 2
        );
        const cv::Rect box = padded_box & image_bounds;
        result.defects.push_back({
            box,
            area,
            cv::mean(result.difference_image(raw_box), result.defect_mask(raw_box))[0]
        });
    }

    result.defects = merge_overlapping_defects(result.defects);
    std::sort(
        result.defects.begin(),
        result.defects.end(),
        [](const Defect& left, const Defect& right) {
            return left.contour_area > right.contour_area;
        }
    );

    result.passed = result.defects.empty();
    render_annotation(result);

    const auto finished_at = std::chrono::steady_clock::now();
    result.processing_time_ms = std::chrono::duration<double, std::milli>(
        finished_at - started_at
    ).count();
    return result;
}

}  // namespace aoi

