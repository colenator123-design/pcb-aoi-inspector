#include "aoi/classifier.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <stdexcept>

namespace aoi {

DefectClassifier::DefectClassifier()
    : hog_(
          cv::Size(64, 64),
          cv::Size(16, 16),
          cv::Size(8, 8),
          cv::Size(8, 8),
          9
      )
{
}

DefectClassifier::DefectClassifier(const std::string& model_path)
    : DefectClassifier()
{
    model_ = cv::Algorithm::load<cv::ml::SVM>(model_path);
    if (model_.empty() || !model_->isTrained()) {
        throw std::runtime_error("Unable to load a trained SVM model: " + model_path);
    }
}

const std::vector<std::string>& DefectClassifier::class_names()
{
    static const std::vector<std::string> names = {
        "missing_hole",
        "mouse_bite",
        "open_circuit",
        "short",
        "spur",
        "spurious_copper",
    };
    return names;
}

int DefectClassifier::class_id(const std::string& class_name)
{
    const auto& names = class_names();
    const auto found = std::find(names.begin(), names.end(), class_name);
    return found == names.end()
        ? -1
        : static_cast<int>(std::distance(names.begin(), found));
}

std::vector<float> DefectClassifier::compute_features(
    const cv::Mat& difference_image,
    const cv::Rect& box
) const
{
    if (difference_image.empty()) {
        throw std::invalid_argument("difference image must not be empty");
    }
    const cv::Rect bounds(0, 0, difference_image.cols, difference_image.rows);
    const cv::Rect clipped = box & bounds;
    if (clipped.empty()) {
        throw std::invalid_argument("classification box is outside the image");
    }

    cv::Mat gray;
    if (difference_image.channels() == 1) {
        gray = difference_image(clipped);
    } else {
        cv::cvtColor(difference_image(clipped), gray, cv::COLOR_BGR2GRAY);
    }

    cv::Mat normalized;
    cv::resize(gray, normalized, cv::Size(64, 64), 0.0, 0.0, cv::INTER_AREA);
    cv::equalizeHist(normalized, normalized);

    std::vector<float> features;
    hog_.compute(normalized, features, cv::Size(8, 8), cv::Size(0, 0));
    return features;
}

int DefectClassifier::predict_class_id(
    const cv::Mat& difference_image,
    const cv::Rect& box
) const
{
    if (model_.empty() || !model_->isTrained()) {
        throw std::runtime_error("Cannot predict without a trained SVM model");
    }
    const std::vector<float> features = compute_features(difference_image, box);
    const cv::Mat sample(1, static_cast<int>(features.size()), CV_32F, const_cast<float*>(features.data()));
    const int predicted = static_cast<int>(model_->predict(sample));
    return predicted >= 0 && predicted < class_count ? predicted : -1;
}

std::string DefectClassifier::predict(
    const cv::Mat& difference_image,
    const cv::Rect& box
) const
{
    const int predicted = predict_class_id(difference_image, box);
    return predicted >= 0 ? class_names()[predicted] : "unknown";
}

}  // namespace aoi

