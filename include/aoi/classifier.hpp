#pragma once

#include <opencv2/core.hpp>
#include <opencv2/core/version.hpp>
#include <opencv2/ml.hpp>
#if CV_VERSION_MAJOR >= 5
#include <opencv2/xobjdetect.hpp>
#else
#include <opencv2/objdetect.hpp>
#endif

#include <string>
#include <vector>

namespace aoi {

class DefectClassifier {
public:
    static constexpr int class_count = 6;

    DefectClassifier();
    explicit DefectClassifier(const std::string& model_path);

    int predict_class_id(const cv::Mat& difference_image, const cv::Rect& box) const;
    std::string predict(const cv::Mat& difference_image, const cv::Rect& box) const;
    std::vector<float> compute_features(
        const cv::Mat& difference_image,
        const cv::Rect& box
    ) const;

    static const std::vector<std::string>& class_names();
    static int class_id(const std::string& class_name);

private:
    cv::HOGDescriptor hog_;
    cv::Ptr<cv::ml::SVM> model_;
};

}  // namespace aoi

