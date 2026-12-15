#include "aoi/classifier.hpp"
#include "aoi/inspector.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/ml.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Arguments {
    std::string manifest = "data/processed/manifest.csv";
    std::string dataset_root = "data/raw/PCB_DATASET";
    std::string model = "models/pcb_defect_svm.yml";
    std::string report = "docs/classification_holdout.json";
    std::set<std::string> holdout_boards = {"11", "12"};
    bool train_all = false;
};

struct Record {
    std::string board_id;
    std::string defect_class;
    std::string reference_path;
    std::string image_path;
    std::vector<cv::Rect> boxes;
};

std::vector<std::string> split(const std::string& text, char delimiter)
{
    std::vector<std::string> parts;
    std::stringstream stream(text);
    std::string part;
    while (std::getline(stream, part, delimiter)) {
        parts.push_back(part);
    }
    return parts;
}

Arguments parse_arguments(int argc, char* argv[])
{
    Arguments arguments;
    for (int index = 1; index < argc; ++index) {
        const std::string option = argv[index];
        auto next = [&]() {
            if (index + 1 >= argc) {
                throw std::invalid_argument("Missing value after " + option);
            }
            return std::string(argv[++index]);
        };
        if (option == "--manifest") {
            arguments.manifest = next();
        } else if (option == "--dataset-root") {
            arguments.dataset_root = next();
        } else if (option == "--model") {
            arguments.model = next();
        } else if (option == "--report") {
            arguments.report = next();
        } else if (option == "--holdout") {
            arguments.holdout_boards.clear();
            for (const auto& board : split(next(), ',')) {
                arguments.holdout_boards.insert(board);
            }
        } else if (option == "--train-all") {
            arguments.train_all = true;
        } else if (option == "--help") {
            std::cout
                << "Usage: train_defect_classifier [options]\n"
                << "  --manifest PATH       Prepared CSV manifest\n"
                << "  --dataset-root PATH   PCB_DATASET root\n"
                << "  --model PATH          Output SVM model\n"
                << "  --report PATH         Holdout metrics JSON\n"
                << "  --holdout 11,12       Board IDs used only for testing\n"
                << "  --train-all           Use every board for the final model\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown option: " + option);
        }
    }
    return arguments;
}

std::vector<Record> read_manifest(const std::string& path)
{
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Unable to read manifest: " + path);
    }

    std::vector<Record> records;
    std::string line;
    std::getline(input, line);
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        const auto fields = split(line, ',');
        if (fields.size() < 8) {
            throw std::runtime_error("Invalid manifest row: " + line);
        }
        Record record;
        record.board_id = fields[1];
        record.defect_class = fields[2];
        record.reference_path = fields[4];
        record.image_path = fields[5];
        for (const auto& encoded_box : split(fields[7], ';')) {
            const auto values = split(encoded_box, ':');
            if (values.size() != 4) {
                continue;
            }
            const int left = std::stoi(values[0]);
            const int top = std::stoi(values[1]);
            const int right = std::stoi(values[2]);
            const int bottom = std::stoi(values[3]);
            record.boxes.emplace_back(left, top, right - left, bottom - top);
        }
        records.push_back(std::move(record));
    }
    return records;
}

cv::Rect add_padding(const cv::Rect& box, const cv::Size& size, int padding)
{
    return cv::Rect(
        box.x - padding,
        box.y - padding,
        box.width + padding * 2,
        box.height + padding * 2
    ) & cv::Rect(0, 0, size.width, size.height);
}

void append_sample(
    cv::Mat& samples,
    cv::Mat& labels,
    const std::vector<float>& features,
    int label
)
{
    cv::Mat row(1, static_cast<int>(features.size()), CV_32F);
    std::copy(features.begin(), features.end(), row.ptr<float>());
    samples.push_back(row);
    labels.push_back(label);
}

void ensure_parent(const std::string& path)
{
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }
}

void write_report(
    const std::string& path,
    const std::vector<std::vector<int>>& confusion,
    int train_count,
    int test_count
)
{
    const auto& names = aoi::DefectClassifier::class_names();
    int correct = 0;
    double macro_f1 = 0.0;
    for (int index = 0; index < aoi::DefectClassifier::class_count; ++index) {
        correct += confusion[index][index];
        int predicted_total = 0;
        int actual_total = 0;
        for (int other = 0; other < aoi::DefectClassifier::class_count; ++other) {
            predicted_total += confusion[other][index];
            actual_total += confusion[index][other];
        }
        const double precision = predicted_total == 0
            ? 0.0 : static_cast<double>(confusion[index][index]) / predicted_total;
        const double recall = actual_total == 0
            ? 0.0 : static_cast<double>(confusion[index][index]) / actual_total;
        macro_f1 += precision + recall == 0.0
            ? 0.0 : 2.0 * precision * recall / (precision + recall);
    }
    macro_f1 /= aoi::DefectClassifier::class_count;

    ensure_parent(path);
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("Unable to write report: " + path);
    }
    output << std::fixed << std::setprecision(6);
    output << "{\n";
    output << "  \"split_strategy\": \"grouped_by_board_id\",\n";
    output << "  \"train_objects\": " << train_count << ",\n";
    output << "  \"test_objects\": " << test_count << ",\n";
    output << "  \"accuracy\": "
           << (test_count == 0 ? 0.0 : static_cast<double>(correct) / test_count) << ",\n";
    output << "  \"macro_f1\": " << macro_f1 << ",\n";
    output << "  \"classes\": [\n";
    for (int class_id = 0; class_id < aoi::DefectClassifier::class_count; ++class_id) {
        int predicted_total = 0;
        int actual_total = 0;
        for (int other = 0; other < aoi::DefectClassifier::class_count; ++other) {
            predicted_total += confusion[other][class_id];
            actual_total += confusion[class_id][other];
        }
        const int true_positive = confusion[class_id][class_id];
        const double precision = predicted_total == 0
            ? 0.0 : static_cast<double>(true_positive) / predicted_total;
        const double recall = actual_total == 0
            ? 0.0 : static_cast<double>(true_positive) / actual_total;
        const double f1 = precision + recall == 0.0
            ? 0.0 : 2.0 * precision * recall / (precision + recall);
        output << "    {\"name\": \"" << names[class_id]
               << "\", \"precision\": " << precision
               << ", \"recall\": " << recall
               << ", \"f1\": " << f1 << "}";
        output << (class_id + 1 == aoi::DefectClassifier::class_count ? "\n" : ",\n");
    }
    output << "  ],\n";
    output << "  \"confusion_matrix\": [\n";
    for (int actual = 0; actual < aoi::DefectClassifier::class_count; ++actual) {
        output << "    [";
        for (int predicted = 0; predicted < aoi::DefectClassifier::class_count; ++predicted) {
            output << confusion[actual][predicted];
            if (predicted + 1 < aoi::DefectClassifier::class_count) {
                output << ", ";
            }
        }
        output << "]";
        output << (actual + 1 == aoi::DefectClassifier::class_count ? "\n" : ",\n");
    }
    output << "  ]\n";
    output << "}\n";
}

}  // namespace

int main(int argc, char* argv[])
{
    try {
        const Arguments arguments = parse_arguments(argc, argv);
        const auto records = read_manifest(arguments.manifest);
        const std::filesystem::path root(arguments.dataset_root);
        const aoi::DefectClassifier feature_extractor;

        aoi::InspectorConfig config;
        config.enable_alignment = false;
        const aoi::Inspector inspector(config);

        cv::Mat train_samples;
        cv::Mat train_labels;
        cv::Mat test_samples;
        cv::Mat test_labels;

        std::string cached_reference_path;
        cv::Mat cached_reference;
        int processed = 0;
        for (const auto& record : records) {
            const int label = aoi::DefectClassifier::class_id(record.defect_class);
            if (label < 0) {
                throw std::runtime_error("Unknown class: " + record.defect_class);
            }

            const std::string reference_path = (root / record.reference_path).string();
            if (reference_path != cached_reference_path) {
                cached_reference = cv::imread(reference_path, cv::IMREAD_COLOR);
                cached_reference_path = reference_path;
            }
            const cv::Mat inspected = cv::imread(
                (root / record.image_path).string(),
                cv::IMREAD_COLOR
            );
            if (cached_reference.empty() || inspected.empty()) {
                throw std::runtime_error("Unable to load training image: " + record.image_path);
            }

            const auto result = inspector.inspect(cached_reference, inspected);
            const bool is_test = !arguments.train_all
                && arguments.holdout_boards.count(record.board_id) > 0;
            for (const auto& box : record.boxes) {
                const cv::Rect padded = add_padding(box, result.difference_image.size(), 5);
                const auto features = feature_extractor.compute_features(
                    result.difference_image,
                    padded
                );
                append_sample(
                    is_test ? test_samples : train_samples,
                    is_test ? test_labels : train_labels,
                    features,
                    label
                );
            }
            ++processed;
            if (processed % 100 == 0) {
                std::cout << "Prepared " << processed << "/" << records.size() << " images\n";
            }
        }

        if (train_samples.empty()) {
            throw std::runtime_error("No training samples were prepared");
        }

        auto svm = cv::ml::SVM::create();
        svm->setType(cv::ml::SVM::C_SVC);
        svm->setKernel(cv::ml::SVM::LINEAR);
        svm->setC(2.5);
        svm->setTermCriteria(cv::TermCriteria(
            cv::TermCriteria::MAX_ITER | cv::TermCriteria::EPS,
            2000,
            1e-6
        ));
        std::cout << "Training with " << train_samples.rows << " objects...\n";
        if (!svm->train(train_samples, cv::ml::ROW_SAMPLE, train_labels)) {
            throw std::runtime_error("SVM training failed");
        }

        ensure_parent(arguments.model);
        svm->save(arguments.model);
        std::cout << "Saved model: " << arguments.model << '\n';

        if (!arguments.train_all) {
            if (test_samples.empty()) {
                throw std::runtime_error("Holdout split has no test samples");
            }
            std::vector<std::vector<int>> confusion(
                aoi::DefectClassifier::class_count,
                std::vector<int>(aoi::DefectClassifier::class_count, 0)
            );
            int correct = 0;
            for (int row = 0; row < test_samples.rows; ++row) {
                const int actual = test_labels.at<int>(row, 0);
                const int predicted = static_cast<int>(svm->predict(test_samples.row(row)));
                if (actual == predicted) {
                    ++correct;
                }
                if (predicted >= 0 && predicted < aoi::DefectClassifier::class_count) {
                    ++confusion[actual][predicted];
                }
            }
            write_report(
                arguments.report,
                confusion,
                train_samples.rows,
                test_samples.rows
            );
            std::cout << "Holdout accuracy: " << std::fixed << std::setprecision(4)
                      << static_cast<double>(correct) / test_samples.rows << '\n';
            std::cout << "Saved report: " << arguments.report << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
