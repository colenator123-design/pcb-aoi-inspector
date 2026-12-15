#include "aoi/classifier.hpp"
#include "aoi/inspector.hpp"

#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

struct Arguments {
    std::string reference_path;
    std::string inspected_path;
    std::string output_path = "output/result.png";
    std::string json_path = "output/result.json";
    std::string model_path = "models/pcb_defect_svm.yml";
    bool write_image = true;
    bool classify = true;
    aoi::InspectorConfig config;
};

void print_usage(const char* executable)
{
    std::cout
        << "Usage: " << executable << " --reference REF --inspected TEST [options]\n"
        << "Options:\n"
        << "  --output PATH       Annotated output image (default: output/result.png)\n"
        << "  --json PATH         JSON report (default: output/result.json)\n"
        << "  --no-image          Skip annotated image output (batch evaluation)\n"
        << "  --model PATH        OpenCV SVM model (default: models/pcb_defect_svm.yml)\n"
        << "  --no-classify       Detect locations without classifying defect types\n"
        << "  --threshold N       Pixel difference threshold, 0-255 (default: 20)\n"
        << "  --min-area N        Minimum contour area (default: 10)\n"
        << "  --no-align          Disable ECC image alignment\n"
        << "  --help              Show this message\n";
}

Arguments parse_arguments(int argc, char* argv[])
{
    Arguments arguments;
    for (int index = 1; index < argc; ++index) {
        const std::string option = argv[index];
        auto next_value = [&]() -> std::string {
            if (index + 1 >= argc) {
                throw std::invalid_argument("Missing value after " + option);
            }
            return argv[++index];
        };

        if (option == "--reference") {
            arguments.reference_path = next_value();
        } else if (option == "--inspected") {
            arguments.inspected_path = next_value();
        } else if (option == "--output") {
            arguments.output_path = next_value();
        } else if (option == "--json") {
            arguments.json_path = next_value();
        } else if (option == "--model") {
            arguments.model_path = next_value();
        } else if (option == "--threshold") {
            arguments.config.difference_threshold = std::stoi(next_value());
        } else if (option == "--min-area") {
            arguments.config.minimum_defect_area = std::stod(next_value());
        } else if (option == "--no-align") {
            arguments.config.enable_alignment = false;
        } else if (option == "--no-image") {
            arguments.write_image = false;
        } else if (option == "--no-classify") {
            arguments.classify = false;
        } else if (option == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown option: " + option);
        }
    }

    if (arguments.reference_path.empty() || arguments.inspected_path.empty()) {
        throw std::invalid_argument("--reference and --inspected are required");
    }
    return arguments;
}

void ensure_parent_directory(const std::string& path)
{
    const std::filesystem::path parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }
}

void write_json_report(
    const std::string& path,
    const Arguments& arguments,
    const aoi::InspectionResult& result
)
{
    ensure_parent_directory(path);
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("Unable to write JSON report: " + path);
    }

    output << std::fixed << std::setprecision(2);
    output << "{\n";
    output << "  \"status\": \"" << (result.passed ? "PASS" : "FAIL") << "\",\n";
    output << "  \"alignment_succeeded\": "
           << (result.alignment_succeeded ? "true" : "false") << ",\n";
    output << "  \"classification_performed\": "
           << (result.classification_performed ? "true" : "false") << ",\n";
    output << "  \"processing_time_ms\": " << result.processing_time_ms << ",\n";
    output << "  \"classification_time_ms\": " << result.classification_time_ms << ",\n";
    output << "  \"defect_count\": " << result.defects.size() << ",\n";
    output << "  \"threshold\": " << arguments.config.difference_threshold << ",\n";
    output << "  \"minimum_area\": " << arguments.config.minimum_defect_area << ",\n";
    output << "  \"defects\": [\n";
    for (std::size_t index = 0; index < result.defects.size(); ++index) {
        const auto& defect = result.defects[index];
        output << "    {\"id\": " << index + 1
               << ", \"x\": " << defect.bounding_box.x
               << ", \"y\": " << defect.bounding_box.y
               << ", \"width\": " << defect.bounding_box.width
               << ", \"height\": " << defect.bounding_box.height
               << ", \"area\": " << defect.contour_area
               << ", \"mean_difference\": " << defect.mean_difference
               << ", \"class_id\": " << defect.class_id
               << ", \"type\": \"" << defect.defect_type << "\"}";
        output << (index + 1 < result.defects.size() ? ",\n" : "\n");
    }
    output << "  ]\n";
    output << "}\n";
}

}  // namespace

int main(int argc, char* argv[])
{
    try {
        const Arguments arguments = parse_arguments(argc, argv);
        const cv::Mat reference = cv::imread(arguments.reference_path, cv::IMREAD_COLOR);
        const cv::Mat inspected = cv::imread(arguments.inspected_path, cv::IMREAD_COLOR);
        if (reference.empty()) {
            throw std::runtime_error("Unable to read reference image: " + arguments.reference_path);
        }
        if (inspected.empty()) {
            throw std::runtime_error("Unable to read inspected image: " + arguments.inspected_path);
        }

        const aoi::Inspector inspector(arguments.config);
        aoi::InspectionResult result = inspector.inspect(reference, inspected);

        if (arguments.classify && !result.defects.empty()) {
            if (std::filesystem::exists(arguments.model_path)) {
                const auto classification_started = std::chrono::steady_clock::now();
                const aoi::DefectClassifier classifier(arguments.model_path);
                for (auto& defect : result.defects) {
                    defect.class_id = classifier.predict_class_id(
                        result.difference_image,
                        defect.bounding_box
                    );
                    defect.defect_type = defect.class_id >= 0
                        ? aoi::DefectClassifier::class_names()[defect.class_id]
                        : "unknown";
                }
                result.classification_performed = true;
                result.classification_time_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - classification_started
                ).count();
                aoi::render_annotation(result);
            } else {
                std::cerr << "Warning: classifier model not found: "
                          << arguments.model_path << '\n';
            }
        }

        if (arguments.write_image) {
            ensure_parent_directory(arguments.output_path);
            if (!cv::imwrite(arguments.output_path, result.annotated_image)) {
                throw std::runtime_error("Unable to write output image: " + arguments.output_path);
            }
        }
        write_json_report(arguments.json_path, arguments, result);

        std::cout << (result.passed ? "PASS" : "FAIL")
                  << " | defects=" << result.defects.size()
                  << " | time_ms=" << std::fixed << std::setprecision(2)
                  << result.processing_time_ms
                  << " | classify_ms=" << result.classification_time_ms
                  << " | alignment="
                  << (result.alignment_succeeded ? "ok" : "fallback") << '\n';
        return result.passed ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}

#include <chrono>
