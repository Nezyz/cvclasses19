/* FAST + BRIEF matching against a reference frame.
 * @file
 * @date 2018-11-25
 * @author Anonymous
 */

#include <cvlib.hpp>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <climits>

#include "utils.hpp"

namespace
{
const auto window = "FAST + BRIEF";
const auto ratio_slider = "Ratio (+%)";
const auto distance_slider = "Max SSD";
constexpr int initial_gap = 20;
constexpr int percent = 100;
constexpr int initial_ssd = 64;
constexpr int target_points = 800;
constexpr int visible_matches = 40;
constexpr int max_view_width = 1280;
constexpr int min_view_width = 1024;
constexpr int escape_key = 27;
constexpr int frame_delay_ms = 15;
const cv::Scalar background(41, 30, 21);
const cv::Scalar text_color(246, 242, 235);
const cv::Scalar accent(178, 235, 70);

struct frame_features
{
    cv::Mat image;
    std::vector<cv::KeyPoint> points;
    cv::Mat descriptors;
};

void extract_features(cvlib::corner_detector_fast& detector, frame_features& frame)
{
    detector.detect(frame.image, frame.points);
    // Поиск попарный, поэтому в видеорежиме оставляем наиболее выраженные углы.
    cv::KeyPointsFilter::retainBest(frame.points, target_points);
    // retainBest сохраняет все точки с одинаковой граничной оценкой.
    if (frame.points.size() > target_points)
        frame.points.resize(target_points);
    detector.compute(frame.image, frame.points, frame.descriptors);
}

std::vector<cv::DMatch> match_frames(const frame_features& current, const frame_features& reference, float ratio, int max_ssd)
{
    if (current.descriptors.empty() || reference.descriptors.rows < 2)
        return {};

    cvlib::descriptor_matcher matcher(ratio);
    std::vector<std::vector<cv::DMatch>> neighbors;
    // OpenCV требует положительный радиус. Для целых SSD радиус 0.5 оставляет только точные совпадения.
    const float radius = max_ssd == 0 ? 0.5f : static_cast<float>(max_ssd);
    matcher.radiusMatch(current.descriptors, reference.descriptors, neighbors, radius, cv::noArray(), true);

    std::vector<cv::DMatch> best;
    best.reserve(neighbors.size());
    for (const auto& row : neighbors)
        best.push_back(row.front());
    return best;
}

cv::Mat draw_pairs(const frame_features& current, const frame_features& reference, std::vector<cv::DMatch> matches)
{
    cv::Mat view;
    if (reference.image.empty())
    {
        cv::Mat live;
        cv::drawKeypoints(current.image, current.points, live, accent);
        cv::Mat empty(live.size(), live.type(), background);
        const auto hint = current.points.size() < 2 ? "Find a textured scene" : "SPACE - capture reference";
        cv::putText(empty, hint, {20, live.rows / 2}, cv::FONT_HERSHEY_SIMPLEX, 0.65, text_color, 1, cv::LINE_AA);
        cv::hconcat(live, empty, view);
        return view;
    }

    if (matches.size() > visible_matches)
    {
        std::partial_sort(matches.begin(), matches.begin() + visible_matches, matches.end());
        matches.resize(visible_matches);
    }
    cv::drawMatches(current.image, current.points, reference.image, reference.points, matches, view, accent, cv::Scalar::all(-1), std::vector<char>(),
                    cv::DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);
    return view;
}

void fit_window(cv::Mat& view)
{
    const int width = std::max(min_view_width, std::min(view.cols, max_view_width));
    if (width == view.cols)
        return;
    const double scale = static_cast<double>(width) / view.cols;
    cv::resize(view, view, cv::Size(), scale, scale, scale < 1 ? cv::INTER_AREA : cv::INTER_LINEAR);
}

void label_right(cv::Mat& view, const std::string& text, int y, const cv::Scalar& color)
{
    constexpr double scale = 0.5;
    const int width = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, scale, 1, nullptr).width;
    cv::putText(view, text, {view.cols - width - 12, y}, cv::FONT_HERSHEY_SIMPLEX, scale, color, 1, cv::LINE_AA);
}

void show_matches(const frame_features& current, const frame_features& reference, utils::fps_counter& fps)
{
    const float ratio = 1.f + static_cast<float>(cv::getTrackbarPos(ratio_slider, window)) / percent;
    const int max_ssd = cv::getTrackbarPos(distance_slider, window);
    const auto matches = match_frames(current, reference, ratio, max_ssd);
    cv::Mat view = draw_pairs(current, reference, matches);
    fit_window(view);
    constexpr int header = 38;
    constexpr int footer = 28;
    cv::copyMakeBorder(view, view, header, footer, 0, 0, cv::BORDER_CONSTANT, background);
    const auto left = "Live   " + std::to_string(current.points.size()) + " points";
    const auto right = "Reference   " + std::to_string(reference.points.size()) + " points";
    const auto status = cv::format("Ratio %.2f    Max SSD %d", ratio, max_ssd);
    auto count = "Matches " + std::to_string(matches.size());
    if (matches.size() > visible_matches)
        count += "   (best " + std::to_string(visible_matches) + " shown)";
    cv::putText(view, left, {12, 25}, cv::FONT_HERSHEY_SIMPLEX, 0.6, accent, 1, cv::LINE_AA);
    cv::putText(view, right, {view.cols / 2 + 12, 25}, cv::FONT_HERSHEY_SIMPLEX, 0.6, text_color, 1, cv::LINE_AA);
    label_right(view, "SPACE - set ref   ESC - exit", 24, text_color);
    cv::putText(view, status, {12, view.rows - 7}, cv::FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv::LINE_AA);
    label_right(view, count, view.rows - 7, accent);
    const auto speed = cv::format("%.1f fps", fps.process_new_frame());
    cv::putText(view, speed, {view.cols / 2 - 40, view.rows - 7}, cv::FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv::LINE_AA);
    cv::imshow(window, view);
}
} // namespace

int demo_feature_matching(int, char*[])
{
    cv::VideoCapture cap(0);
    if (!cap.isOpened())
        return -1;

    auto detector = cvlib::corner_detector_fast::create();
    cv::namedWindow(window, cv::WINDOW_AUTOSIZE);
    cv::createTrackbar(ratio_slider, window, nullptr, percent);
    cv::createTrackbar(distance_slider, window, nullptr, detector->descriptorSize() * CHAR_BIT);
    cv::setTrackbarPos(ratio_slider, window, initial_gap);
    cv::setTrackbarPos(distance_slider, window, initial_ssd);

    utils::fps_counter fps;
    frame_features current, reference;
    while (cap.read(current.image))
    {
        extract_features(*detector, current);
        show_matches(current, reference, fps);
        const int key = cv::waitKey(frame_delay_ms);
        if (key == escape_key)
            break;

        if (key == ' ' && current.points.size() >= 2)
            reference = {current.image.clone(), current.points, current.descriptors.clone()};
    }
    cv::destroyWindow(window);
    return 0;
}
