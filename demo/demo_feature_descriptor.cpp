/* Demo application for Computer Vision Library.
 * @file
 * @date 2018-09-05
 * @author Anonymous
 */

#include <cvlib.hpp>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <numeric>

#include "utils.hpp"

namespace
{
const auto main_wnd = "orig";
const auto demo_wnd = "demo";
const auto histogram_wnd = "BRIEF - SSD";
const cv::Scalar green(0, 255, 0);
const cv::Scalar background(41, 30, 21);
const cv::Scalar ink(246, 242, 235);
const cv::Scalar muted(202, 184, 163);
const cv::Scalar bars(181, 211, 62);
const cv::Rect plot(94, 90, 768, 228);
constexpr int divisions = 4;
constexpr int font = cv::FONT_HERSHEY_SIMPLEX;
constexpr int escape_key = 27;
constexpr int frame_delay_ms = 30;

void draw_axes(cv::Mat& chart, int max_ssd, int64 step)
{
    const int bottom = plot.br().y;
    cv::putText(chart, "Pairs", {plot.x, plot.y - 20}, font, 0.5, muted, 1, cv::LINE_AA);
    for (int i = 0; i <= divisions; ++i)
    {
        const int y = bottom - i * plot.height / divisions;
        cv::line(chart, {plot.x, y}, {plot.br().x, y}, cv::Scalar(83, 68, 54));
        const auto count = std::to_string(i * step);
        const int width = cv::getTextSize(count, font, 0.45, 1, nullptr).width;
        cv::putText(chart, count, {plot.x - width - 10, y + 5}, font, 0.45, muted, 1, cv::LINE_AA);

        const int x = plot.x + i * plot.width / divisions;
        const auto label = std::to_string(i * max_ssd / divisions);
        const int half_width = cv::getTextSize(label, font, 0.5, 1, nullptr).width / 2;
        cv::putText(chart, label, {x - half_width, bottom + 24}, font, 0.5, muted, 1, cv::LINE_AA);
    }
    cv::putText(chart, "SSD (different bits)", {plot.x, bottom + 54}, font, 0.5, muted, 1, cv::LINE_AA);
}

cv::Mat draw_histogram(const cv::Mat& descriptors)
{
    cv::Mat chart(396, 900, CV_8UC3, background);
    cv::putText(chart, "BRIEF   /   Pairwise SSD", {28, 38}, font, 0.74, ink, 2, cv::LINE_AA);
    if (descriptors.rows < 2)
    {
        cv::putText(chart, "Need at least two valid keypoints. Try a more textured scene.", {58, 202}, font, 0.7, muted, 1, cv::LINE_AA);
        return chart;
    }

    const auto bins = cvlib::binary_ssd_histogram(descriptors);
    const int64 pairs = std::accumulate(bins.begin(), bins.end(), int64{0});
    const auto summary = std::to_string(descriptors.rows) + " descriptors     " + std::to_string(pairs) + " pairs";
    const int width = cv::getTextSize(summary, font, 0.55, 1, nullptr).width;
    cv::putText(chart, summary, {chart.cols - width - 28, 36}, font, 0.55, bars, 1, cv::LINE_AA);

    const int max_ssd = static_cast<int>(bins.size()) - 1;
    const int64 step = (*std::max_element(bins.begin(), bins.end()) + divisions - 1) / divisions;
    draw_axes(chart, max_ssd, step);
    for (int d = 0; d <= max_ssd; ++d)
    {
        if (bins[d] == 0)
            continue;
        const int x = plot.x + d * plot.width / max_ssd;
        const int height = std::max(1, cvRound(static_cast<double>(bins[d]) * plot.height / static_cast<double>(step * divisions)));
        cv::rectangle(chart, cv::Rect(x - 1, plot.br().y - height, 2, height), bars, cv::FILLED);
    }
    return chart;
}

void show_corners(const cv::Mat& frame, const std::vector<cv::KeyPoint>& corners, utils::fps_counter& fps)
{
    cv::Mat marked;
    cv::drawKeypoints(frame, corners, marked, cv::Scalar(0, 0, 255));
    cv::rectangle(marked, cv::Rect(0, 0, 222, 56), background, cv::FILLED);
    cv::putText(marked, "corners: " + std::to_string(corners.size()), {10, 24}, font, 0.65, green, 2, cv::LINE_AA);
    cv::putText(marked, "SPACE - SSD histogram", {10, 46}, font, 0.5, ink, 1, cv::LINE_AA);
    cv::rectangle(marked, cv::Rect(marked.cols / 2 - 80, marked.rows - 22, 160, 22), background, cv::FILLED);
    utils::put_fps_text(marked, fps, ink);
    cv::imshow(main_wnd, frame);
    cv::imshow(demo_wnd, marked);
}

void close_windows(bool histogram_shown)
{
    if (histogram_shown && cv::getWindowProperty(histogram_wnd, cv::WND_PROP_VISIBLE) > 0)
        cv::destroyWindow(histogram_wnd);
    cv::destroyWindow(main_wnd);
    cv::destroyWindow(demo_wnd);
}
} // namespace

int demo_feature_descriptor(int, char*[])
{
    cv::VideoCapture cap(0);
    if (!cap.isOpened())
        return -1;

    cv::namedWindow(main_wnd);
    cv::namedWindow(demo_wnd);
    auto detector = cvlib::corner_detector_fast::create();
    utils::fps_counter fps;
    cv::Mat frame, descriptors;
    std::vector<cv::KeyPoint> corners;
    bool histogram_shown = false;
    while (cap.read(frame))
    {
        detector->detect(frame, corners);
        show_corners(frame, corners, fps);
        const int key = cv::waitKey(frame_delay_ms);
        if (key == escape_key)
            break;
        if (key == ' ')
        {
            detector->compute(frame, corners, descriptors);
            cv::imshow(histogram_wnd, draw_histogram(descriptors));
            histogram_shown = true;
        }
    }

    close_windows(histogram_shown);
    return 0;
}
