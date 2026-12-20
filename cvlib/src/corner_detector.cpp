/* FAST corner detection and BRIEF descriptors.
 * @file
 * @date 2018-10-16
 * @author Anonymous
 */

#include "cvlib.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <utility>

namespace
{
const int radius = 3;
const int circle_size = 16;
// на прямой границе по одну сторону лежат только 7 точек окружности, поэтому при 9 граница не считается углом
const int arc_length = 9;
// окружность Брезенхэма радиуса 3 по часовой стрелке, начиная сверху
const cv::Point circle[circle_size] = {{0, -3}, {1, -3}, {2, -2}, {3, -1}, {3, 0},  {3, 1},   {2, 2},   {1, 3},
                                       {0, 3},  {-1, 3}, {-2, 2}, {-3, 1}, {-3, 0}, {-3, -1}, {-2, -2}, {-1, -3}};
const int compass[] = {0, 4, 8, 12};
// любые 9 подряд точек из 16 захватывают хотя бы 2 из 4 точек по сторонам света,
// при изменении arc_length это значение нужно пересчитать
const int min_compass_matches = 2;
const float keypoint_size = 2 * radius + 1;

constexpr int descriptor_bytes = 32;
constexpr int patch_radius = 15;
constexpr int blur_radius = 2;
constexpr int sample_radius = patch_radius - blur_radius;
using brief_pattern = std::array<std::pair<cv::Point, cv::Point>, descriptor_bytes * CHAR_BIT>;

cv::Mat grayscale(cv::InputArray image)
{
    if (image.empty())
        return {};
    CV_Assert(image.depth() == CV_8U);
    cv::Mat gray = image.getMat();
    if (gray.channels() != 1)
        cv::cvtColor(gray, gray, cv::COLOR_BGR2GRAY);
    return gray;
}

void filter_by_mask(std::vector<cv::KeyPoint>& keypoints, cv::InputArray mask, cv::Size image_size)
{
    if (mask.empty())
        return;
    CV_Assert(mask.type() == CV_8UC1 && mask.size() == image_size);
    cv::KeyPointsFilter::runByPixelsMask(keypoints, mask.getMat());
}

brief_pattern make_pattern()
{
    // Один и тот же набор пар нужен для всех точек, кадров и экземпляров детектора.
    constexpr int pattern_seed = 42;
    cv::RNG rng(pattern_seed);
    const auto sample = [&rng]() { return cv::Point{rng.uniform(-sample_radius, sample_radius + 1), rng.uniform(-sample_radius, sample_radius + 1)}; };

    brief_pattern pattern;
    for (auto& pair : pattern)
    {
        pair.first = sample();
        do
        {
            pair.second = sample();
        } while (pair.first == pair.second);
    }
    return pattern;
}

void compute_brief(const cv::Mat& gray, const std::vector<cv::KeyPoint>& keypoints, cv::Mat descriptors)
{
    static const brief_pattern pattern = make_pattern();
    constexpr int kernel_size = 2 * blur_radius + 1;
    cv::Mat smoothed;
    cv::GaussianBlur(gray, smoothed, cv::Size(kernel_size, kernel_size), 0);

    descriptors.setTo(0);
    for (int row = 0; row < descriptors.rows; ++row)
    {
        const cv::Point center = keypoints[row].pt;
        uchar* bytes = descriptors.ptr(row);
        for (size_t bit = 0; bit < pattern.size(); ++bit)
        {
            const auto& pair = pattern[bit];
            if (smoothed.at<uchar>(center + pair.first) < smoothed.at<uchar>(center + pair.second))
                bytes[bit / CHAR_BIT] |= static_cast<uchar>(1u << (bit % CHAR_BIT));
        }
    }
}

/// \brief Оценка угла для дуги ярче (sign = 1) или темнее (sign = -1) центра:
///        сумма превышений порога по точкам окружности или 0, если 9 подряд точек не набралось
int arc_score(const uchar* center, const int* offsets, int threshold, int sign)
{
    int compass_matches = 0;
    for (const int i : compass)
        compass_matches += sign * (center[offsets[i]] - *center) > threshold;
    if (compass_matches < min_compass_matches)
        return 0;

    int run = 0;
    int score = 0;
    bool is_corner = false;
    // проход длиннее окружности на arc_length - 1, чтобы найти дугу, проходящую через начало
    for (int i = 0; i < circle_size + arc_length - 1; ++i)
    {
        const int excess = sign * (center[offsets[i % circle_size]] - *center) - threshold;
        run = excess > 0 ? run + 1 : 0;
        is_corner |= run >= arc_length;
        if (i < circle_size && excess > 0)
            score += excess;
    }
    return is_corner ? score : 0;
}

cv::Mat corner_scores(const cv::Mat& gray, int threshold)
{
    // смещения точек окружности в памяти считаются один раз, дальше пиксель читается как center[offset]
    int offsets[circle_size];
    for (int i = 0; i < circle_size; ++i)
        offsets[i] = circle[i].y * static_cast<int>(gray.step) + circle[i].x;

    cv::Mat scores = cv::Mat::zeros(gray.size(), CV_32FC1);
    for (int y = radius; y < gray.rows - radius; ++y)
    {
        const uchar* row = gray.ptr(y);
        auto* score_row = scores.ptr<float>(y);
        for (int x = radius; x < gray.cols - radius; ++x)
            score_row[x] = static_cast<float>(std::max(arc_score(row + x, offsets, threshold, 1), arc_score(row + x, offsets, threshold, -1)));
    }
    return scores;
}
} // namespace

namespace cvlib
{
// static
cv::Ptr<corner_detector_fast> corner_detector_fast::create()
{
    return cv::makePtr<corner_detector_fast>();
}

void corner_detector_fast::detect(cv::InputArray image, CV_OUT std::vector<cv::KeyPoint>& keypoints, cv::InputArray mask)
{
    keypoints.clear();
    if (image.empty())
        return;
    const cv::Mat gray = grayscale(image);

    // подавление немаксимумов: остаются точки, у которых оценка максимальна в окрестности 3x3
    const cv::Mat scores = corner_scores(gray, threshold_);
    cv::Mat local_max;
    cv::dilate(scores, local_max, cv::Mat());

    std::vector<cv::Point> corners;
    cv::findNonZero((scores > 0) & (scores == local_max), corners);
    for (const auto& corner : corners)
        keypoints.emplace_back(corner, keypoint_size, -1.f, scores.at<float>(corner));

    filter_by_mask(keypoints, mask, gray.size());
}

int corner_detector_fast::descriptorSize() const
{
    return descriptor_bytes;
}

void corner_detector_fast::compute(cv::InputArray image, std::vector<cv::KeyPoint>& keypoints, cv::OutputArray descriptors)
{
    detectAndCompute(image, cv::noArray(), keypoints, descriptors, true);
}

void corner_detector_fast::detectAndCompute(cv::InputArray image, cv::InputArray mask, std::vector<cv::KeyPoint>& keypoints,
                                            cv::OutputArray descriptors, bool useProvidedKeypoints)
{
    const cv::Mat gray = grayscale(image);
    if (!useProvidedKeypoints)
        detect(gray, keypoints, mask);
    if (!descriptors.needed())
        return;

    cv::KeyPointsFilter::runByImageBorder(keypoints, gray.size(), patch_radius);
    if (useProvidedKeypoints)
        filter_by_mask(keypoints, mask, gray.size());
    if (keypoints.empty())
    {
        descriptors.release();
        return;
    }

    descriptors.create(static_cast<int>(keypoints.size()), descriptorSize(), descriptorType());
    compute_brief(gray, keypoints, descriptors.getMat());
}

std::vector<int64> binary_ssd_histogram(const cv::Mat& descriptors)
{
    CV_Assert(descriptors.type() == CV_8UC1);
    std::vector<int64> bins(descriptors.cols * CHAR_BIT + 1);
    // Для битов (a - b)^2 равно a XOR b. Считаем расстояния блоками без полной матрицы N x N.
    constexpr int block_size = 64;
    cv::Mat distances;
    for (int start = 0; start < descriptors.rows - 1; start += block_size)
    {
        const int end = std::min(start + block_size, descriptors.rows - 1);
        cv::batchDistance(descriptors.rowRange(start, end), descriptors.rowRange(start, descriptors.rows), distances, CV_32S, cv::noArray(),
                          cv::NORM_HAMMING);
        for (int i = 0; i < distances.rows; ++i)
        {
            const int* row = distances.ptr<int>(i);
            for (int j = i + 1; j < distances.cols; ++j)
                ++bins[row[j]];
        }
    }
    return bins;
}
} // namespace cvlib
