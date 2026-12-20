/* Descriptor matcher algorithm implementation.
 * @file
 * @date 2018-11-25
 * @author Anonymous
 */

#include "cvlib.hpp"

#include <algorithm>
#include <limits>

namespace
{
using match_list = std::vector<cv::DMatch>;
constexpr int block_rows = 64;
constexpr int all_within_radius = 0;

void add_candidates(const cv::Mat& query, const cv::Mat& train, const cv::Mat& mask, int image, int start, std::vector<match_list>& candidates)
{
    if (train.empty())
        return;

    CV_Assert(train.type() == query.type() && train.cols == query.cols);
    cv::Mat distances;
    cv::batchDistance(query, train, distances, CV_32S, cv::noArray(), cv::NORM_HAMMING);
    for (int row = 0; row < query.rows; ++row)
    {
        const int* distance = distances.ptr<int>(row);
        const uchar* allowed = mask.empty() ? nullptr : mask.ptr(start + row);
        auto& list = candidates[row];
        list.reserve(list.size() + train.rows);
        for (int col = 0; col < train.rows; ++col)
            if (!allowed || allowed[col])
                list.emplace_back(start + row, col, image, static_cast<float>(distance[col]));
    }
}

void select_matches(match_list& list, float ratio, int k, float max_distance)
{
    // Второй сосед нужен даже при k = 1. Сравнение без деления отличает точное совпадение от двух одинаковых.
    if (list.size() < 2)
    {
        list.clear();
        return;
    }
    std::partial_sort(list.begin(), list.begin() + 2, list.end());
    if (list[1].distance <= ratio * list[0].distance || list[0].distance > max_distance)
    {
        list.clear();
        return;
    }

    if (k == all_within_radius)
    {
        list.erase(std::remove_if(list.begin(), list.end(), [max_distance](const cv::DMatch& m) { return m.distance > max_distance; }), list.end());
        std::sort(list.begin(), list.end());
        return;
    }
    const auto count = std::min(list.size(), static_cast<size_t>(k));
    if (count > 2)
        std::partial_sort(list.begin() + 2, list.begin() + count, list.end());
    list.resize(count);
}
} // namespace

namespace cvlib
{
void descriptor_matcher::find_matches(const cv::Mat& query, std::vector<match_list>& matches, int k, float max_distance, cv::InputArrayOfArrays masks,
                                      bool compact) const
{
    CV_Assert(query.type() == CV_8UC1);
    std::vector<cv::Mat> train = trainDescCollection;
    for (const auto& image : utrainDescCollection)
        train.push_back(image.getMat(cv::ACCESS_READ));
    std::vector<cv::Mat> allowed;
    masks.getMatVector(allowed);
    CV_Assert(allowed.empty() || allowed.size() == train.size());

    matches.clear();
    matches.reserve(query.rows);
    // Обрабатываем запросы блоками, чтобы не хранить все пары двух кадров одновременно.
    for (int start = 0; start < query.rows; start += block_rows)
    {
        const cv::Mat block = query.rowRange(start, std::min(start + block_rows, query.rows));
        std::vector<match_list> candidates(block.rows);
        for (int i = 0; i < static_cast<int>(train.size()); ++i)
            add_candidates(block, train[i], allowed.empty() ? cv::Mat() : allowed[i], i, start, candidates);

        for (auto& list : candidates)
        {
            select_matches(list, ratio_, k, max_distance);
            if (!compact || !list.empty())
                matches.emplace_back(list.begin(), list.end());
        }
    }
}

void descriptor_matcher::knnMatchImpl(cv::InputArray queryDescriptors, std::vector<match_list>& matches, int k, cv::InputArrayOfArrays masks,
                                      bool compactResult)
{
    find_matches(queryDescriptors.getMat(), matches, k, std::numeric_limits<float>::max(), masks, compactResult);
}

void descriptor_matcher::radiusMatchImpl(cv::InputArray queryDescriptors, std::vector<match_list>& matches, float maxDistance,
                                         cv::InputArrayOfArrays masks, bool compactResult)
{
    find_matches(queryDescriptors.getMat(), matches, all_within_radius, maxDistance, masks, compactResult);
}
} // namespace cvlib
