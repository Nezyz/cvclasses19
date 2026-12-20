/* Tests for matching packed binary descriptors. */

#include <catch2/catch.hpp>

#include "cvlib.hpp"

namespace
{
using matches_by_query = std::vector<std::vector<cv::DMatch>>;

cv::Mat descriptors(std::initializer_list<uchar> bytes)
{
    // Один байт на точку позволяет проверить расстояния вручную.
    return cv::Mat(std::vector<uchar>(bytes), true);
}
} // namespace

TEST_CASE("BRIEF matches use bitwise SSD and preserve indices", "[descriptor_matcher]")
{
    const auto query = descriptors({0, 255});
    const auto train = descriptors({255, 128, 15, 3});
    cvlib::descriptor_matcher matcher;
    std::vector<cv::DMatch> matches;
    matcher.match(query, train, matches);

    REQUIRE(matches.size() == 2);
    REQUIRE(matches[0].queryIdx == 0);
    REQUIRE(matches[0].trainIdx == 1);
    REQUIRE(matches[0].distance == 1.f);
    REQUIRE(matches[1].queryIdx == 1);
    REQUIRE(matches[1].trainIdx == 0);
    REQUIRE(matches[1].distance == 0.f);
}

TEST_CASE("SSD ratio rejects ambiguous matches", "[descriptor_matcher]")
{
    cvlib::descriptor_matcher matcher;
    std::vector<cv::DMatch> matches;
    const auto query = descriptors({0});

    SECTION("equal distances")
    {
        matcher.match(query, descriptors({1, 2, 255}), matches);
    }
    SECTION("two exact matches")
    {
        matcher.match(query, descriptors({0, 0, 255}), matches);
    }
    SECTION("no second candidate")
    {
        matcher.match(query, descriptors({0}), matches);
    }
    SECTION("ratio exactly on the boundary")
    {
        const auto train = descriptors({1, 3, 255});
        matcher.match(query, train, matches);
        REQUIRE(matches.size() == 1);
        matcher.set_ratio(2.f);
        matcher.match(query, train, matches);
    }
    REQUIRE(matches.empty());
}

TEST_CASE("K nearest matches are sorted and limited", "[descriptor_matcher]")
{
    cvlib::descriptor_matcher matcher;
    matches_by_query matches;
    const auto query = descriptors({0});
    const auto train = descriptors({255, 1, 15, 3});
    matcher.knnMatch(query, train, matches, 3);
    REQUIRE(matches.size() == 1);
    REQUIRE(matches[0].size() == 3);
    REQUIRE(matches[0][0].trainIdx == 1);
    REQUIRE(matches[0][1].trainIdx == 3);
    REQUIRE(matches[0][2].trainIdx == 2);
    matcher.knnMatch(query, train, matches, 10);
    REQUIRE(matches[0].size() == 4);
    REQUIRE(matches[0].back().distance == 8.f);
}

TEST_CASE("Radius includes the exact threshold and uses the original runner-up", "[descriptor_matcher]")
{
    cvlib::descriptor_matcher matcher;
    const auto query = descriptors({0});
    const auto train = descriptors({15, 3, 255});
    matches_by_query matches;
    matcher.radiusMatch(query, train, matches, 4.f);
    REQUIRE(matches.size() == 1);
    REQUIRE(matches[0].size() == 2);
    REQUIRE(matches[0][0].distance == 2.f);
    REQUIRE(matches[0][1].distance == 4.f);

    matcher.radiusMatch(query, train, matches, 2.f);
    REQUIRE(matches[0].size() == 1);
    matcher.radiusMatch(query, train, matches, 1.f);
    REQUIRE(matches[0].empty());

    // У второго кандидата расстояние 4. Хотя он вне радиуса 2, он должен участвовать в проверке отношения.
    matcher.set_ratio(2.f);
    matcher.radiusMatch(query, train, matches, 2.f);
    REQUIRE(matches[0].empty());
}

TEST_CASE("Matching respects masks and compact results", "[descriptor_matcher]")
{
    cvlib::descriptor_matcher matcher;
    const auto query = descriptors({0, 0});
    const auto train = descriptors({1, 3, 15});
    cv::Mat mask = cv::Mat::zeros(query.rows, train.rows, CV_8UC1);
    mask.row(1).colRange(1, 3).setTo(255);
    matches_by_query matches;
    matcher.knnMatch(query, train, matches, 1, mask);
    REQUIRE(matches.size() == 2);
    REQUIRE(matches[0].empty());
    REQUIRE(matches[1].size() == 1);
    REQUIRE(matches[1][0].trainIdx == 1);

    matcher.radiusMatch(query, train, matches, 3.f, mask, true);
    REQUIRE(matches.size() == 1);
    REQUIRE(matches[0].size() == 1);
    REQUIRE(matches[0][0].queryIdx == 1);
    REQUIRE(matches[0][0].distance == 2.f);
}

TEST_CASE("Ratio uses candidates from all reference images", "[descriptor_matcher]")
{
    cvlib::descriptor_matcher matcher;
    matcher.add(std::vector<cv::Mat>{descriptors({3, 255}), descriptors({15, 1})});
    std::vector<cv::DMatch> matches;
    const auto query = descriptors({0});
    matcher.match(query, matches);
    REQUIRE(matches.size() == 1);
    REQUIRE(matches[0].imgIdx == 1);
    REQUIRE(matches[0].trainIdx == 1);
    matcher.set_ratio(2.f);
    matcher.match(query, matches);
    REQUIRE(matches.empty());
}

TEST_CASE("Mask and query indices survive multiple blocks", "[descriptor_matcher]")
{
    constexpr int last_query = 130;
    const cv::Mat query = cv::Mat::zeros(last_query + 1, 1, CV_8UC1);
    const auto train = descriptors({1, 3, 15});
    cv::Mat mask = cv::Mat::zeros(query.rows, train.rows, CV_8UC1);
    mask.row(last_query).setTo(255);
    cvlib::descriptor_matcher matcher;
    matches_by_query matches;
    matcher.knnMatch(query, train, matches, 1, mask, true);
    REQUIRE(matches.size() == 1);
    REQUIRE(matches.front().size() == 1);
    REQUIRE(matches.front().front().queryIdx == last_query);
    REQUIRE(matches.front().front().trainIdx == 0);
}

TEST_CASE("Matcher handles missing and incompatible data", "[descriptor_matcher]")
{
    cvlib::descriptor_matcher matcher;
    const auto valid = descriptors({1, 3});
    matches_by_query matches;
    matcher.radiusMatch(valid, valid, matches, 1.f);
    REQUIRE(matches.size() == 2);
    matcher.radiusMatch(cv::Mat(), valid, matches, 1.f);
    REQUIRE(matches.empty());
    matcher.radiusMatch(valid, cv::Mat(), matches, 1.f, cv::noArray(), true);
    REQUIRE(matches.empty());
    const cv::Mat wrong_size = cv::Mat::zeros(2, 3, CV_8UC1);
    REQUIRE_THROWS_AS(matcher.knnMatch(valid, wrong_size, matches, 1), cv::Exception);
    REQUIRE_THROWS_AS(matcher.set_ratio(0.5f), cv::Exception);
}

TEST_CASE("FAST and BRIEF recover a translated square", "[descriptor_matcher]")
{
    cv::Mat reference = cv::Mat::zeros(112, 112, CV_8UC1);
    cv::Mat current = reference.clone();
    const cv::Rect square(30, 30, 42, 42);
    const cv::Point shift(8, -5);
    reference(square).setTo(255);
    current(square + shift).setTo(255);
    const auto detector = cvlib::corner_detector_fast::create();
    std::vector<cv::KeyPoint> ref_points, points;
    cv::Mat ref_descriptors, current_descriptors;
    detector->detectAndCompute(reference, cv::noArray(), ref_points, ref_descriptors);
    detector->detectAndCompute(current, cv::noArray(), points, current_descriptors);
    std::vector<cv::DMatch> matches;
    cvlib::descriptor_matcher().match(current_descriptors, ref_descriptors, matches);

    REQUIRE(matches.size() == 4);
    for (const auto& pair : matches)
    {
        REQUIRE(pair.distance == 0.f);
        REQUIRE(points[pair.queryIdx].pt - ref_points[pair.trainIdx].pt == cv::Point2f(shift));
    }
}
