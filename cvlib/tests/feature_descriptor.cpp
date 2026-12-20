/* Tests for the FAST + BRIEF descriptor and pairwise SSD. */

#include <catch2/catch.hpp>

#include "cvlib.hpp"

#include <numeric>

namespace
{
const int patch_radius = 15;
const int descriptor_bytes = 32;
const int descriptor_bits = 256;
const cv::Size image_size(96, 96);
const cv::KeyPoint center(48.f, 48.f, 7.f);

cv::Mat square_image()
{
    cv::Mat image = cv::Mat::zeros(image_size, CV_8UC1);
    image(cv::Rect(24, 24, 48, 48)).setTo(255);
    return image;
}

cv::Mat describe(const cv::Mat& image, std::vector<cv::KeyPoint> points)
{
    cv::Mat descriptors;
    cvlib::corner_detector_fast::create()->compute(image, points, descriptors);
    return descriptors;
}
} // namespace

TEST_CASE("BRIEF format and equal intensities", "[feature_descriptor]")
{
    auto detector = cvlib::corner_detector_fast::create();
    const cv::Mat flat(image_size, CV_8UC1, cv::Scalar(100));
    const auto descriptors = describe(flat, {center, center});

    REQUIRE(detector->descriptorSize() == descriptor_bytes);
    REQUIRE(detector->descriptorType() == CV_8U);
    REQUIRE(detector->defaultNorm() == cv::NORM_HAMMING);
    REQUIRE(descriptors.rows == 2);
    REQUIRE(descriptors.cols == descriptor_bytes);
    REQUIRE(descriptors.type() == CV_8UC1);
    REQUIRE(cv::countNonZero(descriptors) == 0);
}

TEST_CASE("BRIEF compares local intensities", "[feature_descriptor]")
{
    cv::Mat ramp(image_size, CV_8UC1);
    for (int x = 0; x < ramp.cols; ++x)
        ramp.col(x).setTo(x);

    const auto original = describe(ramp, {center});
    const auto shifted = describe(ramp + 60, {center});
    const auto reversed = describe(255 - ramp, {center});
    REQUIRE(original.rows == 1);
    REQUIRE(cv::norm(original, shifted, cv::NORM_HAMMING) == 0);
    // При смене направления градиента обращаются все биты, кроме пар с одинаковой координатой x.
    REQUIRE(cv::norm(original, reversed, cv::NORM_HAMMING) > descriptor_bits * 3 / 4);
}

TEST_CASE("BRIEF follows the patch across frames", "[feature_descriptor]")
{
    const auto image = square_image();
    const cv::KeyPoint corner(24.f, 24.f, 7.f);
    const auto reference = describe(image, {corner});
    cv::Mat moved;
    const cv::Point offset(9, 6);
    cv::copyMakeBorder(image, moved, offset.y, 0, offset.x, 0, cv::BORDER_CONSTANT);
    cv::cvtColor(moved, moved, cv::COLOR_GRAY2BGR);
    const auto translated = describe(moved, {cv::KeyPoint(corner.pt + cv::Point2f(offset), corner.size)});

    REQUIRE(cv::countNonZero(reference) > 0);
    REQUIRE(cv::norm(reference, translated, cv::NORM_HAMMING) == 0);
    REQUIRE(cv::norm(reference, describe(image, {center}), cv::NORM_HAMMING) > 0);
}

TEST_CASE("BRIEF border and row correspondence", "[feature_descriptor]")
{
    const auto image = square_image();
    const cv::KeyPoint first(24.f, 24.f, 7.f);
    const cv::KeyPoint last(71.f, 71.f, 7.f);
    const cv::KeyPoint edge(0.f, 0.f, 7.f);
    std::vector<cv::KeyPoint> points{edge, last, edge, first};
    cv::Mat descriptors;
    cvlib::corner_detector_fast::create()->compute(image, points, descriptors);

    REQUIRE(points.size() == 2);
    REQUIRE(points[0].pt == last.pt);
    REQUIRE(points[1].pt == first.pt);
    REQUIRE(descriptors.rows == 2);
    REQUIRE(cv::norm(descriptors.row(0), describe(image, {last}), cv::NORM_HAMMING) == 0);
    REQUIRE(cv::norm(descriptors.row(1), describe(image, {first}), cv::NORM_HAMMING) == 0);
    REQUIRE(cv::norm(descriptors.row(0), descriptors.row(1), cv::NORM_HAMMING) > 0);

    const cv::Mat patch = image(cv::Rect(0, 0, 2 * patch_radius + 1, 2 * patch_radius + 1));
    REQUIRE(describe(patch, {cv::KeyPoint(patch_radius, patch_radius, 7.f)}).rows == 1);
}

TEST_CASE("BRIEF clears stale output", "[feature_descriptor]")
{
    auto detector = cvlib::corner_detector_fast::create();
    cv::Mat descriptors = cv::Mat::ones(1, descriptor_bytes, CV_8UC1);
    std::vector<cv::KeyPoint> points{center};
    SECTION("empty frame")
    {
        detector->detectAndCompute(cv::Mat(0, 0, CV_8UC3), cv::noArray(), points, descriptors);
    }
    SECTION("no supplied points")
    {
        points.clear();
        detector->compute(square_image(), points, descriptors);
    }
    SECTION("image smaller than a patch")
    {
        points = {cv::KeyPoint(10.f, 10.f, 7.f)};
        detector->compute(cv::Mat::zeros(20, 20, CV_8UC1), points, descriptors);
    }
    REQUIRE(points.empty());
    REQUIRE(descriptors.empty());
}

TEST_CASE("FAST and BRIEF respect the mask and supplied keypoints", "[feature_descriptor]")
{
    auto detector = cvlib::corner_detector_fast::create();
    const auto image = square_image();
    cv::Mat mask = cv::Mat::zeros(image_size, CV_8UC1);
    mask.colRange(0, image.cols / 2).setTo(255);
    std::vector<cv::KeyPoint> points;
    cv::Mat descriptors;

    detector->detectAndCompute(image, mask, points, descriptors);
    REQUIRE(points.size() == 2);
    REQUIRE(descriptors.rows == 2);
    REQUIRE(points[0].pt.x == 24.f);
    REQUIRE(points[1].pt.x == 24.f);
    REQUIRE(cv::norm(descriptors, describe(image, points), cv::NORM_HAMMING) == 0);

    // Точка внутри квадрата не является углом. Повторный поиск FAST потерял бы её.
    const cv::KeyPoint supplied(40.f, 40.f, 7.f);
    points = {supplied, center};
    detector->detectAndCompute(image, mask, points, descriptors, true);
    REQUIRE(points.size() == 1);
    REQUIRE(points.front().pt == supplied.pt);
    REQUIRE(descriptors.rows == 1);
    REQUIRE(cv::countNonZero(descriptors) == 0);

    detector->detectAndCompute(image, cv::noArray(), points, cv::noArray());
    REQUIRE(points.size() == 4);
}

TEST_CASE("FAST and BRIEF reject invalid masks", "[feature_descriptor]")
{
    auto detector = cvlib::corner_detector_fast::create();
    const auto image = square_image();
    const cv::Mat small_mask = cv::Mat::ones(10, 10, CV_8UC1);
    const cv::Mat color_mask = cv::Mat::ones(image_size, CV_8UC3);
    cv::Mat descriptors;
    std::vector<cv::KeyPoint> points{center};
    REQUIRE_THROWS_AS(detector->detectAndCompute(image, small_mask, points, descriptors, true), cv::Exception);
    REQUIRE_THROWS_AS(detector->detectAndCompute(image, color_mask, points, descriptors), cv::Exception);
}

TEST_CASE("Binary SSD counts each unordered pair once", "[feature_descriptor]")
{
    const std::vector<uchar> values{0, 0, 1, 255};
    const cv::Mat descriptors(values);
    const std::vector<int64> expected{1, 2, 0, 0, 0, 0, 0, 1, 2};
    REQUIRE(cvlib::binary_ssd_histogram(descriptors) == expected);
    const auto one = cvlib::binary_ssd_histogram(descriptors.row(0));
    REQUIRE(std::accumulate(one.begin(), one.end(), int64{0}) == 0);
}

TEST_CASE("Binary SSD includes pairs across blocks", "[feature_descriptor]")
{
    const int zeros = 70;
    const int ones = 65;
    cv::Mat descriptors = cv::Mat::zeros(zeros + ones, descriptor_bytes, CV_8UC1);
    descriptors.rowRange(zeros, descriptors.rows).setTo(255);
    const auto histogram = cvlib::binary_ssd_histogram(descriptors);
    REQUIRE(histogram.size() == descriptor_bits + 1);
    REQUIRE(histogram.front() == zeros * (zeros - 1) / 2 + ones * (ones - 1) / 2);
    REQUIRE(histogram.back() == zeros * ones);
    REQUIRE(std::accumulate(histogram.begin(), histogram.end(), int64{0}) == descriptors.rows * (descriptors.rows - 1) / 2);
}
