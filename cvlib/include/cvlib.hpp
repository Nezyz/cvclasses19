/* Computer Vision Functions.
 * @file
 * @date 2018-09-05
 * @author Anonymous
 */

#ifndef __CVLIB_HPP__
#define __CVLIB_HPP__

#include <opencv2/opencv.hpp>

namespace cvlib
{
/// \brief Split and merge algorithm for image segmentation
/// \param image, in - input image
/// \param stddev, in - threshold to treat regions as homogeneous
/// \return segmented image
cv::Mat split_and_merge(const cv::Mat& image, double stddev);

/// \brief Segment texuture on passed image according to sample in ROI
/// \param image, in - input image
/// \param roi, in - region with sample texture on passed image
/// \param eps, in - threshold parameter for texture's descriptor distance
/// \return binary mask with selected texture
cv::Mat select_texture(const cv::Mat& image, const cv::Rect& roi, double eps);

/// \brief Motion Segmentation algorithm
class motion_segmentation : public cv::BackgroundSubtractor
{
    public:
    /// \brief ctor
    motion_segmentation();

    /// \see cv::BackgroundSubtractor::apply
    void apply(cv::InputArray image, cv::OutputArray fgmask, double learningRate = -1) override;

    /// \see cv::BackgroundSubtractor::BackgroundSubtractor
    void getBackgroundImage(cv::OutputArray backgroundImage) const override
    {
        backgroundImage.assign(bg_model_);
    }

    private:
    cv::Mat bg_model_;
};

/// \brief FAST corner detection with 256-bit BRIEF descriptors
class corner_detector_fast : public cv::Feature2D
{
    public:
    /// \brief Fabrique method for creating FAST detector
    static cv::Ptr<corner_detector_fast> create();

    /// \see Feature2d::detect
    virtual void detect(cv::InputArray image, CV_OUT std::vector<cv::KeyPoint>& keypoints, cv::InputArray mask = cv::noArray()) override;

    /// \brief Compute one packed BRIEF row per keypoint with a full 31x31 patch.
    /// Keypoints too close to the image border are removed in place.
    virtual void compute(cv::InputArray image, std::vector<cv::KeyPoint>& keypoints, cv::OutputArray descriptors) override;

    /// \see Feature2d::detectAndCompute
    virtual void detectAndCompute(cv::InputArray image, cv::InputArray mask, std::vector<cv::KeyPoint>& keypoints, cv::OutputArray descriptors,
                                  bool useProvidedKeypoints = false) override;

    int descriptorSize() const override;

    int descriptorType() const override
    {
        return CV_8U;
    }

    int defaultNorm() const override
    {
        return cv::NORM_HAMMING;
    }

    /// \see Feature2d::getDefaultName
    virtual cv::String getDefaultName() const override
    {
        return "FAST_Binary";
    }

    /// \brief setup minimal intensity difference between the center and the circle pixels
    void set_threshold(int threshold)
    {
        threshold_ = threshold;
    }

    private:
    int threshold_ = 20;
};

/// \brief Count unordered pairs of packed binary descriptors by their bitwise SSD.
/// \return Bin d contains the number of distinct row pairs differing in d bits.
std::vector<int64> binary_ssd_histogram(const cv::Mat& descriptors);

/// \brief Match packed binary descriptors using bitwise SSD (Hamming distance).
/// A query is accepted only if the second nearest distance exceeds ratio times the nearest.
/// The two candidates are compared before applying k or maxDistance.
class descriptor_matcher : public cv::DescriptorMatcher
{
    public:
    explicit descriptor_matcher(float ratio = 1.5f)
    {
        set_ratio(ratio);
    }

    /// \brief Set the minimum separation factor between the two closest descriptors.
    void set_ratio(float r)
    {
        CV_Assert(r >= 1.f);
        ratio_ = r;
    }

    bool isMaskSupported() const override
    {
        return true;
    }

    protected:
    /// \see cv::DescriptorMatcher::knnMatchImpl
    virtual void knnMatchImpl(cv::InputArray queryDescriptors, std::vector<std::vector<cv::DMatch>>& matches, int k,
                              cv::InputArrayOfArrays masks = cv::noArray(), bool compactResult = false) override;

    /// \see cv::DescriptorMatcher::radiusMatchImpl
    virtual void radiusMatchImpl(cv::InputArray queryDescriptors, std::vector<std::vector<cv::DMatch>>& matches, float maxDistance,
                                 cv::InputArrayOfArrays masks = cv::noArray(), bool compactResult = false) override;

    /// \see cv::DescriptorMatcher::clone
    virtual cv::Ptr<cv::DescriptorMatcher> clone(bool emptyTrainData = false) const override
    {
        cv::Ptr<cv::DescriptorMatcher> copy = new descriptor_matcher(*this);
        if (emptyTrainData)
        {
            copy->clear();
        }
        return copy;
    }

    private:
    void find_matches(const cv::Mat& query, std::vector<std::vector<cv::DMatch>>& matches, int k, float max_distance, cv::InputArrayOfArrays masks,
                      bool compact) const;

    float ratio_;
};

/// \brief Stitcher for merging images into big one
class Stitcher
{
    /// \todo design and implement
};
} // namespace cvlib

#endif // __CVLIB_HPP__
