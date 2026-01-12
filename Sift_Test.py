import cv2
import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from scipy.spatial import KDTree

matplotlib.use('TkAgg')

def ransac(src_points, dst_points, ransac_reproj_threshold=2, max_iters=500, inlier_ratio=0.8):
    """
    Estimate the homography transformation using the RANSAC algorithm, while
    identifying inlier correspondences.
    :param src_points: numpy.array(float), coordinates of points in the source image
    :param dst_points: numpy.array(float), coordinates of points in the destination image
    :param ransac_reproj_threshold: float, maximum reprojection error allowed to
    classify a point pair as an inlier
    :param max_iters: int, maximum number of RANSAC iterations
    :param inlier_ratio: float, the desired ratio of inliers to total correspondences
    return:
    H: numpy.array(float), the estimated homography matrix using linear
    least-squares
    mask: numpy.array(uint8), mask indicating the inlier correspondences
    """

    assert len(src_points) == len(dst_points), "Source and destination points must have same length"
    assert ransac_reproj_threshold >= 0, "RANSAC reprojection threshold must be non-negative"
    assert max_iters >= 0, "Maximum RANSAC iterations must be non-negative"
    assert inlier_ratio >= 0 and inlier_ratio <= 1, "Inlier ratio must be between 0 and 1 included"

    num_points = src_points.shape[0]
    best_H = None
    best_inliers = np.zeros(num_points, dtype=np.uint8)
    best_inlier_count = 0

    for _ in range(max_iters):
        # Randomly select 4 point pairs
        indices = np.random.choice(num_points, 4, replace=False)
        selected_src = src_points[indices]
        selected_dst = dst_points[indices]

        # Compute homography using cv2.getPerspectiveTransform
        H = cv2.getPerspectiveTransform(selected_src.astype(np.float32), selected_dst.astype(np.float32))

        # Project all source points using the estimated homography
        projected_points = cv2.perspectiveTransform(src_points.reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2)

        # Compute Euclidean distances
        errors = np.linalg.norm(projected_points - dst_points, axis=1)

        # Identify inliers
        inliers = errors < ransac_reproj_threshold
        inlier_count = np.sum(inliers)

        # Update best model if more inliers found
        if inlier_count > best_inlier_count:
            best_H = H
            best_inliers = inliers.astype(np.uint8)
            best_inlier_count = inlier_count

            # Stop if we reach the desired inlier ratio
            if best_inlier_count / num_points >= inlier_ratio:
                break

    # Compute final homography using inliers
    if best_H is not None:
        final_H, _ = cv2.findHomography(src_points[best_inliers.astype(bool)], dst_points[best_inliers.astype(bool)],
                                        method=0)
        return final_H, best_inliers
    else:
        return None, None


img1=cv2.imread('data/panoramas/pano_4.jpg',cv2.IMREAD_UNCHANGED)
img2=cv2.imread('data/panoramas/pano_5.jpg',cv2.IMREAD_UNCHANGED)

img1_gray =cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
img2_gray =cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

sift=cv2.SIFT.create()

kp1,des1 =sift.detectAndCompute(img1_gray,None)
kp2,des2 =sift.detectAndCompute(img2_gray,None)

img_keypoints1 =np.empty(img1.shape,dtype=np.uint8)
cv2.drawKeypoints(img1,kp1,img_keypoints1)
img_keypoints2 =np.empty(img2.shape,dtype=np.uint8)
cv2.drawKeypoints(img2,kp2,img_keypoints2)


bf = cv2.BFMatcher()
matches = bf.knnMatch(des1, des2, k=2)

good = []
for m, n in matches:
    if m.distance < 0.75 * n.distance:
        good.append([m])

img_matches = np.empty((max(img1.shape[0], img2.shape[0]), img1.shape[1] + img2.shape[1], 3),
                       dtype=np.uint8)
cv2.drawMatchesKnn(img1, kp1, img2, kp2, outImg=img_matches, matches1to2=good, flags=2)


src=np.float32([kp1[g[0].queryIdx].pt for g in good])
dst=np.float32([kp2[g[0].trainIdx].pt for g in good])
H,masked =cv2.findHomography(srcPoints=src,dstPoints=dst,method=cv2.RANSAC, ransacReprojThreshold=2.0,maxIters=500)

img_inliers=np.empty((max(img1.shape[0],img2.shape[0]), img1.shape[1]+ img2.shape[1],3), dtype=np.uint8)
good=np.array(good)
inliers= good[np.where(np.squeeze(masked)==1)[0]]
cv2.drawMatchesKnn(img1,kp1,img2,kp2,outImg=img_inliers,matches1to2=inliers,flags=2)

panorama_height = np.maximum(img1.shape[0], img2.shape[0])
panorama_width = img1.shape[1] + img2.shape[1]
panorama = np.zeros((panorama_height, panorama_width, 3), dtype=np.uint8)
panorama[0:img1.shape[0], 0:img1.shape[1]] = img1
warped_img = cv2.warpPerspective(img2, H, (panorama_width, panorama_height),
                                 flags=cv2.WARP_INVERSE_MAP)
# Blending
temp_panorama = np.round(0.5 * panorama + 0.5 * warped_img).astype(np.uint8)
temp_panorama[warped_img == [0, 0, 0]] = panorama[warped_img == [0, 0, 0]]
temp_panorama[panorama == [0, 0, 0]] = warped_img[panorama == [0, 0, 0]]
panorama = temp_panorama.copy()

plt.subplot(1, 1, 1)
plt.imshow(cv2.cvtColor(warped_img, cv2.COLOR_BGR2RGB))
plt.title("Image")
plt.axis('off')
plt.show()