import cv2
import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from scipy.spatial import KDTree

matplotlib.use('TkAgg')


def ransac(src_points, dst_points, ransac_reproj_threshold=2, max_iters=500, inlier_ratio=0.8):
    """
    Estimate the homography transformation using the RANSAC algorithm, while identifying inlier correspondences.

    :param src_points: numpy.array(float), coordinates of points in the source image
    :param dst_points: numpy.array(float), coordinates of points in the destination image
    :param ransac_reproj_threshold: float, maximum reprojection error allowed to classify a point pair as an inlier
    :param max_iters: int, maximum number of RANSAC iterations
    :param inlier_ratio: float, the desired ratio of inliers to total correspondences

    :return: H: numpy.array(float), the estimated homography matrix using linear least-squares
             mask: numpy.array(uint8), mask indicating the inlier correspondences
    """
    # Checks
    assert len(src_points) == len(dst_points), "Source and destination points must have the same length"
    assert ransac_reproj_threshold >= 0, "RANSAC reprojection threshold must be non-negative"
    assert max_iters >= 0, "Maximum RANSAC iterations must be non-negative"
    assert 0 <= inlier_ratio <= 1, "Inlier ratio must be between 0 and 1 (inclusive)"

    # Convert points to numpy arrays
    src_points = np.asarray(src_points, dtype=np.float32)
    dst_points = np.asarray(dst_points, dtype=np.float32)

    best_H = None
    best_mask = np.zeros(src_points.shape[0], dtype=np.uint8)
    max_inliers = 0

    for _ in range(max_iters):
        # Random sampling of 4 point correspondences
        indices = np.random.choice(src_points.shape[0], 4, replace=False)
        sample_src = src_points[indices]
        sample_dst = dst_points[indices]

        # Compute homography using the sampled points
        H = cv2.getPerspectiveTransform(sample_src, sample_dst)

        # Project all src points using H
        src_homogeneous = np.hstack([src_points, np.ones((src_points.shape[0], 1), dtype=np.float32)])
        projected = np.dot(H, src_homogeneous.T).T
        projected /= projected[:, [2]]
        projected_pts = projected[:, :2]

        # Compute errors and inlier mask
        reprojection_errors = np.linalg.norm(projected_pts - dst_points, axis=1)
        inlier_mask = (reprojection_errors <= ransac_reproj_threshold).astype(np.uint8)
        inliers_count = np.sum(inlier_mask)

        # Update best model if more inliers are found
        if inliers_count > max_inliers:
            max_inliers = inliers_count
            best_H = H
            best_mask = inlier_mask

            # Early stopping if sufficient inliers are found
            if inliers_count >= inlier_ratio * src_points.shape[0]:
                break

    return best_H, best_mask


def final_homography_from_inliers(src_points, dst_points, mask):
    """
    Compute the final homography using a linear least-squares method from the inliers.

    :param src_points: numpy.array(float), coordinates of points in the source image
    :param dst_points: numpy.array(float), coordinates of points in the destination image
    :param mask: numpy.array(uint8), binary mask indicating the inlier correspondences

    :return: H_final: numpy.array(float), refined homography matrix using least squares
    """
    # Extract inliers
    inlier_idx = np.where(mask.ravel() == 1)[0]

    src_inliers = src_points[inlier_idx]
    dst_inliers = dst_points[inlier_idx]
    N = src_inliers.shape[0]

    x, y = src_inliers[:, 0], src_inliers[:, 1]
    xp, yp = dst_inliers[:, 0], dst_inliers[:, 1]

    # Construct matrix A for solving the equation A*h = B
    A = np.zeros((2 * N, 8))
    A[0::2, :3] = np.column_stack([x, y, np.ones(N)])
    A[1::2, 3:6] = np.column_stack([x, y, np.ones(N)])
    A[0::2, 6:] = -np.column_stack([x * xp, y * xp])
    A[1::2, 6:] = -np.column_stack([x * yp, y * yp])

    B = np.column_stack([xp, yp]).ravel()

    # Solve for h using the pseudo-inverse of A
    h = np.linalg.pinv(A).dot(B).flatten()

    H_refined = np.append(h[:8], 1).reshape(3, 3)

    return H_refined


def detect_features(gray_images, img):
    kp = []
    des = []
    img_keypoints = []

    for i in range(len(gray_images)):
        sift = cv2.SIFT.create()

        # Detect keypoints and compute descriptors for each grayscale image
        keypoints, descriptors = sift.detectAndCompute(gray_images[i], None)
        kp.append(keypoints)
        des.append(descriptors)

        img_with_kp = cv2.drawKeypoints(img[i], keypoints, None)
        img_keypoints.append(img_with_kp)

    return kp, des, img_keypoints


def match_keypoints(des1, des2, kp1, kp2):
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)

    # Apply the ratio test to filter out good matches
    good_matches = [[m] for m, n in matches if m.distance < 0.75 * n.distance]

    src_pts = np.float32([kp1[m[0].queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m[0].trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    return src_pts, dst_pts, good_matches


def match_features(img, kp, des, implementation_choice=False):
    bf = cv2.BFMatcher()
    good_matches = []
    image_inliers = []

    for i in range(len(img) - 1):
        kp1, des1 = kp[i], des[i]
        kp2, des2 = kp[i + 1], des[i + 1]

        if des1 is not None and des2 is not None:
            matches = bf.knnMatch(des1, des2, k=2)

            good = [m for m, n in matches if m.distance < 0.75 * n.distance]

            # Draw good matches
            img_matches = np.empty(
                (max(img[i].shape[0], img[i + 1].shape[0]), img[i].shape[1] + img[i + 1].shape[1], 3), dtype=np.uint8)
            cv2.drawMatches(img[i], kp1, img[i + 1], kp2, good, img_matches, flags=2)
            good_matches.append(img_matches)

            # Extract matched keypoints
            src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

            if implementation_choice:
                H, mask = ransac(src_pts.squeeze(), dst_pts.squeeze(), 1, 1000)
            else:
                H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC)

            mask = mask.ravel().tolist()
            inliers = [g for g, m in zip(good, mask) if m]

            img_inliers = np.empty(
                (max(img[i].shape[0], img[i + 1].shape[0]), img[i].shape[1] + img[i + 1].shape[1], 3), dtype=np.uint8)
            cv2.drawMatches(img[i], kp1, img[i + 1], kp2, inliers, img_inliers, flags=2)
            image_inliers.append(img_inliers)

    return good_matches, image_inliers


def compute_homography(src_pts, dst_pts, implementation_choice=False):

    # Calculate homography accordingly to the implementation choice

    if implementation_choice:
        H, mask = ransac(src_pts.squeeze(), dst_pts.squeeze(), 1, 1000)
        H = final_homography_from_inliers(src_pts.squeeze(), dst_pts.squeeze(), mask)
    else:
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC)

    return H, mask


def stitch_images(images, implementation_choice=False):

    # Initialize the panorama with the first image
    panorama = images[0]

    for i in range(len(images) - 1):
        img1, img2 = panorama, images[i + 1]
        gray1, gray2 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

        kp1, des1, _ = detect_features([gray1], [img1])
        kp2, des2, _ = detect_features([gray2], [img2])

        # Match keypoints between the two images
        src_pts, dst_pts, _ = match_keypoints(des1[0], des2[0], kp1[0], kp2[0])
        H, _ = compute_homography(src_pts, dst_pts, implementation_choice)

        # Define dimensions for the panorama
        panorama_height = max(img1.shape[0], img2.shape[0])
        panorama_width = img1.shape[1] + img2.shape[1]

        # Create an empty canvas
        panorama2 = np.zeros((panorama_height, panorama_width, 3), dtype=np.uint8)
        panorama2[0:img1.shape[0], 0:img1.shape[1]] = img1

        warped_img = cv2.warpPerspective(img2, H, (panorama_width, panorama_height), flags=cv2.WARP_INVERSE_MAP)

        temp_panorama = np.round(0.5 * panorama2 + 0.5 * warped_img).astype(np.uint8)
        temp_panorama[warped_img == [0, 0, 0]] = panorama2[warped_img == [0, 0, 0]]
        temp_panorama[panorama2 == [0, 0, 0]] = warped_img[panorama2 == [0, 0, 0]]

        panorama = temp_panorama.copy()

    return panorama


def main():
    img = []
    gray_images = []
    image_inliers = []

    img.append(cv2.imread('data/panoramas/pano_1.jpg'))
    img.append(cv2.imread('data/panoramas/pano_2.jpg'))
    img.append(cv2.imread('data/panoramas/pano_3.jpg'))
    img.append(cv2.imread('data/panoramas/pano_4.jpg'))
    img.append(cv2.imread('data/panoramas/pano_5.jpg'))

    i = 1
    for image in img:
        plt.subplot(1, 5, i)
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.title("Image " + str(i))
        plt.axis('off')
        i += 1

    plt.figure()

    # Convert images into grayscale
    for g_img in img:
        gray_image = g_img.copy()
        gray_images.append(cv2.cvtColor(gray_image, cv2.COLOR_BGR2GRAY))

    # Plot grayscale images 1 x 5
    i = 1
    for gray_image in gray_images:
        plt.subplot(1, 5, i)  # Adjust this depending on how many images you have
        plt.imshow(gray_image, cmap='gray')  # Add cmap='gray' for grayscale display
        plt.title("Grayscale Image " + str(i))
        plt.axis('off')
        i += 1
    plt.figure()

    # Plot images with features
    kp, des, img_keypoints = detect_features(gray_images, img)

    for i, img_kp in enumerate(img_keypoints, start=1):
        plt.subplot(1, 5, i)
        plt.imshow(cv2.cvtColor(img_kp, cv2.COLOR_BGR2RGB))
        plt.title(f"Image {i}")
        plt.axis('off')
    plt.figure()

    # Plot images with good correspondences
    for i in range(len(img) - 1):
        src_pts, dst_pts, good_matches = match_keypoints(des[i], des[i + 1], kp[i], kp[i + 1])

        if len(good_matches) > 0:
            img_matches = cv2.drawMatchesKnn(
                img[i], kp[i], img[i + 1], kp[i + 1],
                good_matches, None,
                flags=2
            )
            image_inliers.append(img_matches)

    for i, img_inl in enumerate(image_inliers[:6], start=1):
        plt.subplot(2, 2, i)
        plt.imshow(cv2.cvtColor(img_inl, cv2.COLOR_BGR2RGB))
        plt.title(f"Correspondences {i}")
        plt.axis('off')
    plt.figure()


    # Plot images with custom implementation
    good_matches, image_inliers = match_features(img, kp, des, True)
    for i, inlier_img in enumerate(image_inliers, start=1):
        plt.subplot(2, 2, i)
        plt.imshow(cv2.cvtColor(inlier_img, cv2.COLOR_BGR2RGB))
        plt.title(f"Custom {i}")
        plt.axis('off')
    plt.figure()

    # Plot images with OpenCV implementation
    good_matches, image_inliers = match_features(img, kp, des, False)
    for i, inlier_img in enumerate(image_inliers, start=1):
        plt.subplot(2, 2, i)
        plt.imshow(cv2.cvtColor(inlier_img, cv2.COLOR_BGR2RGB))
        plt.title(f"OpenCV {i}")
        plt.axis('off')
    plt.figure()

    # Panorama Stitch with custom and OpenCV implementation
    panorama_custom = stitch_images(img, implementation_choice=True)
    panorama_opencv = stitch_images(img, implementation_choice=False)

    plt.subplot(2, 1, 1)
    plt.imshow(cv2.cvtColor(panorama_custom, cv2.COLOR_BGR2RGB))
    plt.title(f"Custom")
    plt.axis('off')

    plt.subplot(2, 1, 2)
    plt.imshow(cv2.cvtColor(panorama_opencv, cv2.COLOR_BGR2RGB))
    plt.title(f"OpenCV")
    plt.axis('off')

    plt.show()


if __name__ == "__main__":
    main()
