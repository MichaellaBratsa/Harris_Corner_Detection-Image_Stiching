import cv2
import numpy as np
import matplotlib.pyplot as plt


def ransac(src_points, dst_points, ransac_reproj_threshold=2, max_iters=500, inlier_ratio=0.8):
    """
    Custom RANSAC implementation for homography estimation

    Args:
        src_points (np.ndarray): Source points
        dst_points (np.ndarray): Destination points
        ransac_reproj_threshold (float): Reprojection error threshold
        max_iters (int): Maximum number of iterations
        inlier_ratio (float): Minimum ratio of inliers to consider

    Returns:
        tuple: Best homography matrix and inlier mask
    """
    assert len(src_points) == len(dst_points), "Source and destination points must have same length"
    assert ransac_reproj_threshold >= 0, "RANSAC reprojection threshold must be non-negative"
    assert max_iters >= 0, "Maximum RANSAC iterations must be non-negative"
    assert 0 <= inlier_ratio <= 1, "Inlier ratio must be between 0 and 1 included"

    src_points = np.float32(src_points)
    dst_points = np.float32(dst_points)
    n_points = len(src_points)

    best_H = None
    best_mask = np.zeros((n_points,), dtype=np.uint8)
    max_inliers = 0

    for _ in range(max_iters):
        # Select 4 random points
        indices = np.random.choice(n_points, 4, replace=False)
        sample_src = src_points[indices]
        sample_dst = dst_points[indices]

        # Compute homography
        try:
            H = cv2.getPerspectiveTransform(sample_src.reshape(-1, 1, 2), sample_dst.reshape(-1, 1, 2))
        except cv2.error:
            continue  # If it fails, continue to next iteration

        # Transform points
        src_transformed = cv2.perspectiveTransform(src_points.reshape(-1, 1, 2), H).reshape(-1, 2)

        # Calculate Euclidean distance
        distances = np.linalg.norm(src_transformed - dst_points, axis=1)

        # Select inliers
        current_mask = (distances <= ransac_reproj_threshold).astype(np.uint8)
        n_current_inliers = np.sum(current_mask)

        # If this homography has more inliers, save it
        if n_current_inliers > max_inliers:
            max_inliers = n_current_inliers
            best_H = H
            best_mask = current_mask

        # Stop early if we reach the required number of inliers
        if n_current_inliers >= inlier_ratio * n_points:
            break

    return best_H, best_mask


def load_images(image_paths):
    """
    Load images from given paths

    Args:
        image_paths (list): List of image file paths

    Returns:
        list: Loaded images
    """
    return [cv2.imread(path) for path in image_paths]


def create_panorama(images):
    """
    Create a panorama from a sequence of images

    Args:
        images (list): List of images to stitch

    Returns:
        np.ndarray: Panorama image
    """
    if not images:
        raise ValueError("No images provided")

    panorama = images[0]

    for i in range(len(images) - 1):
        img1 = panorama
        img2 = images[i + 1]

        # Convert to grayscale
        img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

        # Detect keypoints and compute descriptors
        sift = cv2.SIFT.create()
        kp1, des1 = sift.detectAndCompute(img1_gray, None)
        kp2, des2 = sift.detectAndCompute(img2_gray, None)

        # Match keypoints
        bf = cv2.BFMatcher()
        matches = bf.knnMatch(des1, des2, k=2)

        # Apply ratio test
        good_matches = []
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

        # Extract matched point locations
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        # Estimate homography
        H, mask = ransac(src_pts.squeeze(), dst_pts.squeeze())

        if H is None:
            print(f"Could not find homography for image {i + 1}")
            continue

        # Warp image
        panorama_height = max(img1.shape[0], img2.shape[0])
        panorama_width = img1.shape[1] + img2.shape[1]

        panorama_temp = np.zeros((panorama_height, panorama_width, 3), dtype=np.uint8)
        panorama_temp[0:img1.shape[0], 0:img1.shape[1]] = img1

        warped_img = cv2.warpPerspective(img2, H, (panorama_width, panorama_height))

        # Blend images
        mask_warped = warped_img > 0
        mask_original = panorama_temp > 0
        mask_overlap = mask_warped & mask_original

        panorama_temp[mask_overlap] = (0.5 * panorama_temp[mask_overlap] +
                                       0.5 * warped_img[mask_overlap]).astype(np.uint8)
        panorama_temp[~mask_original] = warped_img[~mask_original]

        panorama = panorama_temp

    return panorama


def main():
    # Update these paths to your actual image paths
    image_paths = [
        'data/panoramas/pano_1.jpg',
        'data/panoramas/pano_2.jpg',
        'data/panoramas/pano_3.jpg',
        'data/panoramas/pano_4.jpg',
        'data/panoramas/pano_5.jpg'
    ]

    try:
        # Load images
        images = load_images(image_paths)

        # Display original images
        plt.figure(figsize=(15, 3))
        for i, image in enumerate(images, 1):
            plt.subplot(1, len(images), i)
            plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            plt.title(f"Image {i}")
            plt.axis('off')
        plt.tight_layout()
        plt.show()

        # Create panorama
        panorama = create_panorama(images)

        # Display panorama
        plt.figure(figsize=(15, 5))
        plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
        plt.title("Panorama")
        plt.axis('off')
        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f"An error occurred: {e}")


if __name__ == "__main__":
    main()