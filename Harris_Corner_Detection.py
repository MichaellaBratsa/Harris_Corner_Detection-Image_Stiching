import cv2
import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from scipy.spatial import KDTree

matplotlib.use('TkAgg')


def structure_matrix_calculation(matrix, block_size, k, r):
    result = 0

    for i in range(k, k + block_size):
        for j in range(r, r + block_size):
            result += matrix[i][j]

    return result


def detect_corners(input_image, max_corners=0, quality_level=0.01, min_distance=10, block_size=5, k=0.05):
    """
 Detect corners using Harris Corner Detector
 :param input_image: numpy.array(uint8 or float), input 8-bit or floating-point 32-bit, single-channel
 image
 :param max_corners: int, maximum number of corners to return, if 0 then return all
 :param quality_level: float, parameter characterizing the minimal accepted quality of image corners
 :param min_distance: float, minimum possible Euclidean distance between the returned corners
 :param block_size: int, size of an average block for computing a derivative co-variation matrix
 over each pixel neighborhood.
 :param k: float, free parameter of the Harris detector
 :return:
 corners: numpy.array(float), corner coordinates for each input image
 """

    # Checks
    assert max_corners >= 0, "max_corners must be non-negative integer"
    assert quality_level >= 0 and quality_level <= 1, "quality level must be between 0 and 1"
    assert min_distance >= 0, "min_distance must be non-negative integer"
    assert block_size > 0 and block_size % 2 == 1, "block_size must be an odd integer"
    assert k >= 0.04 and k <= 0.06, "k must be between 0.04 and 0.06"

    # Adding padding in the image so that can apply sobel filters
    pad_size = block_size // 2
    padded_image = cv2.copyMakeBorder(src=input_image, top=pad_size, bottom=pad_size, left=pad_size, right=pad_size, borderType=cv2.BORDER_REFLECT, value=0)

    # Sobel filters
    Ix = cv2.Sobel(padded_image, cv2.CV_64F, 1, 0, ksize=3)
    Iy = cv2.Sobel(padded_image, cv2.CV_64F, 0, 1, ksize=3)

    # For Structure Matrix
    IxIx = Ix * Ix
    IyIy = Iy * Iy
    IxIy = Ix * Iy

    structure_matrix = np.zeros((input_image.shape[0], input_image.shape[1], 2, 2))
    r_score = np.zeros((input_image.shape[0], input_image.shape[1]))

    # Calculate Structure Matrix for every pixel
    for i in range(structure_matrix.shape[0]):
        for j in range(structure_matrix.shape[1]):
            structure_matrix[i][j][0][0] = structure_matrix_calculation(IxIx, block_size, i, j)
            structure_matrix[i][j][0][1] = structure_matrix_calculation(IxIy, block_size, i, j)
            structure_matrix[i][j][1][0] = structure_matrix_calculation(IxIy, block_size, i, j)
            structure_matrix[i][j][1][1] = structure_matrix_calculation(IyIy, block_size, i, j)

    # Calculate R-Score for every pixel
    for i in range(r_score.shape[0]):
        for j in range(r_score.shape[1]):
            r_score[i][j] = np.linalg.det(structure_matrix[i][j]) - k * np.pow(np.trace(structure_matrix[i][j]), 2)

    rows, cols = np.where(r_score > quality_level * r_score.max())

    candidate_corners = []

    for i in range(rows.shape[0]):
        point = (rows[i], cols[i])
        candidate_corners.append((point, r_score[rows[i]][cols[i]]))

    # Sort the candidate corners in descending order based on R-Score
    candidate_corners = sorted(candidate_corners, key=lambda x: x[1], reverse=True)

    points_list = []
    for point, r_score in candidate_corners:
        points_list.append(point)

    tree = KDTree(points_list)

    corners = []
    leftover_points = points_list.copy()

    while leftover_points and (max_corners == 0 or len(corners) < max_corners):
        chosen_point = leftover_points[0]
        corners.append(chosen_point)

        # Find all points within a specified minimum distance from the chosen point
        close_indices = tree.query_ball_point(chosen_point, min_distance)

        # Remove points from the leftover points that are too close to the chosen corner
        leftover_points = [p for p in leftover_points if points_list.index(p) not in close_indices]

    # Convert the corners list into np array
    corners = np.array([(c[1], c[0]) for c in corners])

    return corners


def main():
    img = []
    quality_level, max_corners, min_distance, block_size, k = 0.01, 0, 10.0, 5, 0.05

    # Load images and store them in a list
    img.append(cv2.imread('data/corners/corner_1.png'))
    img.append(cv2.imread('data/corners/corner_2.png'))
    img.append(cv2.imread('data/corners/corner_3.png'))
    img.append(cv2.imread('data/corners/corner_4.png'))
    img.append(cv2.imread('data/corners/corner_5.png'))
    img.append(cv2.imread('data/corners/corner_6.png'))


    # Plot images
    i = 1

    for image in img:
        plt.subplot(2, 3, i)
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.title("Image " + str(i))
        plt.axis('off')
        i += 1

    plt.figure()

    i = 1

    for image in img:

        open_cv_impl = image.copy()
        gray_image = cv2.cvtColor(open_cv_impl, cv2.COLOR_BGR2GRAY)

        corners = cv2.goodFeaturesToTrack(image=gray_image, maxCorners=max_corners, qualityLevel=quality_level, minDistance=min_distance, blockSize=block_size, useHarrisDetector=1, k=k)

        for corner in corners:
            x, y = corner.ravel()
            cv2.circle(open_cv_impl, (int(x), int(y)), radius=4, color=(0, 255, 0), thickness=-1, lineType=cv2.LINE_AA)

        plt.subplot(2, 3, i)
        plt.imshow(cv2.cvtColor(open_cv_impl, cv2.COLOR_BGR2RGB))
        plt.title("Image " + str(i))
        plt.axis('off')
        i += 1

    plt.figure()

    i = 1

    for image in img:

        corners_harris = image.copy()
        input_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        corners = detect_corners(input_image, max_corners, quality_level, min_distance, block_size, k)

        for corner in corners:
            cv2.circle(img=corners_harris, center=(int(corner[0]), int(corner[1])), radius=4, color=(0, 255, 0),thickness=-1, lineType=cv2.LINE_AA)

        plt.subplot(2, 3, i)
        plt.imshow(cv2.cvtColor(corners_harris, cv2.COLOR_BGR2RGB))
        plt.title("Image " + str(i))
        plt.axis('off')
        i += 1

    plt.show()


if __name__ == "__main__":
    main()
