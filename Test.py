import cv2
import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from scipy.spatial import KDTree

matplotlib.use('TkAgg')


def ransac(src_points, dst_points, ransac_reproj_threshold=2, max_iters=500, inlier_ratio=0.8):
    assert len(src_points) == len(dst_points), "Source and destination points must have same length"
    assert ransac_reproj_threshold >= 0, "RANSAC reprojection threshold must be non-negative"
    assert max_iters >= 0, "Maximum RANSAC iterations must be non-negative"
    assert 0 <= inlier_ratio <= 1, "Inlier ratio must be between 0 and 1 included"

    src_points = np.array(src_points, dtype=np.float32)
    dst_points = np.array(dst_points, dtype=np.float32)
    n_points = len(src_points)

    best_H = None
    best_mask = np.zeros((n_points,), dtype=np.uint8)
    max_inliers = 0

    for _ in range(max_iters):
        # Επιλογή 4 τυχαίων σημείων
        indices = np.random.choice(n_points, 4, replace=False)
        sample_src = src_points[indices]
        sample_dst = dst_points[indices]

        # Υπολογισμός της ομογραφίας
        try:
            H = cv2.getPerspectiveTransform(sample_src, sample_dst)
        except cv2.error:
            continue  # Αν αποτύχει, συνεχίζουμε στην επόμενη επανάληψη

        # Μετασχηματισμός των σημείων
        src_transformed = cv2.perspectiveTransform(src_points.reshape(-1, 1, 2), H).reshape(-1, 2)

        # Υπολογισμός της Ευκλείδειας απόστασης
        distances = np.linalg.norm(src_transformed - dst_points, axis=1)

        # Επιλογή των inliers
        current_mask = (distances <= ransac_reproj_threshold).astype(np.uint8)
        n_current_inliers = np.sum(current_mask)

        # Αν αυτή η ομογραφία έχει περισσότερους inliers, την αποθηκεύουμε
        if n_current_inliers > max_inliers:
            max_inliers = n_current_inliers
            best_H = H
            best_mask = current_mask

        # Αν φτάσουμε τον απαιτούμενο αριθμό inliers, σταματάμε νωρίτερα
        if n_current_inliers >= inlier_ratio * n_points:
            break

    return best_H, best_mask


def main():
    img = []

    # Load images and store them in a list
    img.append(cv2.imread('data/panoramas/pano_1.jpg'))
    img.append(cv2.imread('data/panoramas/pano_2.jpg'))
    img.append(cv2.imread('data/panoramas/pano_3.jpg'))
    img.append(cv2.imread('data/panoramas/pano_4.jpg'))
    img.append(cv2.imread('data/panoramas/pano_5.jpg'))


    # i = 1
    # for image in img:
    #     plt.subplot(1, 5, i)
    #     plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    #     plt.title("Image " + str(i))
    #     plt.axis('off')
    #     i += 1
    #
    # plt.figure()

    panorama = img[0]  # Ξεκινάμε από την πρώτη εικόνα

    for i in range(1, len(img)):
        img1 = panorama
        img2 = img[i]

        img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

        sift = cv2.SIFT_create()

        kp1, des1 = sift.detectAndCompute(img1_gray, None)
        kp2, des2 = sift.detectAndCompute(img2_gray, None)

        # Υπολογισμός matches μεταξύ των δύο εικόνων
        bf = cv2.BFMatcher()
        matches = bf.knnMatch(des1, des2, k=2)

        good = []
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good.append([m])

        # Οπτικοποίηση των matches
        img_matches = np.empty((max(img1.shape[0], img2.shape[0]), img1.shape[1] + img2.shape[1], 3), dtype=np.uint8)
        cv2.drawMatchesKnn(img1, kp1, img2, kp2, outImg=img_matches, matches1to2=good, flags=2)

        # Υπολογισμός των σημείων για την ομογραφία
        src = np.float32([kp1[g[0].queryIdx].pt for g in good])
        dst = np.float32([kp2[g[0].trainIdx].pt for g in good])

        # Υπολογισμός της ομογραφίας χρησιμοποιώντας RANSAC
        H, masked = cv2.findHomography(src, dst, cv2.RANSAC)

        # Δημιουργία νέας εικόνας για την απεικόνιση των inliers
        img_inliers = np.empty((max(img1.shape[0], img2.shape[0]), img1.shape[1] + img2.shape[1], 3), dtype=np.uint8)
        inliers = np.array(good)[np.where(masked == 1)[0]]
        cv2.drawMatchesKnn(img1, kp1, img2, kp2, outImg=img_inliers, matches1to2=inliers, flags=2)

        # Δημιουργία νέου πανόραματος με βάση την ομογραφία
        panorama_height = max(img1.shape[0], img2.shape[0])
        panorama_width = img1.shape[1] + img2.shape[1]
        panorama = np.zeros((panorama_height, panorama_width, 3), dtype=np.uint8)
        panorama[0:img1.shape[0], 0:img1.shape[1]] = img1

        # Εφαρμογή της ομογραφίας στην εικόνα 2
        warped_img = cv2.warpPerspective(img2, H, (panorama_width, panorama_height), flags=cv2.WARP_INVERSE_MAP)

        # Συνδυασμός των εικόνων χρησιμοποιώντας απλό averaging (blending)
        mask1 = (panorama != [0, 0, 0])  # Μάσκα για την εικόνα 1
        mask2 = (warped_img != [0, 0, 0])  # Μάσκα για την εικόνα 2

        # Ενσωμάτωση των δύο εικόνων με blending
        panorama = cv2.addWeighted(panorama, 0.5, warped_img, 0.5, 0)

        # Καλύτερη συγχώνευση χρησιμοποιώντας τις μάσκες
        panorama[mask2] = warped_img[mask2]

    # Εμφάνιση του τελικού πανόραματος
    plt.subplot(1, 1, 1)
    plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
    plt.title("Final Panorama")
    plt.axis('off')
    plt.show()


if __name__ == "__main__":
    main()