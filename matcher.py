import ssl
import certifi

ssl._create_default_https_context = lambda: ssl.create_default_context(
    cafile=certifi.where()
)

import os
import rasterio
from rasterio.plot import reshape_as_image
from rasterio.features import rasterize
import cv2

import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

import torch
import kornia as K
from kornia_moons.viz import draw_LAF_matches


class Matcher:
    def __init__(self, model, device, image_size):
        self.device = device
        self.model = model.to(device).eval()
        self.image_size = image_size

    def match(self, img1, img2, confidence_min=0.8, accurate=False):
        # Convert images to tensors
        img1 = self._convert_image(img1).to(self.device)
        img2 = self._convert_image(img2).to(self.device)

        # Convert images to greyscale for LoFTR input
        img1_grey = K.color.rgb_to_grayscale(img1)
        img2_grey = K.color.rgb_to_grayscale(img2)

        input_dict = { 'image0': img1_grey, 'image1': img2_grey}

        # Initialize pretrained LoFTR matcher (outdoor dataset)
        with torch.inference_mode():
            corresp = self.model(input_dict)

        # Create a mask to select keypoints with confidence above the threshold
        mask = corresp['confidence'] > confidence_min

        # Apply the mask to filter keypoints and confidence
        keypoints0 = corresp['keypoints0'][mask].cpu().numpy()
        keypoints1 = corresp['keypoints1'][mask].cpu().numpy()
        confidence = corresp['confidence'][mask].cpu().numpy()

        if len(keypoints0) < 8 or len(keypoints1) < 8:
            return None

        # Compute fundamental matrix and inliers
        fmat, inliers = cv2.findFundamentalMat(keypoints0, keypoints1, cv2.USAC_ACCURATE, 1, 0.99, 100000)
        inliers = inliers > 0

        # Return results as a dictionary
        results = {'image0': img1, 'image1': img2, 'keypoints0': keypoints0, 'keypoints1': keypoints1,
                   'confidence': confidence, 'inliers': inliers}

        return results

    def show_keypoints_matches(self, feature_matches):
        # Convert numpy keypoints to tensors
        keypoints0 = torch.from_numpy(feature_matches['keypoints0']).unsqueeze(0)
        keypoints1 = torch.from_numpy(feature_matches['keypoints1']).unsqueeze(0)

        num_points0 = keypoints0.shape[1]
        num_points1 = keypoints1.shape[1]

        # Set default scale and orientation for lafs
        scales0 = torch.ones(1, num_points0, 1, 1)
        scales1 = torch.ones(1, num_points1, 1, 1)
        orients0 = torch.ones(1, num_points0, 1)
        orients1 = torch.ones(1, num_points1, 1)

        # Generate LAFs from keypoints
        laf0 = K.feature.laf_from_center_scale_ori(keypoints0, scales0, orients0)
        laf1 = K.feature.laf_from_center_scale_ori(keypoints1, scales1, orients1)

        # Prepare matches as consecutive index pairs
        matches = torch.arange(num_points0).unsqueeze(1).repeat(1, 2)

        # Draw matches using Kornia visualization
        output_figure = draw_LAF_matches(
            laf0,
            laf1,
            matches,
            K.tensor_to_image(feature_matches['image0']),
            K.tensor_to_image(feature_matches['image1']),
            feature_matches['inliers'],
            draw_dict={
                'inlier_color': (0.2, 1, 0.2),
                'tentative_color': (1, 0.1, 0.1),
                'feature_color': (0.2, 0.5, 1),
                'vertical': False
            }
        )
        return output_figure

    def _convert_image(self, input_image):
        # convert image to tensor and normalize it to [0,1]. After that resize it
        tensor_img = K.utils.image_to_tensor(input_image).float()
        new_image = tensor_img.unsqueeze(0) / 255.0
        resized_img = K.geometry.resize(new_image, self.image_size, interpolation='area')
        return resized_img


def open_raster_image(image):
    # Open a raster image JP2 using rasterio and reshape to HWC format
    with rasterio.open(image, "r", driver='JP2OpenJPEG') as src:
        img = src.read()
    raster_image = reshape_as_image(img)
    return raster_image


def show_raster_images(selected_images):
    # Display multiple raster images in a 2x3 grid.
    fig, axes = plt.subplots(2, 3, figsize=(12, 12))

    for index, img in enumerate(selected_images):
        row = index // 3
        col = index % 3
        axes[row, col].imshow(img)
        axes[row, col].axis('off')

    plt.tight_layout()
    plt.show()


def show_matches(image0, image1, matcher, conf=0.8, accurate=False):
    # Run matching and visualize the results
    corresp = matcher.match(image0, image1, conf, accurate)

    if corresp is None:
        print("Not enough matches found")
        return

    keypoints_num = len(corresp['inliers'])
    inliers_num = sum(corresp['inliers'])[0]
    ratio = inliers_num / float(keypoints_num)

    print(f'key points: {keypoints_num}, '
          f'inlier points: {inliers_num}, '
          f'ratio: {ratio:.2f}')
    matcher.show_keypoints_matches(corresp)
    plt.show()


def main():
    folder = "images"

    # Select specific images
    selected_files = [
        "image1_2.jp2",
        "image1_4.jp2",
        "image1_6.jp2",
        "image2_1.jp2",
        "image2_3.jp2",
        "image2_7.jp2"
    ]

    selected_images = []

    for filename in selected_files:
        path = os.path.join(folder, filename)

        # Load image
        img = open_raster_image(path)
        h, w = img.shape[:2]

        # Resize while keeping aspect ratio
        scale = 1024 / max(h, w)
        resized = cv2.resize(img, (int(w * scale), int(h * scale)))

        selected_images.append(resized)

    # show_raster_images(selected_images)

    # Initialize matcher
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = K.feature.LoFTR(pretrained='outdoor')
    matcher = Matcher(model, device, (1024, 1024))

    # Show matches between the selected images
    show_matches(selected_images[0], selected_images[1], matcher)


if __name__ == '__main__':
    main()