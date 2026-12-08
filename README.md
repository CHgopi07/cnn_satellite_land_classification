# Smart Land Classification

A deep learning land-cover and land-use image analysis project built with Python, TensorFlow, and Keras using paired input imagery and color-coded segmentation masks.

## Dataset Structure

The dataset organizes training and testing images alongside corresponding masks and pixel-based mask data:

```text
dataset/
├── train_image/
├── train_mask/
├── test_image/
├── test_mask/
└── pixel_based_mask/
