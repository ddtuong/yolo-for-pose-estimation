from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import torch
import cv2
import numpy as np

from config import *


def draw_circle(frame: np.ndarray, 
                keypoints: np.ndarray, 
                radius: int = RADIUS, 
                color: tuple = CIRCLE_COLOR, 
                thickness: int = CIRCLE_THINKNESS):
    """
    Draw selected keypoints as filled or outlined circles on the given frame.

    Parameters
    ----------
    frame : np.ndarray
        The image or video frame on which to draw the circles.
    keypoints : np.ndarray
        An array of keypoint coordinates with shape (N, 2) where each row is (x, y).
    radius : int, optional
        Radius of the circle in pixels. Default is 3.
    color : tuple, optional
        Circle color in BGR format. Default is red (sv.Color.RED.as_bgr()).
    thickness : int, optional
        Circle thickness:
        - Positive integer: thickness in pixels (outline only)
        - -1: filled circle.
        Default is -1 (filled).

    """
    for x, y in keypoints[3:13]:
        cv2.circle(frame, (x, y), radius, color, thickness)


def draw_line(frame: np.ndarray, 
              keypoints: np.ndarray, 
              color: tuple = LINE_COLOR, 
              thickness: int = LINE_THINKNESS):
    """
    Draw lines connecting predefined pairs of keypoints.

    Parameters
    ----------
    frame : np.ndarray
        The image or video frame on which to draw the lines.
    keypoints : np.ndarray
        An array of keypoint coordinates with shape (N, 2) where each row is (x, y).
    color : tuple, optional
        Line color in BGR format. Default is green (sv.Color.GREEN.as_bgr()).
    thickness : int, optional
        Line thickness in pixels. Default is 2.
    """
    for src_points, tgt_points in CONNECTIONS:
        cv2.line(frame, 
                 keypoints[src_points-1, :], 
                 keypoints[tgt_points-1, :], 
                 color, thickness)


def draw_keypoints(frame: np.ndarray, keypoints: np.ndarray):
    """
    Draw selected keypoints as circles and connect them with lines.

    Parameters
    ----------
    frame : np.ndarray
        The image or video frame on which to draw.
    keypoints : np.ndarray
        An array of keypoint coordinates with shape (N, 2) where each row is (x, y).

    Notes
    -----
    This function calls:
        - draw_circle() to render the selected keypoints.
        - draw_line() to connect keypoints according to CONNECTIONS.
    """
    draw_circle(frame, keypoints)
    draw_line(frame, keypoints)

    
def crop_img(frame: np.ndarray, xyxy_bboxes: np.ndarray, keypoints: np.ndarray):
    """
    Crop regions of interest (ROIs) from an image using bounding boxes and adjust keypoints.

    Parameters
    ----------
    frame : np.ndarray
        The original image or video frame in which the objects are located. 
        Shape: (height, width, channels).
    xyxy_bboxes : np.ndarray
        Array of bounding boxes in (x_min, y_min, x_max, y_max) format.
        Shape: (N, 4), where N is the number of boxes.
    keypoints : np.ndarray
        Array of keypoints corresponding to each bounding box.
        Shape: (N, num_keypoints, 2), where each keypoint is (x, y) in pixel coordinates.

    Returns
    -------
    list_img_cropped : list[np.ndarray]
        List of cropped images (ROIs) corresponding to the bounding boxes.
        Each cropped image has shape (crop_height, crop_width, channels).
    keypoints_adjusted : np.ndarray
        NumPy array of adjusted keypoints for each cropped image.
        Shape: (N, num_keypoints, 2), where coordinates are relative to the top-left of the cropped image.
    keypoints_normalized : np.ndarray
        NumPy array of normalized keypoints, with coordinates in [0, 1] range.
        Normalization is done by dividing:
            x-coordinates by crop_width,
            y-coordinates by crop_height.
        Shape: (N, num_keypoints, 2).
    
    Notes
    -----
    - (0, 0) in keypoint coordinates corresponds to the top-left corner of the cropped image.
    - xyxy_bboxes and keypoints must be matched in order.
    """
    
    list_img_cropped = []
    list_keypoints_adjusted = []
    list_keypoints_normalized = []

    for xyxy, keypoint_set in zip(xyxy_bboxes, keypoints):
        # Crop image using bounding box
        img_cropped = sv.crop_image(frame, xyxy=xyxy)

        # Adjust keypoints to cropped image coordinate system
        keypoints_adj = keypoint_set - xyxy[:2]

        # Get crop size for normalization: [width, height]
        crop_size = np.array([img_cropped.shape[1], img_cropped.shape[0]])

        # Normalize keypoints (x / width, y / height)
        keypoints_norm = keypoints_adj / crop_size

        # Store results
        list_img_cropped.append(img_cropped)
        list_keypoints_adjusted.append(keypoints_adj)
        list_keypoints_normalized.append(keypoints_norm)

    return (
        list_img_cropped,
        np.array(list_keypoints_adjusted),
        np.array(list_keypoints_normalized)
    )

def draw_bboxes_and_keypoints(
    frame: np.ndarray,
    detections: sv.Detections,
    behavior_labels: list,
    keypoints: np.ndarray,
) -> np.ndarray:
    """
    Draw bounding boxes, behavior labels, and keypoints on the image.

    Args:
        frame (np.ndarray): Original image in BGR format.
        detections (sv.Detections): Detection results from YOLO or another object detector.
        behavior_labels (list): List of behavior labels corresponding to each detection.
        keypoints (np.ndarray): Keypoint coordinates for each object 
            (shape: [num_objects, num_keypoints, 2], format: (x, y)).
        dest_path (str, optional): File path to save the annotated image. 
            If None, the image will not be saved.
    Returns:
        np.ndarray: Annotated image in RGB format.
    """

    # Create annotators
    box_annotator = sv.BoxAnnotator(thickness=BOXANNOTATOR_THINKNESS)
    label_annotator = sv.LabelAnnotator(text_scale=LABELANNOTATOR_TEXT_SCALE)

    # Draw bounding boxes
    box_annotator.annotate(
        scene=frame,
        detections=detections,
    )

    # Draw behavior labels
    label_annotator.annotate(
        scene=frame,
        detections=detections,
        labels=behavior_labels
    )
    # Draw keypoints and connecting lines
    for kp in keypoints:
        draw_circle(frame, kp)
        draw_line(frame, kp)

def process_image(
    keypoints_model,
    behavior_model,
    img_path,
    output_dir=None,
    device="cuda",
):
    """
    Detect keypoints from an image, crop detected objects, normalize keypoints,
    classify behavior, and optionally draw results.

    Args:
        keypoints_model: Model for detecting keypoints and bounding boxes.
        behavior_model: Model for classifying behavior based on keypoints.
        img_path (str): Path to the input image.
        output_dir (str, optional): Directory to save output image with drawn results.
        device (str): Device to run the behavior model on ("cuda" or "cpu").
        img_format (str): Format for saving output image (default: ".jpg").

    Returns:
        
    """
    # Read image
    frame = cv2.imread(img_path, cv2.IMREAD_COLOR)

    # Run keypoint detection
    result = keypoints_model([frame], verbose=False)[0]

    # Extract detection data
    xyxy = result.boxes.xyxy.detach().cpu().numpy()
    conf = result.boxes.conf.detach().cpu().numpy()
    classes_idx = result.boxes.cls.detach().cpu().numpy().astype(int)

    detections = sv.Detections(
        xyxy=xyxy,
        confidence=conf,
        class_id=classes_idx
    )

    # Extract keypoints
    keypoints = result.keypoints.xy.detach().cpu().numpy().astype(int)

    # Crop detected objects & normalize keypoints
    list_img_cropped, list_keypoints, list_keypoints_normalized = crop_img(frame, xyxy, keypoints)

    # Convert to torch tensor for classification
    list_keypoints_normalized = torch.from_numpy(list_keypoints_normalized)[:, :11, :].permute(0, 2, 1).float()

    if device == "cuda":
        list_keypoints_normalized = list_keypoints_normalized.cuda()

    # Behavior classification
    class_ids = behavior_model(list_keypoints_normalized).argmax(dim=-1)
    class_labels = [ID2LABELS[label.item()] for label in class_ids]

    draw_bboxes_and_keypoints(frame, detections, class_labels, keypoints)
    # Draw and save output image if needed
    dest_path = None
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        dest_filename = os.path.basename(img_path)
        dest_path = os.path.join(output_dir, dest_filename)
        cv2.imwrite(dest_path, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
