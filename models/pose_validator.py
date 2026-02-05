"""
Pose validation and ROI masking for baby pose estimation.

Validates that detected keypoints form a coherent body structure (filtering false positives)
and applies motion-based ROI masking to focus pose detection on moving areas.
"""

import numpy as np
import cv2
import logging

logger = logging.getLogger(__name__)


class PoseValidator:
    """Validates pose keypoints and applies ROI masking for baby detection."""

    # Keypoint indices for easier access
    NOSE = 0
    LEFT_EYE = 1
    RIGHT_EYE = 2
    LEFT_EAR = 3
    RIGHT_EAR = 4
    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_ELBOW = 7
    RIGHT_ELBOW = 8
    LEFT_WRIST = 9
    RIGHT_WRIST = 10
    LEFT_HIP = 11
    RIGHT_HIP = 12
    LEFT_KNEE = 13
    RIGHT_KNEE = 14
    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16

    KEYPOINT_NAMES = [
        "nose",
        "left_eye",
        "right_eye",
        "left_ear",
        "right_ear",
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
        "left_hip",
        "right_hip",
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle",
    ]

    def __init__(self, config=None):
        """
        Initialize pose validator.

        Args:
            config: Configuration dict with pose estimation validation parameters
        """
        pose_config = config.get("pose_estimation", {}) if config else {}
        roi_config = pose_config.get("roi_mask", {})

        # ROI masking parameters
        self.motion_roi_expansion = roi_config.get("motion_roi_expansion", 50)
        self.motion_roi_min_area = roi_config.get("motion_roi_min_area", 500)

        # Validation parameters
        self.min_confidence = pose_config.get("min_confidence", 0.25)
        self.min_valid_points = pose_config.get("min_valid_points", 4)
        self.max_shoulder_distance = pose_config.get("max_shoulder_distance", 0.6)
        self.min_shoulder_distance = pose_config.get("min_shoulder_distance", 0.02)
        self.max_torso_length = pose_config.get("max_torso_length", 0.6)
        self.max_body_height = pose_config.get("max_body_height", 0.9)
        self.max_body_width = pose_config.get("max_body_width", 0.9)
        self.min_body_height = pose_config.get("min_body_height", 0.05)
        self.min_body_width = pose_config.get("min_body_width", 0.05)
        self.max_avg_scatter = pose_config.get("max_avg_scatter", 0.25)
        self.max_keypoint_distance = pose_config.get("max_keypoint_distance", 0.6)
        self.max_face_spread = pose_config.get("max_face_spread", 0.15)
        self.max_face_to_shoulder_distance = pose_config.get(
            "max_face_to_shoulder_distance", 0.35
        )

        logger.info(
            f"PoseValidator initialized: ROI expansion={self.motion_roi_expansion}px, "
            f"min_area={self.motion_roi_min_area}px"
        )

    def has_sufficient_motion(self, motion_contours):
        """
        Check if there's sufficient motion to run pose estimation.

        Args:
            motion_contours: List of motion contours from background subtraction

        Returns:
            bool: True if motion is sufficient for pose estimation
        """
        if motion_contours is None or len(motion_contours) == 0:
            return False

        total_motion_area = sum(cv2.contourArea(c) for c in motion_contours)
        return total_motion_area >= self.motion_roi_min_area

    def apply_motion_roi(self, frame, motion_contours):
        """
        Apply motion-based ROI masking - only keep areas with motion.

        This focuses pose detection on moving areas (baby) and ignores
        static objects (mobile, furniture).

        Args:
            frame: BGR frame
            motion_contours: List of motion contours from background subtraction

        Returns:
            Frame with non-motion areas grayed out
        """
        frame = frame.copy()
        height, width = frame.shape[:2]

        total_motion_area = sum(cv2.contourArea(c) for c in motion_contours)

        # Create a mask for motion areas
        motion_mask = np.zeros((height, width), dtype=np.uint8)

        # Find bounding box of all motion contours combined
        all_points = []
        for contour in motion_contours:
            if cv2.contourArea(contour) > 100:  # Filter tiny contours
                all_points.extend(contour.reshape(-1, 2))

        if len(all_points) == 0:
            return frame

        all_points = np.array(all_points)
        x, y, w, h = cv2.boundingRect(all_points)

        # Expand the bounding box to include full body
        expand = self.motion_roi_expansion
        x = max(0, x - expand)
        y = max(0, y - expand)
        w = min(width - x, w + 2 * expand)
        h = min(height - y, h + 2 * expand)

        print(f"  Motion ROI: ({x},{y}) {w}x{h} (area: {total_motion_area:.0f}px)")

        # Fill motion ROI in mask
        motion_mask[y : y + h, x : x + w] = 255

        # Gray out everything outside motion ROI
        gray_value = 128
        frame[motion_mask == 0] = gray_value

        return frame

    def validate_keypoints(self, keypoints):
        """
        Validate that detected keypoints form a coherent body structure.
        This helps filter out false positives (e.g., detecting mobiles as bodies).

        Designed for babies in sleep sacks - focuses on upper body keypoints:
        - Typical valid detection: nose, eyes/ears, shoulders, elbows
        - Hips/legs may not be visible and are not required

        Args:
            keypoints: Array of shape (17, 3) with [y, x, confidence]

        Returns:
            bool: True if keypoints are valid, False otherwise
        """
        # Check 1: Minimum number of confident keypoints
        confident_points = np.sum(keypoints[:, 2] > self.min_confidence)
        print(
            "Keypoints", keypoints[:, 2], confident_points, self.min_confidence
        )
        if confident_points < self.min_valid_points:
            print(
                f"❌ FAIL Check 1: Not enough keypoints ({confident_points} < {self.min_valid_points})"
            )
            return False
        print(f"✓ Pass Check 1: Sufficient keypoints ({confident_points})")

        # Check 2: Torso structure validation
        if not self._validate_torso_structure(keypoints):
            print("❌ FAIL Check 2: Invalid torso structure")
            return False
        print("✓ Pass Check 2: Valid torso structure")

        # Check 3: Body scale validation
        if not self._validate_body_scale(keypoints):
            print("❌ FAIL Check 3: Invalid body scale")
            return False
        print("✓ Pass Check 3: Valid body scale")

        # Check 4: Keypoint clustering
        if not self._validate_keypoint_clustering(keypoints):
            print("❌ FAIL Check 4: Keypoints too scattered")
            return False
        print("✓ Pass Check 4: Keypoints clustered")

        # Check 5: Facial features clustering
        if not self._validate_facial_features(keypoints):
            print("❌ FAIL Check 5: Facial features validation failed")
            return False
        print("✓ Pass Check 5: Facial features valid")

        print("✅ ALL CHECKS PASSED")
        return True

    def _validate_torso_structure(self, keypoints):
        """
        Validate that shoulders and hips form a reasonable torso structure.

        NOTE: This is designed to work with babies in sleep sacks where hips
        may not be visible. Hip validation is OPTIONAL and only runs if hips
        are confidently detected.

        A valid torso should have:
        - At least one shoulder visible (REQUIRED)
        - Reasonable distance between shoulders if both visible (REQUIRED)
        - Shoulders above or near hips (OPTIONAL - only if hips visible)
        """
        left_shoulder = keypoints[self.LEFT_SHOULDER]
        right_shoulder = keypoints[self.RIGHT_SHOULDER]
        left_hip = keypoints[self.LEFT_HIP]
        right_hip = keypoints[self.RIGHT_HIP]

        # Need at least one shoulder with good confidence
        shoulders_valid = (
            left_shoulder[2] > self.min_confidence
            or right_shoulder[2] > self.min_confidence
        )
        if not shoulders_valid:
            logger.debug("No confident shoulder detections")
            return False

        # If both shoulders are visible, check their distance is reasonable
        if (
            left_shoulder[2] > self.min_confidence
            and right_shoulder[2] > self.min_confidence
        ):
            shoulder_distance = np.sqrt(
                (left_shoulder[0] - right_shoulder[0]) ** 2
                + (left_shoulder[1] - right_shoulder[1]) ** 2
            )
            if shoulder_distance > self.max_shoulder_distance:
                logger.debug(
                    f"Shoulders too far apart: {shoulder_distance:.3f} > {self.max_shoulder_distance}"
                )
                return False
            if shoulder_distance < self.min_shoulder_distance:
                logger.debug(
                    f"Shoulders too close together: {shoulder_distance:.3f} < {self.min_shoulder_distance}"
                )
                return False

        # OPTIONAL: If hips and shoulders are both visible, check torso length
        hips_valid = (
            left_hip[2] > self.min_confidence or right_hip[2] > self.min_confidence
        )
        if shoulders_valid and hips_valid:
            shoulder_y = (
                left_shoulder[0]
                if left_shoulder[2] > self.min_confidence
                else right_shoulder[0]
            )
            if (
                left_shoulder[2] > self.min_confidence
                and right_shoulder[2] > self.min_confidence
            ):
                shoulder_y = (left_shoulder[0] + right_shoulder[0]) / 2

            hip_y = left_hip[0] if left_hip[2] > self.min_confidence else right_hip[0]
            if left_hip[2] > self.min_confidence and right_hip[2] > self.min_confidence:
                hip_y = (left_hip[0] + right_hip[0]) / 2

            torso_length = abs(shoulder_y - hip_y)
            if torso_length > self.max_torso_length:
                logger.debug(
                    f"Torso too long: {torso_length:.3f} > {self.max_torso_length}"
                )
                return False

        return True

    def _validate_body_scale(self, keypoints):
        """
        Validate that the detected body is within reasonable size bounds.

        Checks:
        - Overall bounding box of confident keypoints
        - Body shouldn't be too large or too small
        """
        confident_mask = keypoints[:, 2] > self.min_confidence
        if not np.any(confident_mask):
            return False

        confident_keypoints = keypoints[confident_mask]

        min_y = np.min(confident_keypoints[:, 0])
        max_y = np.max(confident_keypoints[:, 0])
        min_x = np.min(confident_keypoints[:, 1])
        max_x = np.max(confident_keypoints[:, 1])

        height = max_y - min_y
        width = max_x - min_x

        if height > self.max_body_height or width > self.max_body_width:
            logger.debug(f"Body too large: height={height:.3f}, width={width:.3f}")
            return False

        if height < self.min_body_height or width < self.min_body_width:
            logger.debug(f"Body too small: height={height:.3f}, width={width:.3f}")
            return False

        return True

    def _validate_keypoint_clustering(self, keypoints):
        """
        Validate that keypoints cluster together reasonably.

        Body parts should be relatively close to each other, not scattered
        across the frame (which would indicate false positives on different objects).
        """
        confident_mask = keypoints[:, 2] > self.min_confidence
        if not np.any(confident_mask):
            return False

        confident_keypoints = keypoints[confident_mask]

        centroid_y = np.mean(confident_keypoints[:, 0])
        centroid_x = np.mean(confident_keypoints[:, 1])

        distances = np.sqrt(
            (confident_keypoints[:, 0] - centroid_y) ** 2
            + (confident_keypoints[:, 1] - centroid_x) ** 2
        )
        avg_distance = np.mean(distances)
        max_distance = np.max(distances)

        if avg_distance > self.max_avg_scatter:
            logger.debug(
                f"Keypoints too scattered: avg_distance={avg_distance:.3f} > {self.max_avg_scatter}"
            )
            return False

        if max_distance > self.max_keypoint_distance:
            logger.debug(
                f"Keypoints too scattered: max_distance={max_distance:.3f} > {self.max_keypoint_distance}"
            )
            return False

        return True

    def _validate_facial_features(self, keypoints):
        """
        Validate that facial features (if detected) are clustered together.

        This is critical for filtering mobiles where eyes/ears/nose are detected
        on separate mobile pieces spread across the frame.

        Checks:
        - If multiple facial features detected, they should be close together
        - Face should be reasonably close to shoulders (not floating far away)
        """
        nose = keypoints[self.NOSE]
        left_eye = keypoints[self.LEFT_EYE]
        right_eye = keypoints[self.RIGHT_EYE]
        left_ear = keypoints[self.LEFT_EAR]
        right_ear = keypoints[self.RIGHT_EAR]

        face_points = []
        face_names = []
        for kp, name in [
            (nose, "nose"),
            (left_eye, "left_eye"),
            (right_eye, "right_eye"),
            (left_ear, "left_ear"),
            (right_ear, "right_ear"),
        ]:
            if kp[2] > self.min_confidence:
                face_points.append(kp[:2])
                face_names.append(name)

        print(f"  Face features detected: {face_names}")

        # If we have multiple facial features, they must be close together
        if len(face_points) >= 2:
            face_points = np.array(face_points)

            max_face_distance = 0
            for i in range(len(face_points)):
                for j in range(i + 1, len(face_points)):
                    dist = np.sqrt(np.sum((face_points[i] - face_points[j]) ** 2))
                    max_face_distance = max(max_face_distance, dist)

            print(
                f"  Max face spread: {max_face_distance:.3f} (threshold: {self.max_face_spread})"
            )
            if max_face_distance > self.max_face_spread:
                print(f"  ⚠️  Face features TOO SPREAD OUT (mobile detection)")
                logger.debug(
                    f"Facial features too spread out: {max_face_distance:.3f} > {self.max_face_spread} "
                    f"(likely mobile/toy detection)"
                )
                return False

        # If we have facial features AND shoulders, check face-to-shoulder distance
        left_shoulder = keypoints[self.LEFT_SHOULDER]
        right_shoulder = keypoints[self.RIGHT_SHOULDER]

        if len(face_points) >= 1 and (
            left_shoulder[2] > self.min_confidence
            or right_shoulder[2] > self.min_confidence
        ):
            face_centroid = np.mean(face_points, axis=0)

            shoulder_points = []
            if left_shoulder[2] > self.min_confidence:
                shoulder_points.append(left_shoulder[:2])
            if right_shoulder[2] > self.min_confidence:
                shoulder_points.append(right_shoulder[:2])
            shoulder_centroid = np.mean(shoulder_points, axis=0)

            face_to_shoulder_dist = np.sqrt(
                np.sum((face_centroid - shoulder_centroid) ** 2)
            )

            print(
                f"  Face-to-shoulder distance: {face_to_shoulder_dist:.3f} (threshold: {self.max_face_to_shoulder_distance})"
            )
            if face_to_shoulder_dist > self.max_face_to_shoulder_distance:
                print(f"  ⚠️  Face TOO FAR from shoulders (mobile detection)")
                logger.debug(
                    f"Face too far from shoulders: {face_to_shoulder_dist:.3f} > {self.max_face_to_shoulder_distance} "
                    f"(likely mobile/toy detection)"
                )
                return False

        return True



