#!/usr/bin/env python3
"""Track a planar object in a video using ORB feature matching and homography."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np


class ORBTracker:
    """Find the reference image in each video frame.

    The complete first frame is used as the reference image. This follows the
    lab specification: the input video must start with a close-up of the
    object to be tracked.
    """

    def __init__(
        self,
        reference_frame: np.ndarray,
        *,
        max_features: int = 2500,
        ratio_threshold: float = 0.75,
        min_matches: int = 8,
        min_inliers: int = 8,
        min_inlier_ratio: float = 0.35,
        ransac_threshold: float = 4.0,
    ) -> None:
        if reference_frame is None or reference_frame.size == 0:
            raise ValueError("Первый кадр видео пуст.")
        if reference_frame.ndim not in (2, 3):
            raise ValueError("Неподдерживаемый формат первого кадра.")

        self.reference_gray = self._to_gray(reference_frame)
        self.height, self.width = self.reference_gray.shape[:2]
        self.ratio_threshold = ratio_threshold
        self.min_matches = min_matches
        self.min_inliers = min_inliers
        self.min_inlier_ratio = min_inlier_ratio
        self.ransac_threshold = ransac_threshold

        self.orb = cv2.ORB_create(nfeatures=max_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

        self.reference_keypoints, self.reference_descriptors = (
            self.orb.detectAndCompute(self.reference_gray, None)
        )

        if self.reference_descriptors is None or len(self.reference_keypoints) < 4:
            raise ValueError(
                "На первом кадре недостаточно ключевых точек. "
                "Используйте более текстурированный объект и убедитесь, "
                "что он занимает почти весь первый кадр."
            )

        # Corners of the complete reference frame, in clockwise order.
        self.reference_corners = np.float32(
            [
                [0, 0],
                [self.width - 1, 0],
                [self.width - 1, self.height - 1],
                [0, self.height - 1],
            ]
        ).reshape(-1, 1, 2)

    @staticmethod
    def _to_gray(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return frame
        if frame.shape[2] == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def _match(
        self,
        frame_gray: np.ndarray,
    ) -> tuple[list[cv2.KeyPoint], list[cv2.DMatch]]:
        """Detect current-frame keypoints and match them with Lowe's test."""
        keypoints, descriptors = self.orb.detectAndCompute(frame_gray, None)
        if descriptors is None or len(descriptors) < 2:
            return keypoints or [], []

        pairs = self.matcher.knnMatch(
            self.reference_descriptors,
            descriptors,
            k=2,
        )

        # Keep the best match for each keypoint in the current frame. This
        # avoids using several reference points for the same destination point.
        best_by_train_index: dict[int, cv2.DMatch] = {}
        for pair in pairs:
            if len(pair) != 2:
                continue
            first, second = pair
            if first.distance >= self.ratio_threshold * second.distance:
                continue

            previous = best_by_train_index.get(first.trainIdx)
            if previous is None or first.distance < previous.distance:
                best_by_train_index[first.trainIdx] = first

        good_matches = sorted(best_by_train_index.values(), key=lambda item: item.distance)
        return keypoints, good_matches

    def _valid_polygon(
        self,
        polygon: np.ndarray,
        frame_shape: tuple[int, ...],
    ) -> bool:
        points = polygon.reshape(4, 2)
        if not np.isfinite(points).all():
            return False

        frame_height, frame_width = frame_shape[:2]
        # Reject numerically unstable transformations with extreme coordinates.
        coordinate_limit = 10 * max(frame_width, frame_height)
        if np.max(np.abs(points)) > coordinate_limit:
            return False

        integer_points = np.round(points).astype(np.int32)
        if not cv2.isContourConvex(integer_points):
            return False

        area = abs(cv2.contourArea(integer_points))
        frame_area = frame_width * frame_height
        if area < 100 or area > 4 * frame_area:
            return False

        # The projected object must intersect the current frame.
        x_min, y_min = points.min(axis=0)
        x_max, y_max = points.max(axis=0)
        if x_max < 0 or y_max < 0 or x_min >= frame_width or y_min >= frame_height:
            return False

        return True

    def track(self, frame: np.ndarray) -> tuple[np.ndarray, dict[str, int | float | bool]]:
        """Return an annotated frame and per-frame tracking statistics."""
        result = frame.copy()
        frame_gray = self._to_gray(frame)
        frame_keypoints, good_matches = self._match(frame_gray)

        stats: dict[str, int | float | bool] = {
            "found": False,
            "matches": 0,
            "inliers": 0,
            "inlier_ratio": 0.0,
        }

        if len(frame_keypoints) < 2:
            self._draw_not_found(result)
            return result, stats

        stats["matches"] = len(good_matches)

        if len(good_matches) < self.min_matches:
            self._draw_not_found(result)
            return result, stats

        source_points = np.float32(
            [self.reference_keypoints[match.queryIdx].pt for match in good_matches]
        ).reshape(-1, 1, 2)
        destination_points = np.float32(
            [frame_keypoints[match.trainIdx].pt for match in good_matches]
        ).reshape(-1, 1, 2)

        homography, inlier_mask = cv2.findHomography(
            source_points,
            destination_points,
            cv2.RANSAC,
            self.ransac_threshold,
        )

        if homography is None or inlier_mask is None:
            self._draw_not_found(result)
            return result, stats

        inliers = int(inlier_mask.ravel().sum())
        inlier_ratio = inliers / len(good_matches)
        stats["inliers"] = inliers
        stats["inlier_ratio"] = inlier_ratio

        if inliers < self.min_inliers or inlier_ratio < self.min_inlier_ratio:
            self._draw_not_found(result)
            return result, stats

        projected_corners = cv2.perspectiveTransform(
            self.reference_corners,
            homography,
        )

        if not self._valid_polygon(projected_corners, frame.shape):
            self._draw_not_found(result)
            return result, stats

        self._draw_found(result, projected_corners)
        stats["found"] = True
        return result, stats

    @staticmethod
    def _draw_found(frame: np.ndarray, corners: np.ndarray) -> None:
        points = np.round(corners).astype(np.int32)
        cv2.polylines(frame, [points], True, (0, 255, 0), 3, cv2.LINE_AA)

        height, width = frame.shape[:2]
        x, y = points.reshape(4, 2)[0]
        text_x = max(5, min(int(x), width - 100))
        text_y = max(25, min(int(y) - 8, height - 5))
        cv2.putText(
            frame,
            "object",
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_not_found(frame: np.ndarray) -> None:
        cv2.putText(
            frame,
            "object: not found",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )


def make_output_path(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem}_tracked.mp4")


def process_video(
    input_path: Path,
    output_path: Path,
    *,
    show: bool = False,
    max_features: int = 2500,
    ratio_threshold: float = 0.75,
    min_inliers: int = 8,
) -> None:
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise OSError(f"Не удалось открыть видео: {input_path}")

    writer = None
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0

        success, first_frame = capture.read()
        if not success or first_frame is None:
            raise OSError("Видео не содержит кадров.")

        tracker = ORBTracker(
            first_frame,
            max_features=max_features,
            ratio_threshold=ratio_threshold,
            min_inliers=min_inliers,
        )

        height, width = first_frame.shape[:2]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise OSError(
                f"Не удалось создать выходное видео: {output_path}. "
                "Проверьте поддержку кодека mp4v в OpenCV."
            )

        # The first frame is the reference image, so its complete boundary is
        # the initial object boundary. It is included in the output video.
        first_result = first_frame.copy()
        cv2.rectangle(
            first_result,
            (0, 0),
            (width - 1, height - 1),
            (0, 255, 0),
            3,
        )
        cv2.putText(
            first_result,
            "object (reference)",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        writer.write(first_result)

        scene_frames = 0
        found_frames = 0
        total_inliers = 0

        while True:
            success, frame = capture.read()
            if not success:
                break

            annotated, stats = tracker.track(frame)
            scene_frames += 1
            found_frames += int(bool(stats["found"]))
            total_inliers += int(stats["inliers"])
            writer.write(annotated)

            if show:
                cv2.imshow("ORB object tracking", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        if scene_frames == 0:
            print("Предупреждение: в видео есть только эталонный первый кадр.")
        else:
            detection_rate = 100.0 * found_frames / scene_frames
            mean_inliers = total_inliers / scene_frames
            print(f"Кадров после эталона: {scene_frames}")
            print(f"Кадров с найденным объектом: {found_frames} ({detection_rate:.1f}%)")
            print(f"Среднее число inlier-соответствий: {mean_inliers:.1f}")

        print(f"Результат сохранён: {output_path}")

    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Трекинг плоского объекта на видео с помощью ORB и гомографии."
    )
    parser.add_argument("video", type=Path, help="Входное видео; первый кадр — эталон объекта")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Путь к выходному MP4 (по умолчанию <имя>_tracked.mp4 рядом с исходным видео)",
    )
    parser.add_argument("--show", action="store_true", help="Показывать обработку в окне")
    parser.add_argument("--max-features", type=int, default=2500, help="Максимум ключевых точек ORB")
    parser.add_argument("--ratio", type=float, default=0.75, help="Порог ratio-теста Лоу")
    parser.add_argument("--min-inliers", type=int, default=8, help="Минимум inlier-точек RANSAC")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.video.is_file():
        print(f"Ошибка: файл не найден: {args.video}", file=sys.stderr)
        return 2
    if args.max_features < 4:
        print("Ошибка: --max-features должен быть не меньше 4.", file=sys.stderr)
        return 2
    if not 0.0 < args.ratio < 1.0:
        print("Ошибка: --ratio должен находиться между 0 и 1.", file=sys.stderr)
        return 2
    if args.min_inliers < 4:
        print("Ошибка: --min-inliers должен быть не меньше 4.", file=sys.stderr)
        return 2

    output_path = args.output or make_output_path(args.video)
    try:
        process_video(
            args.video,
            output_path,
            show=args.show,
            max_features=args.max_features,
            ratio_threshold=args.ratio,
            min_inliers=args.min_inliers,
        )
    except (OSError, ValueError, cv2.error) as error:
        print(f"Ошибка обработки: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
