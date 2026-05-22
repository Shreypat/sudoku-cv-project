""" 

Run:
    python src/sudoku_solver_cv.py --image images/demo_sudoku.png --out outputs

Optional manual fallback if digit recognition misses numbers:
    python src/sudoku_solver_cv.py --image images/demo_sudoku.png --puzzle 530070000600195000098000060800060003400803001700020006060000280000419005000080079 --out outputs
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

Grid = List[List[int]]


@dataclass
class DetectionResult:
    original: np.ndarray
    warped: np.ndarray
    matrix: np.ndarray
    inverse_matrix: np.ndarray
    corners: np.ndarray


class SudokuError(Exception):
    pass


#  Sudoku Solver 

def parse_puzzle_string(puzzle: str) -> Grid:
    cleaned = ''.join(ch for ch in puzzle if ch.isdigit() or ch == '.')
    if len(cleaned) != 81:
        raise ValueError("Puzzle string must contain exactly 81 digits/dots.")
    values = [0 if ch in '0.' else int(ch) for ch in cleaned]
    return [values[i:i + 9] for i in range(0, 81, 9)]


def grid_to_string(grid: Grid) -> str:
    return ''.join(str(n) for row in grid for n in row)


def find_empty(grid: Grid) -> Optional[Tuple[int, int]]:
    for r in range(9):
        for c in range(9):
            if grid[r][c] == 0:
                return r, c
    return None


def is_valid(grid: Grid, row: int, col: int, value: int) -> bool:
    if any(grid[row][c] == value for c in range(9)):
        return False
    if any(grid[r][col] == value for r in range(9)):
        return False

    box_r = (row // 3) * 3
    box_c = (col // 3) * 3
    for r in range(box_r, box_r + 3):
        for c in range(box_c, box_c + 3):
            if grid[r][c] == value:
                return False
    return True


def solve_sudoku(grid: Grid) -> bool:
    empty = find_empty(grid)
    if empty is None:
        return True

    row, col = empty
    for value in range(1, 10):
        if is_valid(grid, row, col, value):
            grid[row][col] = value
            if solve_sudoku(grid):
                return True
            grid[row][col] = 0
    return False


#Vision
def order_points(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype("float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    rect = np.zeros((4, 2), dtype="float32")
    rect[0] = pts[np.argmin(s)]      # topleft
    rect[2] = pts[np.argmax(s)]      # bottomright
    rect[1] = pts[np.argmin(diff)]   # topright
    rect[3] = pts[np.argmax(diff)]   # bottomleft
    return rect


def four_point_transform(image: np.ndarray, pts: np.ndarray, size: int = 450) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rect = order_points(pts)
    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype="float32")
    matrix = cv2.getPerspectiveTransform(rect, dst)
    inverse_matrix = cv2.getPerspectiveTransform(dst, rect)
    warped = cv2.warpPerspective(image, matrix, (size, size))
    return warped, matrix, inverse_matrix


def preprocess_for_grid(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)
    return thresh


def find_sudoku_contour(image: np.ndarray) -> np.ndarray:
    thresh = preprocess_for_grid(image)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise SudokuError("No contours found. Try a clearer image with the full Sudoku grid visible.")

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    image_area = image.shape[0] * image.shape[1]

    for contour in contours[:15]:
        area = cv2.contourArea(contour)
        if area < image_area * 0.05:
            continue
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2)

    # fallback: min area rectangle around the largest contour
    largest = contours[0]
    rect = cv2.minAreaRect(largest)
    box = cv2.boxPoints(rect)
    return box.astype("float32")


def detect_and_warp_sudoku(image_path: str, size: int = 450) -> DetectionResult:
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    corners = find_sudoku_contour(image)
    warped, matrix, inverse_matrix = four_point_transform(image, corners, size=size)
    return DetectionResult(image, warped, matrix, inverse_matrix, corners)


# ----------------------------- Digit Recognition -----------------------------

class TemplateDigitRecognizer:
    """
    Lightweight digit recognizer for clean printed Sudoku images.
    It generates simple 28x28 digit templates and uses correlation matching.
    This avoids needing a large external model and is easy to run for demos.
    """

    def __init__(self) -> None:
        self.templates = self._build_templates()

    @staticmethod
    def _center_digit(binary: np.ndarray, out_size: int = 28) -> np.ndarray:
        points = cv2.findNonZero(binary)
        canvas = np.zeros((out_size, out_size), dtype=np.uint8)
        if points is None:
            return canvas

        x, y, w, h = cv2.boundingRect(points)
        digit = binary[y:y + h, x:x + w]
        scale = min(20 / max(w, 1), 20 / max(h, 1))
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        resized = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)
        xoff = (out_size - new_w) // 2
        yoff = (out_size - new_h) // 2
        canvas[yoff:yoff + new_h, xoff:xoff + new_w] = resized
        return canvas

    def _build_templates(self) -> dict[int, np.ndarray]:
        templates = {}
        fonts = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX]
        for digit in range(1, 10):
            combined = np.zeros((28, 28), dtype=np.float32)
            for font in fonts:
                img = np.zeros((50, 50), dtype=np.uint8)
                cv2.putText(img, str(digit), (11, 39), font, 1.25, 255, 2, cv2.LINE_AA)
                centered = self._center_digit(img)
                combined += centered.astype(np.float32) / 255.0
            combined /= len(fonts)
            templates[digit] = combined
        return templates

    def predict(self, cell_binary: np.ndarray) -> Tuple[int, float]:
        digit_img = self._center_digit(cell_binary).astype(np.float32) / 255.0
        scores = {}
        best_digit, best_score = 0, -1.0
        for digit, template in self.templates.items():
            score = float(cv2.matchTemplate(digit_img, template, cv2.TM_CCOEFF_NORMED)[0][0])
            scores[digit] = score
            if score > best_score:
                best_digit, best_score = digit, score

        # Printed 1s can look very similar to 4s after perspective correction.
        # If the blob is narrow and 1 is almost tied for best score, prefer 1.
        points = cv2.findNonZero(cell_binary)
        if points is not None:
            _, _, w, h = cv2.boundingRect(points)
            if h > 0 and (w / h) < 0.45 and scores.get(1, -1) >= best_score - 0.06:
                return 1, scores[1]

        return best_digit, best_score


def extract_digit_from_cell(cell_gray: np.ndarray) -> Optional[np.ndarray]:
    # Remove borders so grid lines do not get recognized as digits.
    h, w = cell_gray.shape
    margin = int(min(h, w) * 0.16)
    roi = cell_gray[margin:h - margin, margin:w - margin]

    blur = cv2.GaussianBlur(roi, (3, 3), 0)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Keep the largest non-border blob.
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < roi.shape[0] * roi.shape[1] * 0.015:
            continue
        x, y, cw, ch = cv2.boundingRect(contour)
        if cw > roi.shape[1] * 0.9 or ch > roi.shape[0] * 0.9:
            continue
        mask = np.zeros_like(thresh)
        cv2.drawContours(mask, [contour], -1, 255, -1)
        return mask
    return None


def recognize_grid(warped: np.ndarray, confidence_threshold: float = 0.28) -> Tuple[Grid, List[List[float]]]:
    recognizer = TemplateDigitRecognizer()
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    cell_size = warped.shape[0] // 9

    grid: Grid = [[0 for _ in range(9)] for _ in range(9)]
    scores: List[List[float]] = [[0.0 for _ in range(9)] for _ in range(9)]

    for r in range(9):
        for c in range(9):
            cell = gray[r * cell_size:(r + 1) * cell_size, c * cell_size:(c + 1) * cell_size]
            digit_mask = extract_digit_from_cell(cell)
            if digit_mask is None:
                continue
            digit, score = recognizer.predict(digit_mask)
            scores[r][c] = score
            if score >= confidence_threshold:
                grid[r][c] = digit
    return grid, scores


#Visualization

def draw_detected_grid(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    out = image.copy()
    ordered = order_points(corners).astype(int)
    cv2.polylines(out, [ordered], True, (0, 255, 0), 4)
    for i, point in enumerate(ordered):
        cv2.circle(out, tuple(point), 8, (0, 0, 255), -1)
        cv2.putText(out, str(i + 1), tuple(point + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return out


def draw_grid_image(grid: Grid, cell_size: int = 60, title: str = "") -> np.ndarray:
    size = cell_size * 9
    img = np.ones((size + (50 if title else 0), size, 3), dtype=np.uint8) * 255
    offset_y = 50 if title else 0
    if title:
        cv2.putText(img, title, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)

    for i in range(10):
        thickness = 3 if i % 3 == 0 else 1
        cv2.line(img, (0, offset_y + i * cell_size), (size, offset_y + i * cell_size), (0, 0, 0), thickness)
        cv2.line(img, (i * cell_size, offset_y), (i * cell_size, offset_y + size), (0, 0, 0), thickness)

    for r in range(9):
        for c in range(9):
            if grid[r][c] != 0:
                text = str(grid[r][c])
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)
                x = c * cell_size + (cell_size - tw) // 2
                y = offset_y + r * cell_size + (cell_size + th) // 2
                cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (30, 30, 30), 2, cv2.LINE_AA)
    return img


def overlay_solution(det: DetectionResult, puzzle: Grid, solution: Grid, out_size: int = 450) -> np.ndarray:
    overlay = np.zeros((out_size, out_size, 3), dtype=np.uint8)
    cell = out_size // 9

    for r in range(9):
        for c in range(9):
            if puzzle[r][c] == 0:
                text = str(solution[r][c])
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.15, 2)
                x = c * cell + (cell - tw) // 2
                y = r * cell + (cell + th) // 2
                cv2.putText(overlay, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (255, 0, 0), 2, cv2.LINE_AA)

    projected = cv2.warpPerspective(overlay, det.inverse_matrix, (det.original.shape[1], det.original.shape[0]))
    mask = cv2.cvtColor(projected, cv2.COLOR_BGR2GRAY)
    mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)[1]
    mask_3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    result = det.original.copy()
    result = np.where(mask_3 > 0, projected, result)
    return result


def save_text_grid(path: str, title: str, grid: Grid) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(title + "\n")
        f.write("+-------+-------+-------+\n")
        for r, row in enumerate(grid):
            f.write("| ")
            for c, val in enumerate(row):
                f.write((str(val) if val else ".") + " ")
                if c % 3 == 2:
                    f.write("| ")
            f.write("\n")
            if r % 3 == 2:
                f.write("+-------+-------+-------+\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect and solve a Sudoku puzzle from an image.")
    parser.add_argument("--image", required=True, help="Path to input Sudoku image.")
    parser.add_argument("--out", default="outputs", help="Output folder.")
    parser.add_argument("--puzzle", default=None, help="Optional 81-character puzzle string fallback.")
    parser.add_argument("--size", type=int, default=450, help="Warped grid output size.")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    det = detect_and_warp_sudoku(args.image, size=args.size)

    detected_grid, scores = recognize_grid(det.warped)
    puzzle_grid = parse_puzzle_string(args.puzzle) if args.puzzle else detected_grid
    solution = [row[:] for row in puzzle_grid]

    if not solve_sudoku(solution):
        raise SudokuError(
            "The puzzle could not be solved. If OCR made mistakes, rerun with --puzzle and the 81-character puzzle string."
        )

    detected_img = draw_detected_grid(det.original, det.corners)
    puzzle_img = draw_grid_image(puzzle_grid)
    solved_img = draw_grid_image(solution)
    overlay_img = overlay_solution(det, puzzle_grid, solution, out_size=args.size)

    cv2.imwrite(os.path.join(args.out, "detected_grid.png"), detected_img)
    cv2.imwrite(os.path.join(args.out, "warped_grid.png"), det.warped)
    cv2.imwrite(os.path.join(args.out, "input_grid.png"), puzzle_img)
    cv2.imwrite(os.path.join(args.out, "solved_grid.png"), solved_img)
    cv2.imwrite(os.path.join(args.out, "solution_overlay.png"), overlay_img)

    save_text_grid(os.path.join(args.out, "recognized_grid.txt"), "Recognized/Input Grid", puzzle_grid)
    save_text_grid(os.path.join(args.out, "solution_grid.txt"), "Solved Grid", solution)

    with open(os.path.join(args.out, "recognition_scores.json"), "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)

    print("Recognized/Input Puzzle:", grid_to_string(puzzle_grid))
    print("Solved Puzzle:          ", grid_to_string(solution))
    print(f"Saved outputs to: {args.out}")


if __name__ == "__main__":
    main()
