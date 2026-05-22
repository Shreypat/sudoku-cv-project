## Name: Shrey Patel

This project detects a Sudoku puzzle from an image, warps it to a top down view, recognizes the digits, solves the puzzle with backtracking, and overlays the missing solution numbers back onto the original image.



## What the program does
1. Reads an input image of a Sudoku puzzle.
2. Converts it to grayscale, blurs it, and thresholds it.
3. Finds the largest square-like contour as the Sudoku grid.
4. Applies a perspective transform to get a clean top-down grid.
5. Splits the grid into 81 cells.
6. Recognizes printed digits using a lightweight template matcher.
7. Solves the puzzle using recursive backtracking.
8. Saves detected-grid, warped-grid, solved-grid, and solution-overlay images.

## Install
```bash
pip install -r requirements.txt
```

## Run the included demo
```bash
python src/sudoku_solver_cv.py --image sample_images/demo_sudoku.png --out outputs
```

## Run on a new image
```bash
python src/sudoku_solver_cv.py --image path/to/your_sudoku_image.png --out outputs
```

For best results, use a clear picture where the whole Sudoku grid is visible, well lit, and not too blurry. Has to be 9x9 sudoku puzzle.

## Manual fallback if digit recognition makes a mistake
Digit recognition is the hardest part of this project. If the image is blurry or the digits are handwritten, you can still test the full solving and overlay pipeline by passing the puzzle as an 81-character string. Use `0` for empty cells.

```bash
python src/sudoku_solver_cv.py --image images/demo_sudoku_photo.png --puzzle 530070000600195000098000060800060003400803001700020006060000280000419005000080079 --out outputs
```

## Output files
- `detected_grid.png`: original image with detected Sudoku corners
- `warped_grid.png`: top-down view after homography
- `input_grid.png`: recognized puzzle grid
- `solved_grid.png`: solved puzzle grid
- `solution_overlay.png`: solved numbers projected back onto the original image
- `recognized_grid.txt`: text version of the detected puzzle
- `solution_grid.txt`: text version of the solved puzzle
- `recognition_scores.json`: digit recognition confidence scores
- `demo_video.mp4`: short fade-in demo from input photo to final overlay

## Main algorithms used
- Adaptive thresholding
- Contour detection
- Perspective transform / homography
- Grid segmentation into 9x9 cells
- Template-based digit recognition
- Recursive backtracking Sudoku solver

## Known limitations
- Works best on clean printed Sudoku puzzles.
- Handwritten digits may require a stronger CNN model.
- Strong shadows, partial grids, or severe blur can hurt detection.
- If OCR makes a mistake, use the `--puzzle` fallback string.
- Sudoku2 has a OCR error,use 
```bash
python src/sudoku_solver_cv.py --image images/sudoku1.jpg --out outputs --puzzle "800406007000000400010000650509030780000070000048020103052000090001000000300902005"
```

## External Resources used
- ChatGPT was used as a debugging and development assistant during implementation, particularly for troubleshooting OpenCV image processing issues, refining OCR handling, and improving the Sudoku solving 
- Used "https://www.geeksforgeeks.org/dsa/sudoku-backtracking-7/" to help me create my Sudoku solver
- "https://opencv.org/?utm_source=chatgpt.com" ,Used for adaptive thresholding, contour detection, and finding Sudoku grid boundaries
- "https://www.youtube.com/watch?v=SQ3D1tlCtNg" ,Used for contour filtering, corner detection, and perspective warping concepts