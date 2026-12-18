"""
Coding assignment 2:Dijkstra's shortest path on the pixels of an image.
load one image, turn it into a grid of costs, and find each pixel's 8 neighbors.

  - Our pictures are retinal images from the DRIVE dataset. We want to trace a blood vessel
  - A picture is a grid of pixels. Each pixel has a brightness from 0 (black) to 255 (white).
  - Think of every pixel as a spot (node). You can walk to the 8 pixels around it:
    up, down, left, right (step length 1) and the 4 diagonals (step length 1.414, because a diagonal is longer).
  - Walking ONTO a pixel costs  step length x (1 + brightness). In the green part of a retinal picture the
    blood vessels are DARK, so vessels are cheap and the bright background is expensive.
    (The "1 +" makes sure a step never costs zero.)
  - Dijkstra's algorithm finds the cheapest walk from a start pixel to an end pixel.
  - A heap (priority queue) always gives us the spot with the smallest cost so far.
"""
import numpy as np
from PIL import Image

# The image to use: one retinal image from the DRIVE dataset.
IMAGE_FILE_PATH = "image.jpg"

VESSELS_ARE_DARK = True
# Length of a diagonal step: the square root of 2.
DIAGONAL_STEP_LENGTH = 2 ** 0.5

def load_image_as_grid(image_file_path):
    """Open an image file and turn it into a 2D grid of brightness numbers (0 = black, 255 = white).
    We use only the GREEN part of the color image. In a retinal picture the green part shows the
    blood vessels best, and the vessels are DARKER than the background there.
    So dark pixels = vessel = cheap to walk on. That is why the cost is 1 + brightness."""
    # red, green, blue numbers for each pixel
    image = Image.open(image_file_path).convert("RGB")
    all_colors = np.array(image)
    # 0 = red, 1 = green, 2 = blue. Only green is kept.
    green_part = all_colors[:, :, 1]
    return green_part

def cost_of_stepping_onto(pixel_brightness):
    """How much it costs to walk onto a pixel (before we multiply by the step length).
    Vessels are dark, so dark = cheap:  1 + brightness."""
    if VESSELS_ARE_DARK:
        return 1 + int(pixel_brightness)
    return 1 + (255 - int(pixel_brightness))

def get_neighbors(row, column, number_of_rows, number_of_columns):
    """Return the pixels around (row, column) that we can walk to, as a list of
    (neighbor_row, neighbor_column, step_length).
    Up, down, left, right have step length 1. The four diagonals have step length 1.414.
    Pixels on the edge of the picture have fewer than 8 neighbors."""
    neighbor_list = []
    # up, down, left, right
    moves = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1),              
             # the diagonals
             (-1, -1, DIAGONAL_STEP_LENGTH), (-1, 1, DIAGONAL_STEP_LENGTH),     
             (1, -1, DIAGONAL_STEP_LENGTH), (1, 1, DIAGONAL_STEP_LENGTH)]
    for row_change, column_change, step_length in moves:
        new_row = row + row_change
        new_column = column + column_change
        if 0 <= new_row < number_of_rows and 0 <= new_column < number_of_columns:
            neighbor_list.append((new_row, new_column, step_length))
    return neighbor_list

if __name__ == "__main__":
    brightness_grid = load_image_as_grid(IMAGE_FILE_PATH)
    number_of_rows, number_of_columns = brightness_grid.shape
    print("image:", IMAGE_FILE_PATH)
    print(f"grid is {number_of_rows} x {number_of_columns} = {number_of_rows * number_of_columns} pixels (nodes)")
    print("darkest pixel:", brightness_grid.min(), " brightest pixel:", brightness_grid.max())
    print("neighbors of the corner (0,0):", get_neighbors(0, 0, number_of_rows, number_of_columns))   # only 3
    middle_row = number_of_rows // 2
    middle_column = number_of_columns // 2
    print("neighbors of the middle pixel:", get_neighbors(middle_row, middle_column, number_of_rows, number_of_columns))   # all 8
    print("cost to step onto the darkest pixel (should be cheap, vessels are dark):", cost_of_stepping_onto(brightness_grid.min()))
    print("cost to step onto the brightest pixel (should be expensive):", cost_of_stepping_onto(brightness_grid.max()))
    assert len(get_neighbors(0, 0, number_of_rows, number_of_columns)) == 3
    assert len(get_neighbors(middle_row, middle_column, number_of_rows, number_of_columns)) == 8
    print("checks passed")