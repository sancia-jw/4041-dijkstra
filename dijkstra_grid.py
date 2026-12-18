"""
Coding assignment 2:Dijkstra's shortest path on the pixels of an image.
makes it expensive to walk OFF a vessel, and lets you reset to choose new points.

  - Our pictures are retinal images from the DRIVE dataset. We want to trace a blood vessel
  - A picture is a grid of pixels. Each pixel has a brightness from 0 (black) to 255 (white).
  - Think of every pixel as a spot (node). You can walk to the 8 pixels around it:
    up, down, left, right (step length 1) and the 4 diagonals (step length 1.414, because a diagonal is longer).
  - Walking ONTO a pixel costs  step length x (the cost of that pixel). In the green part of a retinal picture the
    blood vessels are DARKER than the pixels around them. A pixel darker than its surroundings is a vessel and is cheap.
    Any other pixel is expensive, so the path stays on the vessel.
  - Dijkstra's algorithm finds the cheapest walk from a start pixel to an end pixel.
  - A heap (priority queue) always gives us the spot with the smallest cost so far.
"""
import heapq

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter

# The image to use: one retinal image from the DRIVE dataset.
IMAGE_FILE_PATH = "image.jpg"

# Length of a diagonal step: the square root of 2.
DIAGONAL_STEP_LENGTH = 2 ** 0.5
# How far around a pixel we look to get the average brightness of its surroundings.
BLUR_RADIUS = 10
# A pixel this much darker than its surroundings counts as a clear vessel.
FULL_VESSEL_DARKNESS = 20
# Extra cost for a pixel that is NOT on a vessel. Bigger = the path stays on the vessel more.
OFF_VESSEL_PENALTY = 50
# Pixels darker than this are the black area outside the round picture.
OUTSIDE_BRIGHTNESS = 20
# The cost of the black area outside the picture. Very big, so the path never goes there.
OUTSIDE_COST = 10000

def load_image_as_grid(image_file_path):
    """Open an image file and turn it into a 2D grid of brightness numbers (0 = black, 255 = white).
    We use only the GREEN part of the color image. In a retinal picture the green part shows the
    blood vessels best, and the vessels are DARKER than the background there."""
    # red, green, blue numbers for each pixel
    image = Image.open(image_file_path).convert("RGB")
    all_colors = np.array(image)
    # 0 = red, 1 = green, 2 = blue. Only green is kept.
    green_part = all_colors[:, :, 1]
    return green_part

def make_cost_grid(brightness_grid):
    """Make a grid with the cost of walking onto each pixel (before we multiply by the step length)."""
    # blur the picture: each blurred pixel is the average brightness of its surroundings
    blurred_picture = Image.fromarray(brightness_grid).filter(ImageFilter.BoxBlur(BLUR_RADIUS))
    surroundings_brightness = np.array(blurred_picture).astype(float)
    # a vessel is darker than its surroundings
    darkness = surroundings_brightness - brightness_grid
    # vessel score: 0 = not a vessel, 1 = clearly a vessel
    vessel_score = np.clip(darkness / FULL_VESSEL_DARKNESS, 0, 1)
    # a clear vessel costs 1, a pixel that is not a vessel costs 1 + OFF_VESSEL_PENALTY
    cost_grid = 1 + OFF_VESSEL_PENALTY * (1 - vessel_score)
    # the black area outside the round picture must never be used
    cost_grid[brightness_grid < OUTSIDE_BRIGHTNESS] = OUTSIDE_COST
    return cost_grid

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

def find_cheapest_path(cost_grid, start_pixel, end_pixel):
    """Dijkstra's algorithm. Returns (total_cost, path).
    The path is a list of (row, column) pixels from the start to the end."""
    number_of_rows, number_of_columns = cost_grid.shape
    # the cheapest cost we found so far to reach each pixel (infinity = not reached yet)
    cheapest_cost_so_far = np.full((number_of_rows, number_of_columns), np.inf)
    cheapest_cost_so_far[start_pixel] = 0
    # came_from[pixel] = the pixel we walked from
    came_from = {}
    # heap of (cost so far, pixel). The smallest cost comes out first.
    waiting_line = [(0, start_pixel)]

    while len(waiting_line) > 0:
        cost_so_far, current_pixel = heapq.heappop(waiting_line)
        row, column = current_pixel
        # skip old entries: we already found a cheaper way to this pixel
        if cost_so_far > cheapest_cost_so_far[row, column]:
            continue
        # the smallest cost in the heap is final, so we are done when we reach the end pixel
        if current_pixel == end_pixel:
            break
        for neighbor_row, neighbor_column, step_length in get_neighbors(row, column, number_of_rows, number_of_columns):
            new_cost = cost_so_far + step_length * cost_grid[neighbor_row, neighbor_column]
            if new_cost < cheapest_cost_so_far[neighbor_row, neighbor_column]:
                # found a cheaper way to this neighbor, so remember it
                cheapest_cost_so_far[neighbor_row, neighbor_column] = new_cost
                came_from[(neighbor_row, neighbor_column)] = current_pixel
                heapq.heappush(waiting_line, (new_cost, (neighbor_row, neighbor_column)))

    # walk backwards from the end to the start to build the path, then flip it around
    path = [end_pixel]
    while path[-1] != start_pixel:
        path.append(came_from[path[-1]])
    path.reverse()
    return cheapest_cost_so_far[end_pixel], path

def ask_user_to_click_start_and_end(brightness_grid):
    """Show the picture. Click the START point, then the END point, both on the same vessel.
    Returns (start_pixel, end_pixel), each as (row, column)."""
    plt.imshow(brightness_grid, cmap="gray")
    plt.title("Click the START point, then the END point")
    # timeout=0 means: wait as long as it takes
    clicked_points = plt.ginput(2, timeout=0)
    plt.close()
    # the window gives (x, y) = (column, row), so we swap them to get (row, column)
    start_pixel = (int(round(clicked_points[0][1])), int(round(clicked_points[0][0])))
    end_pixel = (int(round(clicked_points[1][1])), int(round(clicked_points[1][0])))
    return start_pixel, end_pixel

def draw_path(brightness_grid, path):
    """Draw the path in red on top of the picture, save it as path.png, and show it."""
    path_rows = [pixel[0] for pixel in path]
    path_columns = [pixel[1] for pixel in path]
    plt.imshow(brightness_grid, cmap="gray")
    # x is the column, y is the row
    plt.plot(path_columns, path_rows, "r-")
    plt.axis("off")
    plt.savefig("path.png")
    plt.show()

if __name__ == "__main__":
    brightness_grid = load_image_as_grid(IMAGE_FILE_PATH)
    cost_grid = make_cost_grid(brightness_grid)
    while True:
        start_pixel, end_pixel = ask_user_to_click_start_and_end(brightness_grid)
        total_cost, path = find_cheapest_path(cost_grid, start_pixel, end_pixel)
        print("start pixel (row, column):", start_pixel, " end pixel:", end_pixel)
        print(f"total cost = {total_cost:.1f}, path has {len(path)} pixels")
        draw_path(brightness_grid, path)
        # RESET: after you close the picture window, you can choose new points
        answer = input("Press Enter to reset and choose new points, or type q to quit: ")
        if answer == "q":
            break
