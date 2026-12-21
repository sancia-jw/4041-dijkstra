# Dijkstra's shortest path on a retinal image

Coding assignment 2, CSCI 4041.

Treats an image as a graph and finds the cheapest path between two points you click, so the path follows a blood vessel.

## Run it

```
pip install numpy pillow matplotlib
python dijkstra_grid.py
```

Run it from this folder, so it can find `image.jpg`.

## How to use it

1. A window shows the image. Click a start point, then an end point, on a vessel.
2. The cheapest path is drawn in red and saved as `path.png`.
3. Close the window. In the terminal, press Enter to pick new points, or type `q` to quit.

## What it does

- Every pixel is a node, connected to its 8 neighbors (diagonals count as a longer step).
- Stepping onto a pixel that is not on a vessel costs much more, so the path stays on the vessel.
- A heap (priority queue) gives the cheapest pixel next. The path is traced back from the end pixel.

## Files

- `dijkstra_grid.py`: the program
- `image.jpg`: the retinal image, from the DRIVE data set
- `path.png`: the picture the program saves
