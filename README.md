# ME442-Final-Project
Robotic Bartender Using a Kinova Gen3 Lite

**McKayla Dockham** · Intro to Robotics, Fall 2026
Team: Jack Johnston, Charlie Kley, McKayla Dockham, Kalkidan Behailu

**My role: computer vision**

<p align="center">
  <img src="images/robot_pouring.png" alt="The Kinova Gen3 Lite pouring a red ingredient into the green mixing cup" width="320">
</p>

## Project overview

We built a robot bartender. A customer types an order in plain language, such as "an orange drink please." A small local language model matches the order to a recipe and reads it back for confirmation. Then the Kinova Gen3 Lite arm pours each colored ingredient (red, yellow or blue) into a green mixing cup, stirs it with a spoon, and returns to its starting pose. Orange is red + yellow, purple is red + blue, and green is blue + yellow.

We built and tested the full behavior in Gazebo with MoveIt 2 first, then moved it to the real arm. On the real arm, the robot made two different drinks successfully, twice each.

**Tech:** ROS 2, MoveIt 2, Gazebo, Python, OpenCV, NumPy, Intel RealSense D435i

## My contribution: computer vision

The vision system tells the arm where each ingredient bottle, the mixing cup and the spoon are on the table.

### In simulation

In Gazebo, I used a simulated RGB-D camera. The pipeline:

1. Applies HSV color masks to find each colored object.
2. Takes the median depth reading for each object.
3. Converts that point into the robot's `base_link` frame through TF.

<p align="center">
  <img src="images/gazebo_camera_view.png" alt="Simulated RGB-D camera view of the colored bottles in Gazebo" width="420">
</p>

### On the real arm

On the real robot, we used only the color stream from an overhead RealSense camera. Without a depth reading, I mapped image pixels onto the table plane with a **homography** calibrated from six black dots placed at known positions on the table paper.

- **Automatic calibration.** The course container's OpenCV had no GUI, so clicking calibration points by hand wasn't possible. Instead, I wrote a dot finder that does three things. It finds dark specks on the white paper, picks the six that best fit the expected 2 × 3 grid, and uses the drinks on their usual spots to tell left from right. It also saves a labeled picture so the result can be checked by eye. The calibration fits the dots to **under 2 mm** of error.
- **Correcting for the tilted camera.** Seen from an angle, the top of a bottle appears farther away than its base, so the center of the color blob gave a position several centimeters off. I instead take the blob pixels nearest the point directly under the camera (the bottle's bottom edge) and step one bottle radius farther out.
- **Robust detection.** I limited the search to the robot's work area so that people and objects around the table were ignored. I also took the median position over 10 frames, and searched for the gray spoon only near its expected spot, because gray is easily confused with shadows and the arm.
- **Debug tools.** `check` and `snap` commands, plus a debug mode, print every color blob and save tinted mask images. Most of the bugs I found (wrong color ranges, left/right flips, parallax) only became obvious once I could see annotated images.

<p align="center">
  <img src="images/realsense_detections.png" alt="RealSense frame with numbered calibration dots and each detected drink labeled with its table position" width="640">
  <br><em>Real RealSense frame: the six numbered calibration dots and each detected object with its estimated table position.</em>
</p>

## Challenges

- **Lighting.** The lab's dim, greenish light shifted the colors, so I retuned the HSV ranges from real camera frames.
- **Parallax.** The camera stand could not point straight down, so I added the bottom-edge correction described above.
- **Yellow.** The yellow paint on the PLA bottle was the hardest color to detect reliably, so for the final runs we pinned the yellow bottle to its taped spot.
- **Integration.** To absorb the remaining camera error, the team added an "arrange" step: before pouring, the arm picks up each drink from where the camera saw it and sets it down on an exact spot.

## What I'd improve

- Use a higher-quality RGB-D camera, mounted higher and pointing straight down to remove parallax.
- Print the bottles in solid colored filament instead of painting them, for more consistent detection.

## What I learned

- **Check what the sensor actually sees.** Saving annotated images and printing detected positions next to the expected taped spots was the fastest way to find errors.
- **Simulation helps, but hardware is different.** The simulated camera worked cleanly. Real lighting, camera tilt and paint introduced problems that only showed up in the lab.

## Code

The vision code is in the ROS 2 package `initial` (`ros2_ws/src/initial/initial/scripts/`):

| File | Purpose |
| --- | --- |
| `webcam_table.py` | Real-arm calibration (`find_dots`, `auto_calibrate`), pixel-to-table mapping (`TableMap`), detection (`find_drinks`, `median_positions`) and debug tools |
| `color_detection.py` | HSV color masks and blob detection |
| `drink_detector.py`, `drink_camera.py` | Simulated RGB-D pipeline: depth deprojection and TF to `base_link` |

Run the calibration and a detection check on the real camera:

```bash
python3 -m initial.scripts.webcam_table calibrate --camera 4
python3 -m initial.scripts.webcam_table check --camera 4 --debug
```
