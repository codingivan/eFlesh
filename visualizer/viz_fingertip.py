#!/usr/bin/env python

import time
import numpy as np
import os
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
import glob
import pygame
import platform
import matplotlib.pyplot as plt
from reskin_sensor import ReSkinProcess

def eflesh_plot_axes(values):
    """Match viz_eflesh.py's active black-board display transform (stream order)."""
    data = np.asarray(values, dtype=float).reshape(5, 3).copy()
    angles = [-np.pi / 2, -np.pi / 2, np.pi, np.pi / 2, 0.0]
    data[:, :2] *= -1
    for index, angle in enumerate(angles):
        rotation = np.array([
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ])
        data[index, :2] = rotation @ data[index, :2]
    # Rotate the transformed readings 180 degrees about Y.
    data[:, 0] *= -1
    data[:, 2] *= -1
    return data.ravel()

def get_val_port(provided_port):
    if provided_port:
        return provided_port  # Let the serial library validate COM ports.

    os_name = platform.system()
    candidates = []

    candidates = glob.glob("/dev/ttyACM*") if os_name == "Linux" else glob.glob("/dev/cu.usbmodem*") if os_name == "Darwin" else (print("Specify the port manually.") and exit(1))

    if len(candidates) > 1:
        prioritized_ports = ["/dev/ttyACM0", "/dev/cu.usbmodem101"]
        for port in prioritized_ports:
            if port in candidates:
                return port
        return candidates[0]
    elif len(candidates) == 1:
        return candidates[0]
    else:
        print("Error: No valid ports detected. Please specify the port manually.")
        exit(1)

def plot_visualizer(port, baudrate=9600, runtime=180, num_mags=5, record=True):
    """
    Real-time rolling plot visualizer
    """
    sensor_stream = ReSkinProcess(
        num_mags=num_mags,
        port=port,
        baudrate=baudrate,
        temp_filtered=True,
    )
    sensor_stream.start()
    time.sleep(0.1)

    def get_baseline():
        print("Waiting for sensor readings. Leave the fingertip unloaded...")
        samples = []
        last_count = sensor_stream.sample_cnt
        deadline = time.monotonic() + 15
        while len(samples) < 5:
            if not sensor_stream.is_alive():
                raise RuntimeError(
                    "Sensor process stopped. Check COM3 and the errors above."
                )
            if time.monotonic() > deadline:
                raise RuntimeError(
                    "No valid baseline received within 15 seconds."
                )
            count = sensor_stream.sample_cnt
            if count != last_count:
                last_count = count
                values = np.asarray(
                    sensor_stream.last_reading.data,
                    dtype=float,
                )

                if (
                    values.shape == (3 * num_mags,)
                    and np.all(np.isfinite(values))
                ):
                    samples.append(values)
            time.sleep(0.01)
        baseline = np.mean(samples, axis=0)
        print("Baseline ready:", baseline)
        return baseline
    time.sleep(0.4)
    baseline = get_baseline()

    plt.ion()
    fig, axes = plt.subplots(num_mags, 1, figsize=(10, 12), sharex=True)
    axes = np.atleast_1d(axes)
    # Match the analytical simulator's order using physical sensor locations.
    sensor_order = [0, 3, 4, 1, 2] if num_mags == 5 else list(range(num_mags))
    sensor_names = ["Middle", "Top", "Bottom", "Left", "Right"] if num_mags == 5 else [f"Sensor {i}" for i in range(num_mags)]
    lines = []
    for sensor_index, ax in enumerate(axes):
        sensor_lines = []
        for label, colour in zip(("Bx", "By", "Bz"), ("r", "g", "b")):
            line, = ax.plot([], [], label=label, color=colour)
            sensor_lines.append(line)
        lines.append(sensor_lines)
        ax.set_title(sensor_names[sensor_index])
        ax.set_ylabel("Field change (uT)")
        ax.grid(True)
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()

    time_data = []
    field_data = []

    if record:
        filename = f"logs/{time.strftime('%Y-%m-%d')}/run_{time.strftime('%H-%M-%S')}.txt"
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        recorded_data = []

    start_time = time.time()

    try:
        while time.time() - start_time < runtime and plt.fignum_exists(fig.number):
            sensor_data = sensor_stream.get_data(num_samples=1)
            if not sensor_data:
                plt.pause(0.01)
                continue

            current_time = time.time() - start_time
            time_data.append(current_time)

            fig.canvas.flush_events()
            if plt.waitforbuttonpress(timeout=0.001):
                if plt.get_current_fig_manager().toolbar.mode == '':
                    print("Subtracting baseline")
                    baseline = get_baseline()

            if sensor_data:
                data = np.array(sensor_data[0].data) - baseline
                if num_mags == 5:
                    data = eflesh_plot_axes(data)
            field_data.append(data.reshape(num_mags, 3))

            if record:
                recorded_data.append([current_time] + data.tolist())

            window_size = 10
            while time_data and (time_data[-1] - time_data[0]) > window_size:
                time_data.pop(0)
                field_data.pop(0)

            values = np.asarray(field_data)
            for sensor_index, ax in enumerate(axes):
                for component, line in enumerate(lines[sensor_index]):
                    line.set_data(time_data, values[:, sensor_order[sensor_index], component])
                ax.relim()
                ax.autoscale_view(scalex=False, scaley=True)

            axes[-1].set_xlim(max(0, current_time - window_size), max(1, current_time))

            fig.canvas.draw()

    except KeyboardInterrupt:
        print("\nSaving data...")

    finally:
        sensor_stream.pause_streaming()
        sensor_stream.join()

        if record and 'recorded_data' in locals() and recorded_data:
            np.savetxt(filename, np.array(recorded_data), header=",".join(["Time"] + [f"B{axis}{i}" for i in range(num_mags) for axis in "xyz"]), delimiter=",")
            print(f"Recorded data saved to {filename}")
        else:
            print("No data recorded or saved.")

def graphic_visualizer(port, baudrate, num_mags=1, scaling=7.0, runtime=180, record=True):
    """
    Glove visualizer for a single magnetometer (thumb only).
    """
    pygame.init()
    window_width, window_height = 720, 1080
    window = pygame.display.set_mode((window_width, window_height), pygame.SRCALPHA)
    filename = f"logs/{time.strftime('%Y-%m-%d')}/run_{time.strftime('%H-%M-%S')}.txt"
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    pygame.display.set_caption("Graphic Visualization")

    dir_path = os.path.dirname(os.path.realpath(__file__))
    glove_image_path = os.path.join(dir_path, "ruka_eflesh.png")
    glove_image = pygame.image.load(glove_image_path)
    glove_image = pygame.transform.scale(glove_image, (window_width, window_height))

    # Update chip locations and rotations for a single sensor (thumb)
    chip_locations = np.array([
        [437, 93],  # Thumb location
    ])
    chip_xy_rotations = np.array([3 * np.pi / 2])  # Thumb rotation

    sensor_stream = ReSkinProcess(
        num_mags=num_mags,
        port=port,
        baudrate=baudrate,
        temp_filtered=True,
    )
    sensor_stream.start()

    def get_baseline():
        baseline_data = sensor_stream.get_data(num_samples=5)
        return np.mean([reading.data for reading in baseline_data], axis=0)

    time.sleep(0.4)
    baseline = get_baseline()
    running = True
    all_data = []
    clock = pygame.time.Clock()
    start_time = time.time()

    try:
        while running:
            window.fill((255, 255, 255))
            flipped_glove_image = pygame.transform.flip(glove_image, True, False)
            window.blit(glove_image, (0, 0))

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                if event.type == pygame.MOUSEBUTTONDOWN:
                    x, y = pygame.mouse.get_pos()
                    print(f"Mouse clicked at ({x}, {y})")
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_b:
                        baseline = get_baseline()

            if time.time() - start_time > runtime:
                running = False
                break

            sensor_data = sensor_stream.get_data(num_samples=1)
            if sensor_data:
                data = np.array(sensor_data[0].data) - baseline
                all_data.append(data)

                # Visualize the thumb sensor data
                for idx, chip_location in enumerate(chip_locations):
                    # Magnitude as red circles
                    data_magnitude = np.linalg.norm(data[idx * 3:(idx + 1) * 3]) / scaling
                    pygame.draw.circle(window, (255, 83, 72), chip_location, int(data_magnitude))

                    # Shear forces as green arrows
                    arrow_start = chip_location
                    rotation_mat = np.array([
                        [np.cos(chip_xy_rotations[idx]), -np.sin(chip_xy_rotations[idx])],
                        [np.sin(chip_xy_rotations[idx]), np.cos(chip_xy_rotations[idx])]
                    ])
                    data_xy = np.dot(rotation_mat, data[idx * 3: idx * 3 + 2])
                    data_xy[0] = -data_xy[0]
                    arrow_end = (
                        chip_location[0] + data_xy[0] / scaling,
                        chip_location[1] + data_xy[1] / scaling,
                    )
                    pygame.draw.line(window, (0, 255, 0), arrow_start, arrow_end, 2)

            pygame.display.flip()
            clock.tick(60)

    except KeyboardInterrupt:
        print("\nExiting visualization...")

    finally:
        pygame.quit()
        sensor_stream.pause_streaming()
        sensor_stream.join()
        if record and all_data:
            np.savetxt(filename, np.array(all_data))
            print(f"Data saved to {filename}")
        else:
            print("No data recorded to save.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Glove Visualization")
    parser.add_argument("-p", "--port", type=str, default=None, help="Serial port to connect to (e.g., /dev/ttyACM0 or /dev/cu.usbmodem101)")
    parser.add_argument("-v", "--viz_mode", type=str, default="graphic", help="Visualization mode (graphic or plot)")
    parser.add_argument("-b", "--baudrate", type=int, default=115200, help="Baud rate for serial communication")
    parser.add_argument("-r", "--runtime", type=int, default=180, help="Runtime for visualization (seconds)")
    args = parser.parse_args()

    port = get_val_port(args.port)

    print(f"Using port: {port}")

    if args.viz_mode == "graphic":
        graphic_visualizer(port, baudrate=args.baudrate, runtime=args.runtime)
    elif args.viz_mode == "plot":
        plot_visualizer(port, baudrate=args.baudrate, runtime=args.runtime)
