import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# --- Robot Parameters ---
# Link lengths for a single 3R planar leg
# These lengths are crucial for the Inverse Kinematics calculations.
L1 = 0.3  # Thigh length (Hip to Knee) in meters
L2 = 0.3  # Shin length (Knee to Ankle) in meters
L3 = 0.1  # Foot length (Ankle to Foot Tip) in meters

# Dimensions for a simplified robot body visualization
body_width = 0.2  # Width of the robot body rectangle in meters
body_length = 0.4  # Length of the robot body rectangle in meters

# Hip attachment points relative to the robot's center.
# Assuming the robot body center is at (0,0) in the plot's coordinate system.
hip_positions = {
    "FR": np.array([body_length / 2, -body_width / 2]),  # Front Right hip offset
    "FL": np.array([body_length / 2, body_width / 2]),  # Front Left hip offset
    "RR": np.array([-body_length / 2, -body_width / 2]),  # Rear Right hip offset
    "RL": np.array([-body_length / 2, body_width / 2]),  # Rear Left hip offset
}

# --- Trot Gait Parameters ---
step_length = 0.2  # Total horizontal distance the foot travels during swing phase (meters)
step_height = 0.1  # Maximum vertical height the foot lifts during swing phase (meters)
cycle_duration = 1.0  # Duration of one full gait cycle in seconds
num_frames = 100  # Number of frames for the animation; higher for smoother motion
foot_orientation = 0  # Desired orientation (angle) of the foot relative to horizontal (radians).


# 0 radians means the foot is parallel to the ground.

# --- Inverse Kinematics Function for a 3R Planar Leg ---
def calculate_ik(x_foot, y_foot, phi_foot, L1, L2, L3):
    """
    Calculates the inverse kinematics for a 3R planar leg.
    Given a target foot tip position (x_foot, y_foot) relative to the hip,
    and a desired foot orientation (phi_foot) relative to the horizontal,
    this function returns the joint angles (theta1, theta2, theta3).

    Args:
        x_foot (float): Desired x-coordinate of the foot tip relative to the hip.
        y_foot (float): Desired y-coordinate of the foot tip relative to the hip.
        phi_foot (float): Desired orientation (angle) of the foot relative to horizontal (radians).
        L1 (float): Length of the first link (hip to knee).
        L2 (float): Length of the second link (knee to ankle).
        L3 (float): Length of the third link (ankle to foot tip).

    Returns:
        tuple: (theta1, theta2, theta3) in radians, or (None, None, None) if the target is unreachable.
    """
    # 1. Calculate Ankle Position (x_ankle, y_ankle)
    # The ankle joint is L3 distance from the foot tip. We project back from the foot tip
    # along the desired foot orientation (phi_foot) to find the ankle's required position.
    x_ankle = x_foot - L3 * np.cos(phi_foot)
    y_ankle = y_foot - L3 * np.sin(phi_foot)

    # 2. Solve for theta1 and theta2 for the 2R arm (L1, L2) reaching (x_ankle, y_ankle)
    # This is a standard 2R inverse kinematics problem, solving for the hip (theta1) and knee (theta2) angles.
    dist_sq = x_ankle ** 2 + y_ankle ** 2  # Squared distance from hip to ankle target

    # Check if the ankle target is physically reachable by the first two links (L1 and L2).
    # It must be within a circle with radius (L1 + L2) and outside a circle with radius |L1 - L2|.
    if dist_sq > (L1 + L2) ** 2 or dist_sq < (L1 - L2) ** 2:
        # If the distance is outside the reachable range, the target is unreachable.
        return None, None, None

        # Calculate cosine of theta2 (knee angle) using the law of cosines.
    cos_theta2 = (dist_sq - L1 ** 2 - L2 ** 2) / (2 * L1 * L2)

    # Clip cos_theta2 to ensure it stays within [-1, 1] range due to potential floating point inaccuracies.
    cos_theta2 = np.clip(cos_theta2, -1.0, 1.0)

    # There are two possible solutions for theta2 (often called "elbow up" or "elbow down").
    # For a robot leg, the "elbow down" configuration (knee bent inwards/downwards) is typically desired for stability.
    theta2 = np.arctan2(-np.sqrt(1 - cos_theta2 ** 2), cos_theta2)

    # Calculate theta1 (hip angle) using the atan2 function to correctly handle all quadrants.
    # This involves the angle of the ankle point relative to the hip, and the contribution of the second link.
    k1 = L1 + L2 * np.cos(theta2)
    k2 = L2 * np.sin(theta2)
    theta1 = np.arctan2(y_ankle, x_ankle) - np.arctan2(k2, k1)

    # 3. Solve for theta3 (ankle angle)
    # Based on the orientation equation from forward kinematics: phi_foot = theta1 + theta2 + theta3.
    # Therefore, theta3 = phi_foot - theta1 - theta2.
    theta3 = phi_foot - theta1 - theta2

    return theta1, theta2, theta3


# --- Trot Gait Trajectory Generation ---
def generate_trot_trajectory(step_length, step_height, cycle_duration, num_frames, L1, L2, L3):
    """
    Generates foot tip trajectories for a trot gait cycle for each leg.
    The trajectories are calculated relative to each leg's hip attachment point.
    Motion is primarily along the x-axis (forward/backward relative to hip) and
    y-axis for vertical (up/down).

    Args:
        step_length (float): The total horizontal distance the foot travels during one phase.
        step_height (float): The maximum vertical lift of the foot during swing.
        cycle_duration (float): The total time for one full gait cycle.
        num_frames (int): The number of discrete points (frames) in the trajectory.
        L1 (float), L2 (float), L3 (float): Link lengths, used to determine a suitable
                                             initial standing height for the foot.

    Returns:
        dict: A dictionary where keys are leg names (e.g., "FR", "FL") and values are
              lists of (x, y) coordinates for the foot tip for each frame,
              relative to the leg's hip.
    """
    trajectories = {leg_name: [] for leg_name in hip_positions.keys()}

    # Generate an array of time points evenly spaced throughout the gait cycle.
    time_points = np.linspace(0, cycle_duration, num_frames, endpoint=False)

    # The gait cycle is divided into two phases: swing (leg lifted) and stance (leg on ground).
    half_cycle_duration = cycle_duration / 2

    # Determine a suitable nominal standing height (y_base) for the foot relative to the hip.
    # This height should allow the leg to be in a comfortable, slightly bent position
    # and be reachable by the IK solver throughout the gait.
    y_base = -(L1 + L2) * 0.75  # Example: Approximately 75% of combined thigh+shin length below hip

    for t in time_points:
        # The trot gait involves two diagonal pairs of legs moving 180 degrees out of phase:
        # Pair 1: Front Right (FR) and Rear Left (RL)
        # Pair 2: Front Left (FL) and Rear Right (RR)

        # --- Handle FR and RL legs ---
        # These legs are in the swing phase for the first half of the cycle, then stance for the second half.
        if t < half_cycle_duration:
            # Swing phase: Foot lifts and moves forward.
            # Normalized time for this phase (ranges from 0 to 1).
            t_norm_phase = t / half_cycle_duration

            # X-trajectory: Linearly moves from -step_length/2 (rear of stride) to step_length/2 (front of stride).
            x_rel_curr = -step_length / 2 + step_length * t_norm_phase
            # Y-trajectory: Follows a sinusoidal path for lifting and lowering the foot smoothly.
            y_rel_curr = y_base + step_height * np.sin(np.pi * t_norm_phase)
        else:
            # Stance phase: Foot is on the ground, moving backward relative to the robot's body.
            # Normalized time for this phase (ranges from 0 to 1).
            t_norm_phase = (t - half_cycle_duration) / half_cycle_duration

            # X-trajectory: Linearly moves from step_length/2 to -step_length/2.
            x_rel_curr = step_length / 2 - step_length * t_norm_phase
            # Y-trajectory: Foot remains at the base height (on the ground).
            y_rel_curr = y_base

        trajectories["FR"].append((x_rel_curr, y_rel_curr))
        trajectories["RL"].append((x_rel_curr, y_rel_curr))  # Rear Left leg follows the same trajectory as Front Right.

        # --- Handle FL and RR legs ---
        # These legs are offset by half a cycle. When FR/RL are in swing, FL/RR are in stance, and vice-versa.
        t_offset = (t + half_cycle_duration) % cycle_duration  # Calculate the effective time for the second pair.

        if t_offset < half_cycle_duration:
            # Swing phase for FL/RR
            t_norm_phase = t_offset / half_cycle_duration
            x_rel_curr = -step_length / 2 + step_length * t_norm_phase
            y_rel_curr = y_base + step_height * np.sin(np.pi * t_norm_phase)
        else:
            # Stance phase for FL/RR
            t_norm_phase = (t_offset - half_cycle_duration) / half_cycle_duration
            x_rel_curr = step_length / 2 - step_length * t_norm_phase
            y_rel_curr = y_base

        trajectories["FL"].append((x_rel_curr, y_rel_curr))
        trajectories["RR"].append((x_rel_curr, y_rel_curr))  # Rear Right leg follows the same trajectory as Front Left.

    return trajectories


# --- Matplotlib Animation Setup ---
def animate_robot_trot():
    """
    Simulates the robot's trot gait using Matplotlib.
    This function sets up the plot, draws the robot body and legs,
    and then animates their movement based on the generated trajectories.
    """
    fig, ax = plt.subplots(figsize=(10, 8))  # Create a figure and an axes object for plotting.
    ax.set_aspect('equal')  # Important: Ensures that units on the x and y axes have the same scale,
    # preventing distortion of the robot's geometry.
    ax.grid(True)  # Add a grid to the plot for better spatial reference.

    # Set appropriate plot limits to ensure all possible leg positions and the robot body are visible.
    max_leg_reach = L1 + L2 + L3  # Maximum possible extension of a single leg
    x_lim_padding = step_length / 2 + 0.1  # Additional padding for foot movement range
    y_lim_padding = 0.1  # Additional padding for vertical clearance

    x_min = -(body_length / 2 + max_leg_reach + x_lim_padding)
    x_max = (body_length / 2 + max_leg_reach + x_lim_padding)
    y_min = -(max_leg_reach + y_lim_padding)  # Max downward reach of any leg
    y_max = body_width / 2 + y_lim_padding  # Top of the body plus some margin

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("X (m)")  # Label for the x-axis
    ax.set_ylabel("Y (m)")  # Label for the y-axis
    ax.set_title("Spot Robot Trot Gait Simulation")  # Title of the plot

    # Visualize the robot body as a simple rectangle.
    # The rectangle is drawn from its bottom-left corner relative to the plot origin.
    body_patch = plt.Rectangle((-body_length / 2, -body_width / 2), body_length, body_width,
                               fc='lightgray', ec='black', lw=2,
                               zorder=1)  # fc=facecolor, ec=edgecolor, lw=linewidth, zorder=drawing order
    ax.add_patch(body_patch)  # Add the rectangle to the plot axes.

    # Initialize lines and points for each leg for animation.
    leg_lines = {}  # Dictionary to store the line objects for each leg's links.
    joint_points = {}  # Dictionary to store the point objects for each leg's joints.
    foot_trajectories_plot = {}  # Dictionary to store the plot objects for tracing foot paths.

    # Generate all foot trajectories beforehand using the defined gait parameters.
    all_foot_trajectories = generate_trot_trajectory(step_length, step_height, cycle_duration, num_frames, L1, L2, L3)

    # Setup initial plots for each leg (they will be updated in the `update` function).
    for leg_name, hip_pos_offset in hip_positions.items():
        # Line for the links (hip-knee, knee-ankle, ankle-foot).
        # Initialize with empty data; data will be set dynamically during animation.
        line, = ax.plot([], [], 'o-', lw=2, markersize=8, label=leg_name, alpha=0.8)
        leg_lines[leg_name] = line

        # Points for the joints (hip, knee, ankle, foot tip).
        points, = ax.plot([], [], 'o', color='red', markersize=5, zorder=3)
        joint_points[leg_name] = points

        # Trace for the foot tip's path over time (will show a trailing path).
        foot_trace, = ax.plot([], [], ':', color=line.get_color(), alpha=0.5, lw=1)
        foot_trajectories_plot[leg_name] = foot_trace

    def update(frame):
        """
        Update function for the animation, called for each frame.
        Calculates leg joint positions based on the current frame's trajectory and updates the plots.
        """
        # For simplicity in this simulation, the robot body remains fixed relative to the plot axes.
        # In a more complex simulation, `current_robot_x_offset` would change to simulate forward progress.
        current_robot_x_offset = 0

        # Iterate through each leg to update its position for the current frame.
        for leg_name, hip_pos_offset in hip_positions.items():
            # Get the desired foot tip position for the current frame, relative to the leg's hip.
            x_target_rel_hip, y_target_rel_hip = all_foot_trajectories[leg_name][frame]

            # Calculate Inverse Kinematics to get the required joint angles for the target foot position.
            theta1, theta2, theta3 = calculate_ik(x_target_rel_hip, y_target_rel_hip,
                                                  foot_orientation, L1, L2, L3)

            if theta1 is None:  # If IK returns None, it means the target position is unreachable.
                print(
                    f"IK failed for {leg_name} at frame {frame}. Target: ({x_target_rel_hip:.2f}, {y_target_rel_hip:.2f})")
                # In case of failure, hide the leg for this frame to indicate it's not in a valid state.
                leg_lines[leg_name].set_data([], [])
                joint_points[leg_name].set_data([], [])
                continue  # Skip updating this leg for the current frame.

            # Calculate the absolute coordinates of the hip, knee, ankle, and foot tip.
            # These coordinates are relative to the plot's origin (0,0).
            hip_x_abs = hip_pos_offset[0] + current_robot_x_offset
            hip_y_abs = hip_pos_offset[1]

            # Knee position: relative to hip + L1 rotated by theta1
            knee_x_abs = hip_x_abs + L1 * np.cos(theta1)
            knee_y_abs = hip_y_abs + L1 * np.sin(theta1)

            # Ankle position: relative to knee + L2 rotated by (theta1 + theta2)
            ankle_x_abs = knee_x_abs + L2 * np.cos(theta1 + theta2)
            ankle_y_abs = knee_y_abs + L2 * np.sin(theta1 + theta2)

            # Foot tip position: relative to ankle + L3 rotated by (theta1 + theta2 + theta3)
            # This should ideally match the initial (x_target_rel_hip, y_target_rel_hip) after conversion to absolute.
            foot_x_abs = ankle_x_abs + L3 * np.cos(theta1 + theta2 + theta3)
            foot_y_abs = ankle_y_abs + L3 * np.sin(theta1 + theta2 + theta3)

            # Update the line data for the leg links (hip-knee, knee-ankle, ankle-foot).
            x_data = [hip_x_abs, knee_x_abs, ankle_x_abs, foot_x_abs]
            y_data = [hip_y_abs, knee_y_abs, ankle_y_abs, foot_y_abs]

            leg_lines[leg_name].set_data(x_data, y_data)
            joint_points[leg_name].set_data(x_data, y_data)

            # Update the foot trajectory trace to show the path of the foot tip.
            trace_x, trace_y = foot_trajectories_plot[leg_name].get_data()
            trace_x = list(trace_x)  # Convert to list to append new data
            trace_y = list(trace_y)

            # Add the current absolute foot position to the trace.
            trace_x.append(foot_x_abs)
            trace_y.append(foot_y_abs)

            # Keep the trace length visually manageable (e.g., show only the last 20 frames of the path).
            trace_length = 20
            if len(trace_x) > trace_length:
                trace_x = trace_x[-trace_length:]
                trace_y = trace_y[-trace_length:]

            foot_trajectories_plot[leg_name].set_data(trace_x, trace_y)

        # Return all modified artists for Matplotlib's blitting optimization.
        # Blitting helps to update only the changed parts of the plot, making animation faster.
        return (list(leg_lines.values()) +
                list(joint_points.values()) +
                list(foot_trajectories_plot.values()) +
                [body_patch])

    # Create the animation using FuncAnimation.
    # `fig`: The figure to animate.
    # `update`: The function that updates the plot for each frame.
    # `frames`: The total number of frames in the animation.
    # `blit=True`: Use blitting for performance.
    # `interval`: Delay between frames in milliseconds. Calculated to match `cycle_duration`.
    # `repeat=True`: The animation will loop continuously.
    ani = FuncAnimation(fig, update, frames=num_frames,
                        blit=True, interval=cycle_duration / num_frames * 1000, repeat=True)

    # Display the plot window.
    plt.show()


# --- Main execution block ---
# This ensures that animate_robot_trot() is called only when the script is executed directly.
if __name__ == "__main__":
    animate_robot_trot()

