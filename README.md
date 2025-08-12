# Quadruped Robot Trot Gait Simulation

This repository contains a Python script that simulates the **trot gait** of a quadruped robot using **matplotlib** for visualization. The simulation calculates the joint trajectories and visualizes the movement of the robot's legs in a 3D space, demonstrating the alternating diagonal leg movements characteristic of a trot. 🤖

-----

## Features

  * **Trot Gait Simulation:** The script accurately models the kinematic movements of a quadruped robot executing a trot.
  * **3D Visualization:** Utilizes matplotlib to render a **3D animated plot** of the robot's legs.
  * **Adjustable Parameters:** Easily modify key parameters such as leg length, stride length, and simulation time to experiment with different gaits.
  * **Clear and Commented Code:** The code is well-documented, making it easy to understand and adapt for other projects.

-----

## Getting Started

### Prerequisites

To run this simulation, you'll need the following Python libraries installed:

  * **numpy:** For numerical operations and array manipulation.
  * **matplotlib:** For creating the 3D animation.

You can install these using `pip`:

```bash
pip install numpy matplotlib
```

### Usage

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/your-username/quadruped-trot-gait-simulation.git
    cd quadruped-trot-gait-simulation
    ```
2.  **Run the Script:**
    ```bash
    python trot_gait_simulation.py
    ```

This will open a matplotlib window displaying the 3D animated trot simulation. You can close the window to terminate the script.

-----

## How it Works

The script models a simplified quadruped robot with four legs. It uses **kinematics** to define the position of each leg's end effector over time. The **trot gait** is achieved by creating synchronized, out-of-phase trajectories for the diagonal pairs of legs. For example, the front-left and rear-right legs move together, while the front-right and rear-left legs move together but are $180^\\circ$ out of phase. The simulation calculates the required joint angles to follow these trajectories and plots them in a 3D space, creating a visual representation of the trotting motion.

-----

## Contributing

Contributions are welcome\! If you have ideas for improvements, new features, or bug fixes, feel free to open an issue or submit a pull request.

-----

## License

This project is licensed under the **MIT License**. See the `LICENSE` file for details.
