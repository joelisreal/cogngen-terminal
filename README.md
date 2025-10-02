# CogNGen: A Hyperdimensional Predictive Processing Cognitive Architecture

This repository contains a Python implementation of the CogNGen (Cognitive Generalization) agent, a cognitive architecture based on the principles of predictive processing and hyperdimensional computing. The agent is designed for reinforcement learning tasks and is demonstrated here in various `minigrid` environments.

This implementation is based on the principles outlined in the following paper:

*   **MAZE LEARNING USING A HYPERDIMENSIONAL PREDICTIVE PROCESSING COGNITIVE ARCHITECTURE**
*   **Authors:** Alexander Ororbia and M. Alex Kelly
*   **Year:** 2022
*   **Link:** [https://arxiv.org/abs/2204.00619](https://arxiv.org/abs/2204.00619)

## Key Components

The architecture consists of several interconnected modules:

*   **`NGCCircuit`**: A Neural-Gated Cognitive (NGC) circuit that uses a modified Hebbian learning rule combined with the Adam optimizer for stable and efficient weight updates. This is used for both the procedural memory and motor control systems.
*   **`MINERVA2`**: A memory model used for both long-term and short-term episodic memory. It stores experiences as high-dimensional vectors (traces) and retrieves them based on cosine similarity, enabling associative recall and replay.
*   **`WorkingMemoryBuffer`**: A simple slot-based working memory system that allows the agent to hold and attend to specific pieces of information.
*   **`CogNGenAgent`**: The main agent class that integrates all the components. It handles perception, action selection (both external and internal), experience storage, and learning from both online experience and offline replay.

## Setup and Installation

To run this project, you'll need to set up a Python virtual environment and install the required dependencies.

1.  **Create a Virtual Environment:**
    Open your terminal and navigate to the project directory. Run the following command to create a virtual environment named `venv`:
    ```bash
    python -m venv venv
    ```

2.  **Activate the Virtual Environment:**
    *   On **Windows**:
        ```bash
        .\venv\Scripts\activate
        ```
    *   On **macOS and Linux**:
        ```bash
        source venv/bin/activate
        ```

3.  **Install Dependencies:**
    With the virtual environment activated, install the necessary libraries from the `requirements.txt` file:
    ```bash
    pip install -r requirements.txt
    ```

## How to Run

You can start training the agent by running the main script from your terminal:

```bash
python main.py
```

By default, the script will run the `MiniGrid-MemoryS7-v0` environment for 7000 episodes. Once training is complete, it will display plots showing the agent's performance, including episode rewards, lengths, and success rates.

## Testing Different Environments

You can test the agent in various `minigrid` environments. To change the environment, modify the following line in the `main` function at the bottom of the script:

```python
env = gymnasium.make('MiniGrid-MemoryS7-v0', render_mode=None)
```

Replace `'MiniGrid-MemoryS7-v0'` with one of the following recommended environments:

*   `MiniGrid-Empty-Random-6x6-v0`
*   `MiniGrid-DoorKey-6x6-v0`
*   `MiniGrid-Unlock-v0`
*   `MiniGrid-MultiRoom-N3-S4-v0`
*   `MiniGrid-MemoryS7-v0`

For a full list of available environments and their descriptions, you can visit the official MiniGrid documentation: [https://minigrid.farama.org/environments/minigrid/](https://minigrid.farama.org/environments/minigrid/)

## Debugging

The code includes several commented-out `print` statements for debugging purposes. These can be found in the `CogNGenAgent` class method `update_from_experience`.

If you uncomment these lines, the agent will produce a very large amount of output detailing its internal state, weight norms, and TD errors at each step. To manage this, it is highly recommended to redirect the output to a log file.

**To enable and log debug output:**

1.  Uncomment the desired `print` statements within the agent's code.
2.  Run the script from your terminal and redirect the output to a file like so:

    ```bash
    python main.py > training_output.log
    ```

This will create a file named `training_output.log` in your project directory containing all the printed debug information, which you can then analyze without cluttering your terminal.