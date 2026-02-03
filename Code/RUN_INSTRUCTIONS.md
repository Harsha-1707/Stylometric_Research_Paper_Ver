# How to Run the Writing Style Classification UI

This guide explains how to set up and run the Gradio-based User Interface for the project.

## Prerequisites

- **Python 3.8 or higher** installed on your system.

## Setup Instructions

1.  **Navigate to the Code Directory**:
    Open your terminal or command prompt and change your directory to the `Code` folder where the scripts are located.

    ```bash
    cd Code
    ```

2.  **Install Dependencies**:
    Install the required Python packages using `requirements.txt`.

    ```bash
    pip install -r requirements.txt
    ```

    _Includes: `gradio`, `pandas`, `seaborn`, `nltk`, `scikit-learn`, `matplotlib`_

3.  **Run the Application**:
    Execute the `gradio_app.py` script.

    ```bash
    python gradio_app.py
    ```

4.  **Access the UI**:
    After running the command, you will see a local URL in the terminal (usually `http://127.0.0.1:7860`). Open this link in your web browser.

## Features & Usage

### 📊 Dashboard

- **Upload File**: Select your text file (`.txt`).
- **Elbow Plot**: Helps identify the optimal number of clusters.
- **PCA Plot**: Visualizes the different writing styles in 2D space.

### 📈 Style Evolution

- View how readability and word length change throughout the text chunks.

### 🧠 Deep Analysis

- **Check Accuracy**: Calculates Silhouette Score to evaluate how distinct the styles are.
- **Check Similarity**: Displays a heatmap showing how similar the identified clusters are to each other.

### 🔢 Raw Data

- View and export the calculated stylometric features in a table format.

## Troubleshooting

- **Missing NLTK Data**: The app attempts to download necessary NLTK data automatically.
- **"Not enough text chunks"**: Try reducing the **Window Size** or **Step Size** in the Advanced Settings if your file is short.
