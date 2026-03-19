import numpy as np
import matplotlib.pyplot as plt
from src.lie_algebra import SO3
import argparse

def load_orientation_data(file_path):
    """Load and convert orientation data from an .npy file."""
    data = np.load(file_path)
    return data

def plot_orientation_comparison(file1, file2, output_path, gt_file=None, raw_file=None):
    """Compare orientation results from two models and plot them."""
    # Load data
    orientation1 = load_orientation_data(file1)
    orientation2 = load_orientation_data(file2)

    orientation_gt = load_orientation_data(gt_file) if gt_file else None
    orientation_raw = load_orientation_data(raw_file)

    # Generate time axis
    N = min(len(orientation1), len(orientation2))
    time = np.linspace(0, N, N)

    # Plot orientations
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    labels = ['Roll', 'Pitch', 'Yaw']

    for i in range(3):
        axs[i].plot(time, orientation1[:N, i], label='TCN Attention', color='green')
        axs[i].plot(time, orientation2[:N, i], label='Gyro-net', color='orange')
        if orientation_gt is not None:
            axs[i].plot(time, orientation_gt[:N, i], label='Ground Truth', color='black', linestyle='dashed')
        axs[i].plot(time, orientation_raw[:N, i], label='Raw Data', color='red')
        axs[i].set_ylabel(f'{labels[i]} (deg)')
        axs[i].grid()
    
    axs[0].legend()
    axs[0].set_ylim([-40, 40])
    axs[1].set_ylim([-40, 40])
    axs[-1].set_xlabel('Time (s)')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.show()

def plot_orientation_error(file1, file2, output_path, gt_file=None, raw_file=None):
    """Plot orientation error between models, raw data, and ground truth."""
    # Load data
    orientation1 = load_orientation_data(file1)
    orientation2 = load_orientation_data(file2)
    orientation_gt = load_orientation_data(gt_file) if gt_file else None
    orientation_raw = load_orientation_data(raw_file) if raw_file else None

    if orientation_gt is None:
        raise ValueError("Ground truth file is required to compute orientation error.")

    # Truncate all arrays to the same length
    N = min(len(orientation1), len(orientation2), len(orientation_gt), len(orientation_raw) if orientation_raw is not None else float('inf'))
    orientation1 = orientation1[:N]
    orientation2 = orientation2[:N]
    orientation_gt = orientation_gt[:N]
    if orientation_raw is not None:
        orientation_raw = orientation_raw[:N]

    # Compute errors
    error1 = orientation1 - orientation_gt
    error2 = orientation2 - orientation_gt
    error_raw = orientation_raw - orientation_gt if orientation_raw is not None else None

    # Generate time axis
    time = np.linspace(0, N, N)

    # Plot orientation errors
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    labels = ['Roll Error', 'Pitch Error', 'Yaw Error']

    for i in range(3):
        axs[i].plot(time, error1[:, i], label='TCN Attention error', color='green')
        axs[i].plot(time, error2[:, i], label='Gyro-net error', color='orange', linestyle='--')
        if error_raw is not None:
            axs[i].plot(time, error_raw[:, i], label='Raw error', color='red')
        axs[i].set_ylabel(f'{labels[i]} (deg)')
        axs[i].grid()
        axs[i].set_ylim([-20, 20])

    # Add legend only to the first subplot
    axs[0].legend()
    axs[-1].set_xlabel('Time (s)')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.show()

def plot_error_distribution(file_path, output_path, bins=50):
    """Plot the distribution of errors as a histogram, ignoring errors > 50.

    Args:
        file_path (str): Path to the .npy file containing error values (e.g., roll, pitch, yaw errors).
        output_path (str): Path to save the histogram plot.
        bins (int): Number of bins for the histogram.
    """
    # Load errors from the .npy file and filter errors > 50
    errors = np.load(file_path)
    errors = errors[np.abs(errors) <= 15]

    # Flatten the errors array to compute the distribution
    flattened_errors = errors.flatten()

    # Plot histogram
    plt.figure(figsize=(6, 8))
    plt.hist(flattened_errors, bins=bins, color='blue', alpha=0.7, edgecolor='black')
    plt.xlabel('Error (degrees)')
    plt.ylabel('Frequency')
    plt.title('Error Distribution (Errors <= 15)')
    plt.ylim(0, 3000)  # Set y-axis limit to 2000
    plt.grid(True)

    # Save and show the plot
    plt.tight_layout()
    plt.savefig(output_path)
    plt.show()

def plot_error_cdf(file1, file2, output_path):
    """Plot the cumulative distribution function (CDF) of absolute errors for two files in one plot, ignoring errors > 15.

    Args:
        file1 (str): Path to the first .npy file.
        file2 (str): Path to the second .npy file.
        output_path (str): Path to save the CDF plot.
    """
    # Load errors from the .npy files and filter errors > 15
    errors1 = np.abs(np.load(file1).flatten())
    errors1 = errors1[errors1 <= 15]

    errors2 = np.abs(np.load(file2).flatten())
    errors2 = errors2[errors2 <= 15]

    # Sort absolute errors to compute the CDF
    sorted_errors1 = np.sort(errors1)
    sorted_errors2 = np.sort(errors2)

    cdf1 = np.linspace(0, 1, len(sorted_errors1))
    cdf2 = np.linspace(0, 1, len(sorted_errors2))

    # Plot CDFs
    plt.figure(figsize=(8, 6))
    plt.plot(sorted_errors1, cdf1, color='green', label='TCN Attention')
    plt.plot(sorted_errors2, cdf2, color='orange', label='Gyro-net')

    plt.xlabel('Absolute Error (degrees)')
    plt.ylabel('Cumulative Probability')
    plt.title('Error CDF (Errors <= 15)')
    plt.grid(True)
    plt.legend()

    # Save and show the plot
    plt.tight_layout()
    plt.savefig(output_path)
    plt.show()

def main():
    parser = argparse.ArgumentParser(description="Compare orientation results from two models.")
    parser.add_argument('--file1', type=str, required=True, help="Path to the TCN Attention file.")
    parser.add_argument('--file2', type=str, required=True, help="Path to the Gyro-net file.")

    parser.add_argument('--gt_file', type=str, help="Path to the ground truth results file.")
    parser.add_argument('--raw_file', type=str, help="Path to the raw data file.")

    parser.add_argument('--orientation_output', type=str, required=True, help="Path to save the comparison plot.")
    parser.add_argument('--error_output', type=str, help="Path to save the orientation error plot.")
    parser.add_argument('--error_distribution_output', type=str, required=True, help="Base path to save the error distribution plots.")
    parser.add_argument('--error_cdf_output', type=str, required=True, help="Path to save the error CDF plot.")

    args = parser.parse_args()

    # Plot orientation comparison
    plot_orientation_comparison(args.file1, args.file2, args.orientation_output, args.gt_file, args.raw_file)

    # Plot orientation error if ground truth is provided and error_output is specified
    if args.gt_file and args.error_output:
        plot_orientation_error(args.file1, args.file2, args.error_output, args.gt_file, args.raw_file)

    # Plot error distribution for each file
    plot_error_distribution(args.file1, f"{args.error_distribution_output}_TCN_SE.png")
    plot_error_distribution(args.file2, f"{args.error_distribution_output}_Gyro_net.png")

    # Plot error CDF for all files
    plot_error_cdf(args.file1, args.file2, args.error_cdf_output)
if __name__ == "__main__":
    main()
 
    # Example usage:
    # python compare_orientations.py \
    #     --file1 results/TUM/TCN_OFF_2026_01_07_17_54_38/dataset-room6/net_rpys.npy \
    #     --file2 results/TUM/2026_01_07_16_01_43/dataset-room6/net_rpys.npy \
    #     --file3 results/TUM/mark_2025_12_07_21_38_25/dataset-room6/net_rpys.npy \
    #     --gt_file results/TUM/mark_2025_12_07_21_33_59/dataset-room6/gt_rpys.npy \
    #     --raw_file results/TUM/mark_2025_12_07_21_33_59/dataset-room6/imu_rpys.npy \
    #     --orientation_output PLOTS/tt_comparison_plot1.png \
    #     --error_output PLOTS/tt_error_plot1.png \
    #     --error_distribution_output PLOTS/tt_error_distribution_output1 \
    #     --error_cdf_output PLOTS/tt_error_cdf_plot1.png

    #  python compare_orientations.py \
    #     --file1 results/TUM/mark_2025_12_07_21_35_52/dataset-room6/net_rpys.npy \
    #     --file2 results/TUM/mark_2025_12_07_21_33_59/dataset-room6/net_rpys.npy \
    #     --file3 results/TUM/mark_2025_12_07_21_38_25/dataset-room6/net_rpys.npy \
    #     --gt_file results/TUM/mark_2025_12_07_21_33_59/dataset-room6/gt_rpys.npy \
    #     --raw_file results/TUM/mark_2025_12_07_21_33_59/dataset-room6/imu_rpys.npy \
    #     --orientation_output PLOTS/comparison_plot1.png \
    #     --error_output PLOTS/error_plot1.png \
    #     --error_distribution_output PLOTS/error_distribution_output1.png\
    #     --error_cdf_output PLOTS/error_cdf_plot1.png


    #  python compare_orientations.py \
    #     --file1 results/TUM/2026_01_05_12_27_53_offlineSEAttention/dataset-room6/net_rpys.npy \
    #     --file2 results/TUM/2026_01_05_12_47_05_offlineCAMAttention/dataset-room6/net_rpys.npy \
    #     --file3 results/TUM/mark_2025_12_07_21_35_52/dataset-room6/net_rpys.npy \
    #     --file4 results/TUM/mark_2025_12_07_21_38_25/dataset-room6/net_rpys.npy 
    #     --gt_file results/TUM/mark_2025_12_07_21_33_59/dataset-room6/gt_rpys.npy \
    #     --raw_file results/TUM/mark_2025_12_07_21_33_59/dataset-room6/imu_rpys.npy \
    #     --orientation_output PLOTS/test_comparison_plot.png \
    #     --error_output PLOTS/test_error_plot.png \
    #     --error_distribution_output PLOTS/test_error_distribution_output15_1.png\
    #     --error_cdf_output PLOTS/test_error_cdf_plot15_1.png
# +++++++++++++command++++++++++++++=
# file 1:Attention_OFF_2026_01_07_19_00_18/ Attention_OFF_2026_01_07_19_18_45/results/TUM/Attention_OFF_2026_01_07_22_21_18
    # python compare_orientations.py \
    # --file1 results/TUM/Attention_OFF_2026_01_07_19_00_18/dataset-room6/net_rpys.npy \
    # --file2 results/TUM/mark_2025_12_07_21_38_25/dataset-room6/net_rpys.npy \
    # --gt_file results/TUM/mark_2025_12_07_21_33_59/dataset-room6/gt_rpys.npy \
    # --raw_file results/TUM/mark_2025_12_07_21_33_59/dataset-room6/imu_rpys.npy \
    # --orientation_output PLOTS/tt1_comparison_plot1.png \
    # --error_output PLOTS/tt1_error_plot1.png \
    # --error_distribution_output PLOTS/tt1_error_distribution_output1.png \
    # --error_cdf_output PLOTS/tt1_error_cdf_plot1.png


    # python compare_orientations.py \
    # --file1 results/TUM/Attention_OFF_2026_01_07_22_21_18/dataset-room6/net_rpys.npy \
    # --file2 results/TUM/mark_2025_12_07_21_38_25/dataset-room6/net_rpys.npy \
    # --gt_file results/TUM/mark_2025_12_07_21_33_59/dataset-room6/gt_rpys.npy \
    # --raw_file results/TUM/mark_2025_12_07_21_33_59/dataset-room6/imu_rpys.npy \
    # --orientation_output PLOTS/tt1_room6_comparison_plot1.png \
    # --error_output PLOTS/tt1_room6_error_plot1.png \
    # --error_distribution_output PLOTS/tt1_room6_error_distribution_output1.png \
    # --error_cdf_output PLOTS/tt1_room6_error_cdf_plot1.png