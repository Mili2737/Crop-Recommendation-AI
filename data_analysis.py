import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Load Dataset
def load_data():
    data = pd.read_csv("Crop_recommendation.csv")
    return data


# Dataset Information
def dataset_information():
    data = load_data()

    print("First Five Records:")
    print(data.head())

    print("\nLast Five Records:")
    print(data.tail())

    print("\nDataset Shape:")
    print(data.shape)

    print("\nDataset Information:")
    data.info()

    print("\nMissing Values:")
    print(data.isnull().sum())

    print("\nDuplicate Records:")
    print(data.duplicated().sum())

    print("\nStatistical Information:")
    print(data.describe())

    print("\nCrop Distribution:")
    print(data["label"].value_counts())


# Crop Distribution Graph
def crop_distribution():
    data = load_data()

    fig, ax = plt.subplots(figsize=(12, 6))

    sns.countplot(data=data, x="label", ax=ax)

    ax.set_title("Crop Distribution")
    ax.set_xlabel("Crop Name")
    ax.set_ylabel("Number of Records")
    ax.tick_params(axis="x", rotation=90)

    fig.tight_layout()

    return fig


# Correlation Heatmap
def correlation_graph():
    data = load_data()

    fig, ax = plt.subplots(figsize=(10, 7))

    sns.heatmap(
        data.select_dtypes(include="number").corr(),
        annot=True,
        cmap="coolwarm",
        ax=ax
    )

    ax.set_title("Feature Correlation Heatmap")

    fig.tight_layout()

    return fig


# Feature Distribution Graph
def feature_distribution():
    data = load_data()

    axes = data.select_dtypes(include="number").hist(
        bins=20,
        figsize=(12, 8)
    )

    fig = axes[0, 0].figure

    fig.suptitle("Feature Distribution")

    fig.tight_layout()

    return fig


# Main Function
if __name__ == "__main__":

    dataset_information()

    crop_distribution()

    correlation_graph()

    feature_distribution()

    plt.show()