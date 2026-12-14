import pandas as pd

from src.config import CONSOLIDATED_DATA_FILE, PROCESSED_DATA_DIR
from src.preprocessing.main import preprocess_url


# Output file for the preprocessed dataset
PREPROCESSED_DATA_FILE = (
    PROCESSED_DATA_DIR / "preprocessed_urls.csv"
)


def preprocess_dataset(
    input_file=CONSOLIDATED_DATA_FILE,
    output_file=PREPROCESSED_DATA_FILE,
):
    """
    Apply the URL preprocessing pipeline to the entire consolidated dataset.

    Steps:
    1. Read the consolidated CSV
    2. Preprocess each URL
    3. Preserve original dataset columns
    4. Add cleaned URL and 35 extracted features
    5. Save the resulting dataset
    """

    # Read the consolidated dataset
    df = pd.read_csv(input_file)

    if "url" not in df.columns:
        raise ValueError("Input dataset must contain a 'url' column")

    # Store preprocessing results
    processed_rows = []

    for url in df["url"]:
        result = preprocess_url(url)

        processed_rows.append(
            {
                "cleaned_url": result["cleaned_url"],
                **result["features"],
            }
        )

    # Convert results into a DataFrame
    features_df = pd.DataFrame(processed_rows)

    # Combine original data with extracted features
    final_df = pd.concat(
        [df.reset_index(drop=True), features_df],
        axis=1,
    )

    # Ensure output directory exists
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Save processed dataset
    final_df.to_csv(output_file, index=False)

    print(f"Total URLs processed: {len(final_df)}")
    print(f"Output saved to: {output_file}")

    return final_df


if __name__ == "__main__":
    preprocess_dataset()