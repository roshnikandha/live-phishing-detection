import numpy as np
import pandas as pd

from src.config import CONSOLIDATED_DATA_FILE, PROCESSED_DATA_DIR
from src.preprocessing.main import preprocess_url
from src.preprocessing.tld import extract_tld


PREPROCESSED_DATA_FILE = PROCESSED_DATA_DIR / "preprocessed_urls.csv"


def preprocess_dataset(
    input_file=CONSOLIDATED_DATA_FILE,
    output_file=PREPROCESSED_DATA_FILE,
):
    """
    Apply the complete URL preprocessing pipeline to the dataset.

    Steps:
    1. Read the consolidated CSV
    2. Clean each URL
    3. Extract 35 numerical features
    4. Extract the public suffix (TLD)
    5. Encode each URL into a fixed-length character sequence
    6. Preserve original dataset columns
    7. Save processed data and character sequences
    """

    df = pd.read_csv(input_file)

    if "url" not in df.columns:
        raise ValueError("Input dataset must contain a 'url' column")

    processed_rows = []
    char_sequences = []

    for url in df["url"]:
        result = preprocess_url(url)
        tld = extract_tld(result["cleaned_url"])
        if not tld:
            tld = "IP_ADDRESS"

        processed_rows.append(
            {
                "cleaned_url": result["cleaned_url"],
                "tld": tld,
                **result["features"],
            }
        )

        char_sequences.append(result["char_sequence"])

    features_df = pd.DataFrame(processed_rows)

    final_df = pd.concat(
        [df.reset_index(drop=True), features_df],
        axis=1,
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Save tabular data
    final_df.to_csv(output_file, index=False)

    # Save character sequences as a NumPy matrix
    char_sequences_array = np.stack(char_sequences)

    char_sequence_file = output_file.with_name(
        f"{output_file.stem}_char_sequences.npy"
    )

    np.save(char_sequence_file, char_sequences_array)

    print(f"Total URLs processed: {len(final_df)}")
    print(f"Numerical features: {len(result['features']) if processed_rows else 0}")
    print(f"Character sequence shape: {char_sequences_array.shape}")
    print(f"TLD column added: {'tld' in final_df.columns}")
    print(f"Processed dataset saved to: {output_file}")
    print(f"Character sequences saved to: {char_sequence_file}")

    return final_df


if __name__ == "__main__":
    preprocess_dataset()
