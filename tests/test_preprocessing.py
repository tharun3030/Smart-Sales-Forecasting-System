import sys
import os

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

sys.path.insert(0, PROJECT_ROOT)

from src.data_preprocessing import DataPreprocessor


def test_preprocessing():

    processor = DataPreprocessor()

    df = processor.clean_data()

    assert len(df) > 0