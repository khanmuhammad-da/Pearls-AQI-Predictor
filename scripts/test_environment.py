import sys

import numpy
import pandas
import requests
import yaml


def main():
    print("=" * 60)
    print("Pearls AQI Predictor - Environment Check")
    print("=" * 60)

    print(f"Python:   {sys.version}")
    print(f"NumPy:    {numpy.__version__}")
    print(f"Pandas:   {pandas.__version__}")
    print(f"Requests: {requests.__version__}")

    print("\nEnvironment is working correctly.")


if __name__ == "__main__":
    main()