import os

# Configuration for dataset paths
MOVIE_DATASET_PATH = os.getenv("MOVIE_DATASET_PATH", "TMBD Movie Dataset.csv")
LINKS_DATASET_PATH = os.getenv("LINKS_DATASET_PATH", "links_small.csv")
RATINGS_DATASET_PATH = os.getenv("RATINGS_DATASET_PATH", "ratings_small.csv")
