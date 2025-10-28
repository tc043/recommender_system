# Movie Recommendation System

This is a movie recommendation system that uses collaborative, content-based, and hybrid filtering techniques.

## Features

* **Collaborative Filtering:** Recommends movies based on the preferences of similar users.
* **Content-Based Filtering:** Recommends movies based on the attributes of the movies themselves.
* **Hybrid Filtering:** Combines both collaborative and content-based filtering to provide more accurate recommendations.

## Installation

To get started, clone the repository and install the required packages:

```bash
pip install scikit-surprise scikit-learn streamlit pandas imdbpy
```

## Usage

### Streamlit App

To run the Streamlit application, navigate to the `Streamlit` directory and run your chosen recommendation model. For example, to run the hybrid model:

```bash
streamlit run Streamlit/Hybrid.py
```

### Jupyter Notebooks

The `JupyterNotebook` directory contains the notebooks used to develop and test the recommendation models.
