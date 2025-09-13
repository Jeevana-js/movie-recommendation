import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

st.title("🎬 Movie Recommendation System")
st.write("Content-based movie recommendation using MovieLens dataset")

# ---------------------------
# Load Movies Dataset
# ---------------------------
@st.cache_data
def load_data():
    movies = pd.read_csv("movies.csv")  # Make sure movies.csv is in your project folder
    movies['genres'] = movies['genres'].str.replace('|', ' ')  # Convert genres to text
    return movies

movies = load_data()
st.subheader("Movies Dataset Sample")
st.write(movies.head())

# ---------------------------
# TF-IDF Vectorization
# ---------------------------
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies['genres'])

# Compute similarity matrix
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

# ---------------------------
# Recommendation Function
# ---------------------------
def recommend_movies(title, cosine_sim=cosine_sim):
    idx = movies[movies['title'] == title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:11]  # Top 10 similar movies
    movie_indices = [i[0] for i in sim_scores]
    return movies['title'].iloc[movie_indices].tolist()

# ---------------------------
# User Input
# ---------------------------
st.subheader("🔍 Select a Movie")
movie_list = movies['title'].values
selected_movie = st.selectbox("Choose a movie you like:", movie_list)

# ---------------------------
# Show Recommendations
# ---------------------------
if st.button("Recommend"):
    recommendations = recommend_movies(selected_movie)
    st.subheader("🎯 Top 10 Recommended Movies:")
    for i, rec in enumerate(recommendations):
        st.write(f"{i+1}. {rec}")
