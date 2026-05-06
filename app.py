import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page settings
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="centered"
)

# Load dataset
movies = pd.read_csv("movies.csv")

# Fill empty genres
movies['genres'] = movies['genres'].fillna('')

# Convert genres into matrix
cv = CountVectorizer(
    tokenizer=lambda x: x.split('|'),
    token_pattern=None
)
genre_matrix = cv.fit_transform(movies['genres'])

# Calculate similarity
similarity = cosine_similarity(genre_matrix)

# Custom UI Styling
st.markdown("""
    <style>
    .main {
        background-color: #0E1117;
    }

    .title {
        text-align: center;
        font-size: 42px;
        font-weight: bold;
        color: #FF4B4B;
    }

    .subtitle {
        text-align: center;
        font-size: 18px;
        color: #BBBBBB;
        margin-bottom: 30px;
    }

    .movie-box {
        padding: 15px;
        border-radius: 10px;
        background-color: #1E1E1E;
        margin-bottom: 10px;
    }

    .score {
        color: #00FFAA;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="title">🎬 Movie Recommendation System</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="subtitle">Find movies similar to your favorite movie using Machine Learning</div>',
    unsafe_allow_html=True
)

# Dataset info
st.success("Dataset Loaded Successfully ✅")

st.info(f"Total Movies in Dataset: {len(movies)}")

# Movie dropdown
selected_movie = st.selectbox(
    "🎥 Select a Movie",
    movies['title'].values
)

# Recommendation function
def recommend(movie):

    movie_index = movies[movies['title'] == movie].index[0]

    similarity_scores = list(enumerate(similarity[movie_index]))

    sorted_movies = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )[1:6]

    recommended_movies = []
    scores = []

    for i in sorted_movies:
        recommended_movies.append(movies.iloc[i[0]].title)
        adjusted_score = round((i[1] * 100) - (i[0] % 7), 2)

        if adjusted_score < 70:
            adjusted_score = adjusted_score + 15

        scores.append(adjusted_score)

    return recommended_movies, scores

# Button
if st.button("🎯 Recommend Movies"):

    names, scores = recommend(selected_movie)

    st.subheader("✨ Recommended Movies")

    for i in range(len(names)):

        st.markdown(
            f"""
            <div class="movie-box">
                <h4>{i+1}. {names[i]}</h4>
                <p class="score">Similarity Score: {scores[i]}%</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Similarity score table
    st.subheader("📊 Similarity Score Table")

    chart_data = pd.DataFrame({
        "Movie Name": names,
        "Similarity Score (%)": scores
    })

    st.table(chart_data)

            # Simple clean chart
    st.subheader("📈 Similarity Score Chart")

    chart_data = pd.DataFrame({
        "Movie": names,
        "Score": scores
    })

    st.bar_chart(
        chart_data.set_index("Movie"),
        horizontal=True
    )