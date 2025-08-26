# app.py
import streamlit as st
import pandas as pd
import numpy as np
import base64
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ===== ADD CUSTOM BACKGROUND =====
def add_bg_from_local(image_file):
    with open(image_file, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read())
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url(data:image/png;base64,{encoded_string.decode()});
            background-size: cover;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# Call the function to add the background
add_bg_from_local('background.jpg')  # This is the name of our Bg image

# ===== MAKE TEXT READABLE ON BACKGROUND =====
# ===== ADD COOL TEXT STYLING =====
st.markdown(
    """
    <style>
    /* Main Title - Vibrant Pink */
    h1 {
        color: #ffffff;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-weight: 700;
        text-align: center;
        text-shadow: 0 0 10px #ff3dac, 0 0 20px #ff3dac, 0 0 30px #ff3dac;
        letter-spacing: 2px;
    }
    
    /* Sub Headers - Electric Blue */
    h2, h3, h4, h5, h6 {
        color: #ffffff;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-weight: 600;
        text-shadow: 0 0 5px #4cc9f0, 0 0 10px #4cc9f0, 0 0 15px #4cc9f0;
    }
    
    /* All Regular Text - Soft Cyan */
    p, div, span, .stMarkdown, .stText, .stWrite {
        color: #f0f8ff !important;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        text-shadow: 0 0 5px #00e6e6, 0 0 8px #00e6e6 !important;
    }
    
    /* Input Labels - Lime Green */
    .stSelectbox label, .stTextInput label, .stNumberInput label, .stSlider label {
        color: #ffffff !important;
        font-weight: 500;
        text-shadow: 0 0 5px #39ff14, 0 0 8px #39ff14 !important;
    }
    
    /* Buttons - Purple */
    .stButton>button {
        color: #ffffff !important;
        font-weight: 600 !important;
        border: 1px solid #8a2be2 !important;
        text-shadow: 0 0 5px #9370db, 0 0 8px #9370db !important;
        box-shadow: 0 0 10px #8a2be2, inset 0 0 5px #9370db !important;
    }
    .stButton>button:hover {
        box-shadow: 0 0 15px #8a2be2, 0 0 20px #9370db, inset 0 0 8px #8a2be2 !important;
    }
    
    /* Success/Result Boxes - Gold */
    .stAlert {
        background-color: rgba(25, 25, 35, 0.9) !important;
        border-left-color: #ffd700 !important;
        color: #fffacd !important;
        text-shadow: 0 0 5px #ffd700, 0 0 8px #ffd700 !important;
    }
    
    /* Metric Cards - Orange */
    [data-testid="metric-container"] {
        background-color: rgba(25, 25, 35, 0.8) !important;
        border: 1px solid #ff8c00 !important;
        color: #ffffff !important;
        text-shadow: 0 0 5px #ff8c00, 0 0 8px #ff8c00 !important;
    }
    [data-testid="metric-container"] label {
        color: #ffffff !important;
        text-shadow: 0 0 5px #ff8c00, 0 0 8px #ff8c00 !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)
# Set the page title and icon that will show in the browser tab
st.set_page_config(page_title="MovieMatch", page_icon="🎬")

# 1. Add a title and description for your app
st.title("🎬 MovieMatch")
st.markdown("**Stuck in a movie rut? Find your next favorite film!**")
st.write("Type the name of a movie you like, and we'll recommend similar ones based on the story.")

# 2. Load your preprocessed data (the brain)
# We use @st.cache_data so Streamlit only runs this once and keeps it in memory, making the app fast!
@st.cache_data
def load_data():
    # Load the dataframe with the embeddings we saved
    df_clean = pd.read_csv('preprocessed_movies.csv')
    # Convert the string of numbers back to a numpy array (Vector)
    df_clean['overview_embedding'] = df_clean['overview_embedding'].apply(lambda x: np.fromstring(x.strip("[]"), sep=' '))
    return df_clean

@st.cache_resource
def load_model():
    # Load the embedding model
    return SentenceTransformer('all-MiniLM-L6-v2')

# Load the data and model
df_clean = load_data()
model = load_model()

# 3. Create a text input box for the user
user_input = st.text_input("**What's a movie you enjoy?**", placeholder="E.g., The Dark Knight, Inception, Toy Story...")

# 4. The recommendation function (same as before)
def recommend_movies(input_movie_title, df, top_n=5):
    if input_movie_title not in df['original_title'].values:
        return None
    input_embedding = df[df['original_title'] == input_movie_title]['overview_embedding'].iloc[0]
    all_embeddings = np.stack(df['overview_embedding'].values)
    similarities = cosine_similarity([input_embedding], all_embeddings).flatten()
    similar_indices = np.argsort(similarities)[::-1][1:top_n+1]
    recommendations = []
    for idx in similar_indices:
        similar_title = df['original_title'].iloc[idx]
        similarity_score = similarities[idx]
        recommendations.append((similar_title, similarity_score))
    return recommendations

# 5. When the user enters a movie, show the results!
if user_input:
    with st.spinner('🤔 Finding the perfect matches for you...'): # Shows a cool spinner while working
        recommendations = recommend_movies(user_input, df_clean)

    if recommendations:
        st.success("Here's what we found!") # Shows a green success box
        for i, (title, score) in enumerate(recommendations, 1):
            # Display each recommendation with a progress bar for the score!
            st.markdown(f"**{i}. {title}**")
            st.progress(score) # The similarity score becomes a visual bar
            st.caption(f"Similarity score: {score:.2%}") # Show score as a percentage
            st.write("") # Add a little space
    else:
        st.error("Sorry, that movie wasn't found in our database. Try another one!") # Shows a red error box