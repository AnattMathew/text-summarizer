from transformers import pipeline
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
import os
from typing import Optional
import nltk
from nltk.tokenize import sent_tokenize
from nltk.corpus import stopwords
from nltk.cluster.util import cosine_distance
import numpy as np
import networkx as nx
import re

# Download necessary NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Initialize models dictionary
models = {
    "t5-small": None,
    "facebook/bart-large-cnn": None,
    "extractive": None  # This is our custom extractive summarizer
}

# Load models on-demand to save memory
def get_model(model_name):
    if model_name == "extractive":
        return None  # Custom extractive summarizer doesn't need a model
    
    if models[model_name] is None:
        models[model_name] = pipeline("summarization", model=model_name)
    
    return models[model_name]

# Custom extractive summarization function
def extractive_summarize(text, num_sentences=3):
    # Clean and tokenize the text
    sentences = sent_tokenize(text)
    
    if len(sentences) <= num_sentences:
        return " ".join(sentences)
    
    # Remove stopwords and clean sentences
    stop_words = set(stopwords.words('english'))
    clean_sentences = []
    for sentence in sentences:
        words = [word.lower() for word in re.split(r'\W+', sentence) if word]
        clean_words = [word for word in words if word not in stop_words]
        clean_sentences.append(clean_words)
    
    # Create similarity matrix
    similarity_matrix = np.zeros((len(sentences), len(sentences)))
    for i in range(len(sentences)):
        for j in range(len(sentences)):
            if i != j:
                similarity_matrix[i][j] = sentence_similarity(clean_sentences[i], clean_sentences[j])
    
    # Use PageRank algorithm to rank sentences
    nx_graph = nx.from_numpy_array(similarity_matrix)
    scores = nx.pagerank(nx_graph)
    
    # Get top sentences
    ranked_sentences = sorted([(scores[i], sentences[i]) for i in range(len(sentences))], reverse=True)
    summary = " ".join([ranked_sentences[i][1] for i in range(min(num_sentences, len(ranked_sentences)))])
    
    return summary

def sentence_similarity(sent1, sent2):
    # If either sentence is empty, return 0
    if not sent1 or not sent2:
        return 0
    
    # Create word vectors
    all_words = list(set(sent1 + sent2))
    vector1 = [0] * len(all_words)
    vector2 = [0] * len(all_words)
    
    # Build the vectors
    for word in sent1:
        vector1[all_words.index(word)] += 1
    for word in sent2:
        vector2[all_words.index(word)] += 1
    
    # Calculate cosine similarity
    return 1 - cosine_distance(vector1, vector2)

app = FastAPI(title="Advanced Text Summarizer")

@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <html>
        <head>
            <title>Advanced Text Summarizer</title>
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap" rel="stylesheet">
            <style>
                :root {
                    --primary-color: #4361ee;
                    --primary-light: #4895ef;
                    --secondary-color: #3f37c9;
                    --accent-color: #4cc9f0;
                    --text-color: #2b2d42;
                    --text-light: #8d99ae;
                    --bg-color: #f8f9fa;
                    --card-color: #ffffff;
                    --border-radius: 12px;
                    --box-shadow: 0 10px 30px rgba(67, 97, 238, 0.1);
                    --transition: all 0.3s ease;
                }
                
                * {
                    margin: 0;
                    padding: 0;
                    box-sizing: border-box;
                }
                
                body {
                    font-family: 'Poppins', sans-serif;
                    background-color: var(--bg-color);
                    color: var(--text-color);
                    line-height: 1.6;
                }
                
                .container {
                    max-width: 1000px;
                    margin: 40px auto;
                    padding: 0 20px;
                }
                
                .card {
                    background: var(--card-color);
                    border-radius: var(--border-radius);
                    box-shadow: var(--box-shadow);
                    padding: 40px;
                    margin-bottom: 30px;
                    transition: var(--transition);
                }
                
                .card:hover {
                    transform: translateY(-5px);
                    box-shadow: 0 15px 35px rgba(67, 97, 238, 0.15);
                }
                
                .header {
                    text-align: center;
                    margin-bottom: 40px;
                }
                
                .logo {
                    font-size: 36px;
                    margin-bottom: 10px;
                    background: linear-gradient(135deg, var(--primary-color), var(--accent-color));
                    -webkit-background-clip: text;
                    -webkit-text-fill-color: transparent;
                    display: inline-block;
                }
                
                h1 {
                    font-size: 32px;
                    font-weight: 700;
                    margin-bottom: 15px;
                    color: var(--primary-color);
                }
                
                .description {
                    color: var(--text-light);
                    font-size: 18px;
                    max-width: 700px;
                    margin: 0 auto 30px;
                }
                
                .input-area {
                    margin-bottom: 30px;
                }
                
                textarea {
                    width: 100%;
                    padding: 20px;
                    font-size: 16px;
                    border: 2px solid #e9ecef;
                    border-radius: var(--border-radius);
                    resize: vertical;
                    min-height: 200px;
                    transition: var(--transition);
                    font-family: 'Poppins', sans-serif;
                }
                
                textarea:focus {
                    outline: none;
                    border-color: var(--primary-light);
                    box-shadow: 0 0 0 3px rgba(72, 149, 239, 0.2);
                }
                
                .options {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                    gap: 25px;
                    margin-bottom: 30px;
                }
                
                .option-group {
                    position: relative;
                }
                
                label {
                    display: block;
                    margin-bottom: 10px;
                    font-weight: 500;
                    color: var(--text-color);
                }
                
                select, input {
                    width: 100%;
                    padding: 15px;
                    border: 2px solid #e9ecef;
                    border-radius: var(--border-radius);
                    font-size: 16px;
                    transition: var(--transition);
                    appearance: none;
                    background-color: white;
                    font-family: 'Poppins', sans-serif;
                }
                
                select {
                    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='24' height='24' viewBox='0 0 24 24' fill='none' stroke='%238d99ae' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='6 9 12 15 18 9'%3E%3C/polyline%3E%3C/svg%3E");
                    background-repeat: no-repeat;
                    background-position: right 15px center;
                    background-size: 20px;
                    padding-right: 45px;
                }
                
                select:focus, input:focus {
                    outline: none;
                    border-color: var(--primary-light);
                    box-shadow: 0 0 0 3px rgba(72, 149, 239, 0.2);
                }
                
                .button-container {
                    text-align: center;
                }
                
                button {
                    background: linear-gradient(135deg, var(--primary-color), var(--secondary-color));
                    color: white;
                    border: none;
                    padding: 16px 32px;
                    font-size: 18px;
                    font-weight: 600;
                    border-radius: var(--border-radius);
                    cursor: pointer;
                    transition: var(--transition);
                    box-shadow: 0 4px 15px rgba(67, 97, 238, 0.3);
                    min-width: 200px;
                }
                
                button:hover {
                    transform: translateY(-2px);
                    box-shadow: 0 8px 20px rgba(67, 97, 238, 0.4);
                }
                
                button:active {
                    transform: translateY(1px);
                }
                
                footer {
                    text-align: center;
                    margin-top: 40px;
                    color: var(--text-light);
                    font-size: 14px;
                }
                
                .features {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                    gap: 25px;
                    margin: 40px 0;
                }
                
                .feature {
                    text-align: center;
                    padding: 25px;
                    border-radius: var(--border-radius);
                    background-color: rgba(255, 255, 255, 0.7);
                    transition: var(--transition);
                }
                
                .feature:hover {
                    transform: translateY(-5px);
                    box-shadow: var(--box-shadow);
                }
                
                .feature-icon {
                    font-size: 36px;
                    margin-bottom: 15px;
                    color: var(--primary-color);
                }
                
                .feature-title {
                    font-weight: 600;
                    margin-bottom: 10px;
                    color: var(--text-color);
                }
                
                .feature-desc {
                    color: var(--text-light);
                    font-size: 14px;
                }
                
                @media (max-width: 768px) {
                    .container {
                        margin: 20px auto;
                    }
                    
                    .card {
                        padding: 25px;
                    }
                    
                    h1 {
                        font-size: 26px;
                    }
                    
                    .description {
                        font-size: 16px;
                    }
                    
                    .options {
                        grid-template-columns: 1fr;
                    }
                }
            </style>
        </head>
        <body>
            <div class="container">
                <div class="card">
                    <div class="header">
                        <div class="logo">📝</div>
                        <h1>Advanced Text Summarizer</h1>
                        <p class="description">
                            This tool uses advanced NLP techniques to generate concise summaries of your text.
                            Choose between different models and customize your summary settings.
                        </p>
                    </div>
                    
                    <div class="features">
                        <div class="feature">
                            <div class="feature-icon">🤖</div>
                            <h3 class="feature-title">Multiple Models</h3>
                            <p class="feature-desc">Choose from T5, BART, or custom extractive summarization</p>
                        </div>
                        <div class="feature">
                            <div class="feature-icon">⚙️</div>
                            <h3 class="feature-title">Customizable</h3>
                            <p class="feature-desc">Adjust summary length to fit your needs</p>
                        </div>
                        <div class="feature">
                            <div class="feature-icon">📊</div>
                            <h3 class="feature-title">Statistics</h3>
                            <p class="feature-desc">Get detailed stats about your summary</p>
                        </div>
                    </div>
                    
                    <form action="/summarize" method="post">
                        <div class="input-area">
                            <textarea name="text" placeholder="Enter your text here (minimum 100 words recommended for best results)..."></textarea>
                        </div>
                        
                        <div class="options">
                            <div class="option-group">
                                <label for="model">Summarization Model:</label>
                                <select name="model" id="model">
                                    <option value="t5-small">T5 Small (Fast)</option>
                                    <option value="facebook/bart-large-cnn">BART CNN (High Quality)</option>
                                    <option value="extractive">Extractive (No AI)</option>
                                </select>
                            </div>
                            
                            <div class="option-group">
                                <label for="max_length">Max Summary Length:</label>
                                <input type="number" name="max_length" id="max_length" value="150" min="50" max="500">
                            </div>
                            
                            <div class="option-group">
                                <label for="min_length">Min Summary Length:</label>
                                <input type="number" name="min_length" id="min_length" value="30" min="10" max="100">
                            </div>
                        </div>
                        
                        <div class="button-container">
                            <button type="submit">Generate Summary</button>
                        </div>
                    </form>
                </div>
                
                <footer>
                    Created for CADL Assessment | Text Summarizer Project
                </footer>
            </div>
        </body>
    </html>
    """

@app.post("/summarize", response_class=HTMLResponse)
async def summarize(
    text: str = Form(...),
    model: str = Form("t5-small"),
    max_length: int = Form(150),
    min_length: int = Form(30)
):
    # Validate inputs
    if not text or len(text.split()) < 10:
        return get_error_page("Please provide more text for summarization (at least 10 words).")
    
    if model not in models:
        return get_error_page("Invalid model selection.")
    
    # Generate summary based on selected model
    try:
        if model == "extractive":
            # Use our custom extractive summarizer
            num_sentences = max(1, min(10, max_length // 20))  # Rough estimate of sentences based on max_length
            summary_text = extractive_summarize(text, num_sentences)
        else:
            # Use transformer model
            summarizer = get_model(model)
            summary = summarizer(text, max_length=max_length, min_length=min_length, do_sample=False)
            summary_text = summary[0]['summary_text']
        
        # Calculate stats
        original_words = len(text.split())
        summary_words = len(summary_text.split())
        reduction_percent = round((1 - (summary_words / original_words)) * 100) if original_words > 0 else 0
        
        return f"""
        <html>
            <head>
                <title>Summary Result</title>
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap" rel="stylesheet">
                <style>
                    :root {{
                        --primary-color: #4361ee;
                        --primary-light: #4895ef;
                        --secondary-color: #3f37c9;
                        --accent-color: #4cc9f0;
                        --text-color: #2b2d42;
                        --text-light: #8d99ae;
                        --bg-color: #f8f9fa;
                        --card-color: #ffffff;
                        --border-radius: 12px;
                        --box-shadow: 0 10px 30px rgba(67, 97, 238, 0.1);
                        --transition: all 0.3s ease;
                    }}
                    
                    * {{
                        margin: 0;
                        padding: 0;
                        box-sizing: border-box;
                    }}
                    
                    body {{
                        font-family: 'Poppins', sans-serif;
                        background-color: var(--bg-color);
                        color: var(--text-color);
                        line-height: 1.6;
                    }}
                    
                    .container {{
                        max-width: 1000px;
                        margin: 40px auto;
                        padding: 0 20px;
                    }}
                    
                    .card {{
                        background: var(--card-color);
                        border-radius: var(--border-radius);
                        box-shadow: var(--box-shadow);
                        padding: 40px;
                        margin-bottom: 30px;
                        transition: var(--transition);
                    }}
                    
                    .card:hover {{
                        transform: translateY(-5px);
                        box-shadow: 0 15px 35px rgba(67, 97, 238, 0.15);
                    }}
                    
                    .header {{
                        text-align: center;
                        margin-bottom: 40px;
                    }}
                    
                    h1 {{
                        font-size: 32px;
                        font-weight: 700;
                        margin-bottom: 15px;
                        color: var(--primary-color);
                        text-align: center;
                    }}
                    
                    h3 {{
                        font-size: 20px;
                        font-weight: 600;
                        margin-bottom: 15px;
                        color: var(--text-color);
                    }}
                    
                    .stats {{
                        display: grid;
                        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
                        gap: 20px;
                        margin: 30px 0;
                    }}
                    
                    .stat-item {{
                        background: linear-gradient(135deg, var(--primary-light), var(--primary-color));
                        padding: 20px;
                        border-radius: var(--border-radius);
                        text-align: center;
                        box-shadow: 0 5px 15px rgba(67, 97, 238, 0.2);
                        transition: var(--transition);
                    }}
                    
                    .stat-item:hover {{
                        transform: translateY(-5px);
                        box-shadow: 0 8px 20px rgba(67, 97, 238, 0.3);
                    }}
                    
                    .stat-value {{
                        font-size: 28px;
                        font-weight: 700;
                        color: white;
                        margin-bottom: 5px;
                    }}
                    
                    .stat-label {{
                        font-size: 14px;
                        color: rgba(255, 255, 255, 0.9);
                        font-weight: 500;
                    }}
                    
                    .result {{
                        background: white;
                        padding: 25px;
                        border-radius: var(--border-radius);
                        margin-bottom: 30px;
                        box-shadow: 0 5px 15px rgba(0, 0, 0, 0.05);
                        border-left: 5px solid var(--primary-color);
                    }}
                    
                    .text-content {{
                        line-height: 1.8;
                        font-size: 16px;
                        color: var(--text-color);
                    }}
                    
                    .model-info {{
                        text-align: center;
                        margin: 30px 0;
                        padding: 15px;
                        background: rgba(76, 201, 240, 0.1);
                        border-radius: var(--border-radius);
                        color: var(--text-light);
                        font-size: 15px;
                    }}
                    
                    .back-button {{
                        display: inline-block;
                        text-decoration: none;
                        color: white;
                        background: linear-gradient(135deg, var(--primary-color), var(--secondary-color));
                        padding: 15px 30px;
                        border-radius: var(--border-radius);
                        font-weight: 600;
                        transition: var(--transition);
                        box-shadow: 0 4px 15px rgba(67, 97, 238, 0.3);
                        text-align: center;
                        margin: 20px auto;
                        display: block;
                        max-width: 250px;
                    }}
                    
                    .back-button:hover {{
                        transform: translateY(-3px);
                        box-shadow: 0 8px 20px rgba(67, 97, 238, 0.4);
                    }}
                    
                    .success-icon {{
                        font-size: 48px;
                        margin-bottom: 15px;
                        display: block;
                    }}
                    
                    @media (max-width: 768px) {{
                        .container {{
                            margin: 20px auto;
                        }}
                        
                        .card {{
                            padding: 25px;
                        }}
                        
                        h1 {{
                            font-size: 26px;
                        }}
                        
                        .stats {{
                            grid-template-columns: 1fr;
                        }}
                    }}
                </style>
            </head>
            <body>
                <div class="container">
                    <div class="card">
                        <div class="header">
                            <span class="success-icon">✅</span>
                            <h1>Summary Generated</h1>
                        </div>
                        
                        <div class="stats">
                            <div class="stat-item">
                                <div class="stat-value">{original_words}</div>
                                <div class="stat-label">Original Words</div>
                            </div>
                            <div class="stat-item">
                                <div class="stat-value">{summary_words}</div>
                                <div class="stat-label">Summary Words</div>
                            </div>
                            <div class="stat-item">
                                <div class="stat-value">{reduction_percent}%</div>
                                <div class="stat-label">Reduction</div>
                            </div>
                        </div>
                        
                        <div class="result">
                            <h3>Summary:</h3>
                            <p class="text-content">{summary_text}</p>
                        </div>
                        
                        <div class="result">
                            <h3>Original Text:</h3>
                            <p class="text-content">{text}</p>
                        </div>
                        
                        <div class="model-info">
                            Model used: {model}
                        </div>
                        
                        <a href="/" class="back-button">🔙 Generate Another Summary</a>
                    </div>
                </div>
            </body>
        </html>
        """
    except Exception as e:
        return get_error_page(f"An error occurred during summarization: {str(e)}")

def get_error_page(error_message):
    return f"""
    <html>
        <head>
            <title>Error</title>
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap" rel="stylesheet">
            <style>
                :root {{
                    --primary-color: #4361ee;
                    --primary-light: #4895ef;
                    --secondary-color: #3f37c9;
                    --accent-color: #4cc9f0;
                    --text-color: #2b2d42;
                    --text-light: #8d99ae;
                    --bg-color: #f8f9fa;
                    --card-color: #ffffff;
                    --error-color: #e63946;
                    --error-light: #ffccd5;
                    --border-radius: 12px;
                    --box-shadow: 0 10px 30px rgba(67, 97, 238, 0.1);
                    --transition: all 0.3s ease;
                }}
                
                * {{
                    margin: 0;
                    padding: 0;
                    box-sizing: border-box;
                }}
                
                body {{
                    font-family: 'Poppins', sans-serif;
                    background-color: var(--bg-color);
                    color: var(--text-color);
                    line-height: 1.6;
                }}
                
                .container {{
                    max-width: 800px;
                    margin: 40px auto;
                    padding: 0 20px;
                }}
                
                .card {{
                    background: var(--card-color);
                    border-radius: var(--border-radius);
                    box-shadow: var(--box-shadow);
                    padding: 40px;
                    margin-bottom: 30px;
                    transition: var(--transition);
                    text-align: center;
                }}
                
                .card:hover {{
                    transform: translateY(-5px);
                    box-shadow: 0 15px 35px rgba(230, 57, 70, 0.15);
                }}
                
                h1 {{
                    font-size: 32px;
                    font-weight: 700;
                    margin-bottom: 20px;
                    color: var(--error-color);
                }}
                
                .error-icon {{
                    font-size: 64px;
                    margin-bottom: 20px;
                    display: block;
                }}
                
                .error-message {{
                    background: var(--error-light);
                    border-left: 5px solid var(--error-color);
                    padding: 20px;
                    margin: 25px 0;
                    border-radius: var(--border-radius);
                    text-align: left;
                    color: var(--text-color);
                    font-size: 16px;
                    line-height: 1.8;
                }}
                
                .back-button {{
                    display: inline-block;
                    text-decoration: none;
                    color: white;
                    background: linear-gradient(135deg, var(--primary-color), var(--secondary-color));
                    padding: 15px 30px;
                    border-radius: var(--border-radius);
                    font-weight: 600;
                    transition: var(--transition);
                    box-shadow: 0 4px 15px rgba(67, 97, 238, 0.3);
                    margin-top: 20px;
                }}
                
                .back-button:hover {{
                    transform: translateY(-3px);
                    box-shadow: 0 8px 20px rgba(67, 97, 238, 0.4);
                }}
                
                @media (max-width: 768px) {{
                    .container {{
                        margin: 20px auto;
                    }}
                    
                    .card {{
                        padding: 25px;
                    }}
                    
                    h1 {{
                        font-size: 26px;
                    }}
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="card">
                    <span class="error-icon">⚠️</span>
                    <h1>Error Occurred</h1>
                    <div class="error-message">
                        {error_message}
                    </div>
                    <a href="/" class="back-button">🔙 Back to Home</a>
                </div>
            </div>
        </body>
    </html>
    """

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5000)
