# Advanced Text Summarizer

This project is an advanced text summarization tool that uses Natural Language Processing (NLP) techniques to generate concise summaries of text. It features a modern, responsive UI and multiple summarization models to choose from.

![Advanced Text Summarizer](https://github.com/yourusername/text-summarizer/raw/main/screenshot.png)

## Features

- **Multiple Summarization Models**:
  - T5-Small: Fast and efficient summarization
  - BART-CNN: High-quality summarization (better results but slower)
  - Extractive Summarization: Uses graph-based ranking algorithm without AI

- **Customizable Options**:
  - Adjust maximum and minimum summary length
  - View statistics about the summarization (original word count, summary word count, reduction percentage)

- **Modern User Interface**:
  - Clean, responsive web interface that works on all devices
  - Beautiful design with animations and visual feedback
  - Error handling and validation

## Demo

You can try the live demo [here](https://yourusername.github.io/text-summarizer) or follow the installation instructions below to run it locally.

## Installation

1. Clone this repository:
   ```
   git clone https://github.com/yourusername/text-summarizer.git
   cd text-summarizer
   ```

2. Create and activate a virtual environment (recommended):
   ```
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # macOS/Linux
   python -m venv venv
   source venv/bin/activate
   ```

3. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage

1. Run the application:
   ```
   python app.py
   ```

2. Open your browser and navigate to `http://localhost:5000`

3. Enter the text you want to summarize (minimum 100 words recommended for best results)

4. Select your preferred model and adjust settings

5. Click "Generate Summary" to see the results

## Technical Details

### Models Used

- **T5-Small**: A transformer-based model that's efficient for text summarization tasks
- **BART-CNN**: A state-of-the-art model fine-tuned on CNN news articles for high-quality summarization
- **Extractive Summarizer**: A custom implementation using:
  - TextRank algorithm (similar to PageRank)
  - Cosine similarity for sentence ranking
  - NLTK for text processing

### Implementation

The application is built with:
- **FastAPI**: For the backend API and web server
- **Transformers**: For accessing pre-trained NLP models
- **NLTK**: For text processing in the extractive summarizer
- **HTML/CSS**: Modern, responsive UI with animations

## Deploying to GitHub

### Prerequisites
- Git installed on your machine
- GitHub account
- Python 3.7+ installed

### Step-by-Step GitHub Deployment

1. **Create a new GitHub repository**:
   - Go to [GitHub](https://github.com) and sign in
   - Click the "+" icon in the top right and select "New repository"
   - Name your repository (e.g., "text-summarizer")
   - Add a description (optional)
   - Choose public or private visibility
   - Click "Create repository"

2. **Initialize Git in your local project** (if not already done):
   ```
   git init
   ```

3. **Add your files to Git**:
   ```
   git add .
   ```

4. **Commit your changes**:
   ```
   git commit -m "Initial commit: Text Summarizer application"
   ```

5. **Link your local repository to GitHub**:
   ```
   git remote add origin https://github.com/yourusername/text-summarizer.git
   ```
   (Replace "yourusername" with your actual GitHub username and "text-summarizer" with your repository name)

6. **Push your code to GitHub**:
   ```
   git push -u origin main
   ```
   (Use `git push -u origin master` if your default branch is named "master")

7. **Verify your repository**:
   - Go to your GitHub repository URL to confirm your files were uploaded successfully

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.
- NLTK for natural language processing
- NetworkX for graph-based algorithms

## Project Structure

- `app.py`: Main application file containing the FastAPI server and summarization logic
- `requirements.txt`: List of Python dependencies
- `README.md`: Project documentation

## Future Improvements

- Add support for more languages
- Implement file upload for summarizing documents
- Add more summarization models
- Create a comparison view to see results from multiple models at once