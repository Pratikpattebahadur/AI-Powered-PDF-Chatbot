# 📄 AI-Powered PDF Question Answering Chatbot

An AI-powered chatbot that allows users to upload PDF documents and ask questions about their content using natural language.

Built using **Python, Streamlit, LangChain and Google Gemini API**.

## 🚀 Features

- Upload PDF documents.
- Extract text from uploaded PDFs.
- Split document text into smaller chunks.
- Generate text embeddings using HuggingFace.
- Retrieve relevant information using semantic similarity search.
- Generate answers using Google Gemini AI.
- Maintain chat history during the session.
- View document retrieval and response generation time.
- Get answers based on the uploaded PDF content.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | User interface |
| LangChain | PDF loading and text processing |
| Google Gemini API | AI-powered answers |
| HuggingFace | Text embeddings |
| InMemoryVectorStore | Vector storage and similarity search |

## ⚙️ Project Workflow

1. User uploads a PDF document.
2. The application extracts text from the PDF.
3. Extracted text is divided into smaller chunks.
4. HuggingFace generates embeddings for the chunks.
5. Relevant chunks are retrieved based on the user's question.
6. Google Gemini processes the retrieved context.
7. The chatbot generates an answer based on the PDF.

## 📂 Project Structure

```text
AI-Powered-PDF-Chatbot/
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Serenityguy/AI-Powered-PDF-Chatbot.git
```

### 2. Navigate to the project folder

```bash
cd AI-Powered-PDF-Chatbot
```

### 3. Create a virtual environment

```bash
python -m venv env
```

### 4. Activate the environment (Windows)

```bash
env\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Gemini API Key

Create a `.env` file in the project folder and add:

```env
GOOGLE_API_KEY=your_google_gemini_api_key
```

Get your API key from [Google AI Studio](https://aistudio.google.com/apikey).

**Important:** Never upload your `.env` file or API key to GitHub.

### 7. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🧠 Key Concepts

- **Natural Language Processing:** Understanding user questions.
- **Text Embeddings:** Converting text into numerical representations.
- **Semantic Search:** Finding relevant document content.
- **Retrieval-Augmented Generation (RAG):** Providing relevant document context to an AI model before generating an answer.
- **Generative AI:** Generating natural language responses using Google Gemini.

## 🎯 Project Objective

The objective of this project is to build an AI-powered document assistant that makes it easier to understand and retrieve information from PDF documents without manually reading the entire document.

## 👨‍💻 Author

**Pratik Pattebahadur**

B.E. Artificial Intelligence and Data Science

GitHub: [Pratikpattebahadur](https://github.com/Serenityguy)
