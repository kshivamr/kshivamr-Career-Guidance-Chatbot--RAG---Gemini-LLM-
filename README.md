# 💼 Career Guidance Chatbot (RAG + Gemini LLM)

An **AI-powered Career Guidance Chatbot** built using **Retrieval-Augmented Generation (RAG)** and **Google’s Gemini LLM**, designed to provide personalized career recommendations, skill insights, and role-based learning paths for students and professionals.

This chatbot uses a combination of **LangChain**, **FAISS vector database**, and **Gemini Pro API** to deliver accurate, context-aware answers sourced from curated datasets.

---

## 🚀 Features

- 🧠 **Retrieval-Augmented Generation (RAG)** architecture
  → Combines retrieval-based search with generative responses for accuracy.

- 💬 **Conversational AI using Gemini LLM**
  → Generates detailed, human-like, and context-aware answers.

- 📚 **Custom Career Dataset Integration**
  → Uses curated PDFs, text files, and job guides for data ingestion.

- 🔎 **FAISS Vector Search**
  → Enables fast and semantic similarity search for career-related content.

- 🧩 **Modular Architecture**
  → Separate components for data loading, text splitting, embedding, and query handling.

---

## 🧱 Project Structure

```
Career Guidance Chatbot (RAG + Gemini LLM)/
│
├── 📂 data/
│   ├── career_data.pdf
│   ├── skills_info.txt
│   └── job_guides/
│       ├── data_science.txt
│       ├── cloud_computing.txt
│       ├── ai_ml.txt
│
├── 📂 modules/
│   ├── data_loader.py          # Loads and preprocesses documents
│   ├── embedding_store.py      # Creates and stores FAISS embeddings
│   ├── retriever.py            # Retrieves relevant docs for a query
│   ├── chatbot.py              # Integrates Gemini API + LangChain RAG pipeline
│
├── app.py                      # Main Streamlit or Flask app entry point
├── requirements.txt            # All dependencies
├── README.md                   # Project documentation
└── .env                        # API keys (Gemini, etc.)
```

---

## ⚙️ Tech Stack

| Component           | Technology Used                          |
| ------------------- | ---------------------------------------- |
| **LLM**             | Google Gemini Pro                        |
| **Framework**       | LangChain                                |
| **Embeddings**      | Gemini Embeddings / SentenceTransformers |
| **Vector Database** | FAISS                                    |
| **Frontend**        | Streamlit (optional)                     |
| **Language**        | Python 3.10+                             |
| **Environment**     | Virtualenv / Conda                       |

---

## 🧩 How It Works

1. **Data Ingestion:**
   Custom documents (career guides, skills data, PDFs) are loaded using `data_loader.py`.

2. **Text Splitting & Embedding:**
   Documents are chunked using `RecursiveCharacterTextSplitter` and embedded into vector space using Gemini or OpenAI embeddings.

3. **Vector Storage (FAISS):**
   Embeddings are stored in a FAISS index for efficient semantic retrieval.

4. **RAG Pipeline:**
   On user query, top-matching documents are retrieved and passed to Gemini LLM for context-aware response generation.

5. **Response Generation:**
   Gemini LLM synthesizes final guidance output in conversational form.

---

## 🧑‍💻 Installation & Setup

### 1️⃣ Clone the repository

```bash
git clone https://github.com/<your-username>/career-guidance-chatbot.git
cd career-guidance-chatbot
```

### 2️⃣ Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate      # For Mac/Linux
venv\Scripts\activate         # For Windows
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Add your API key

Create a `.env` file in the project root and add:

```
GEMINI_API_KEY=your_gemini_api_key_here
```

### 5️⃣ Run the app

```bash
python app.py
```

Or, if using Streamlit:

```bash
streamlit run app.py
```

---

## 🎯 Example Queries

> “What skills are required to become a Data Scientist?”
>
> “Suggest me a learning path to transition into Cloud Computing.”
>
> “Which career options suit someone skilled in Python and SQL?”

---

## 📊 Future Enhancements

- 🌍 Add multilingual support using translation models
- 🗂️ Integrate real-time job APIs for live recommendations
- 🧠 Improve retrieval using hybrid search (FAISS + keyword)
- 📱 Deploy on web or mobile with conversational UI

---

## 🧾 License

This project is licensed under the **MIT License**.
Feel free to use and modify it for educational or personal use.

---

## 🙌 Acknowledgments

- [LangChain](https://www.langchain.com/)
- [FAISS](https://faiss.ai/)
- [Google Gemini API](https://ai.google.dev/gemini-api)
- [IBM SkillsBuild for Academia](https://skillsbuild.org/) — for inspiring the problem statement
