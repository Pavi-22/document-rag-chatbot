📄 Document RAG Chatbot

An AI-powered chatbot that allows users to upload documents and ask questions about them using a Retrieval-Augmented Generation (RAG) pipeline.

Built using Streamlit, FAISS, SentenceTransformers, and Ollama LLM.

🚀 Features :

   Upload and analyze PDF, TXT, and DOCX files

   Ask natural language questions from documents

   Multi-document support in a single chat

   Automatic document summarization

   Semantic search using FAISS

   Multiple chat sessions with independent history

   Real-time streaming responses with typing animation

🧠 How it works (RAG Pipeline) :

   Documents are uploaded and text is extracted

   Text is split into chunks

   Embeddings are generated using SentenceTransformer
 
   FAISS stores embeddings for semantic retrieval

   User query is converted into embeddings

   Most relevant chunks are retrieved

   Ollama LLM generates response using retrieved context

🛠️ Tech Stack :

Python · Streamlit · FAISS · SentenceTransformers · Ollama (LLaMA3) · PyPDF · python-docx · NumPy

📂 Project Structure :

       app.py

       .gitignore

⚙️ Setup & Run :

       streamlit run app.py

✨ Key Highlights :

  Multi-document reasoning in a single chat

  Independent chat sessions with separate memory

  FAISS-based fast semantic retrieval

  Real-time streaming responses

  Clean and interactive Streamlit UI

🎥 Demo :

https://drive.google.com/file/d/19W904A00_UzURiUUX-FU01sluRC5eQaL/view?usp=drivesdk

👩‍💻 Author

  Pavithra S

💡 Note :

   .env and venv are excluded using .gitignore

   No sensitive credentials are stored in this repository

   Project focuses on local RAG-based document intelligence
