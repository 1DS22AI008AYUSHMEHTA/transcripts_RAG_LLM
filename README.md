# YouTube RAG App using LangChain + Hugging Face

This is a **Streamlit** web application that performs **Retrieval-Augmented Generation (RAG)** on YouTube video transcripts by combining the power of **LangChain**, **Hugging Face models**, and **YouTube transcript API**.  
It fetches a video's transcript, processes it into searchable chunks, and uses vector embeddings to enable question-answering based on the video content.

---

## Features

- **Fetch YouTube transcripts:** Automatically fetches English transcripts of any YouTube video given its ID.
- **Chunking & indexing:** Splits transcript text into manageable chunks and indexes them using FAISS vector store.
- **Hugging Face embeddings:** Uses `sentence-transformers/all-MiniLM-L6-v2` model to embed transcript chunks.
- **Hugging Face LLM:** Queries the indexed transcript using a large language model hosted on Hugging Face (`zai-org/GLM-4.5`) for natural language question answering.
- **Interactive Streamlit UI:** User-friendly interface for inputting YouTube video IDs and asking questions about the video content.
- **Error handling:** Proper handling when transcripts are disabled or unavailable.

---

## How It Works

1. **User Input:** You provide a YouTube video ID.
2. **Transcript Fetch:** The app fetches the transcript using the `youtube-transcript-api` package.
3. **Text Processing:** The transcript is split into chunks using LangChain's `RecursiveCharacterTextSplitter`.
4. **Embedding:** Chunks are embedded using Hugging Face embeddings and stored in a FAISS vector store.
5. **Querying:** When you ask a question, the app retrieves relevant chunks via vector similarity search.
6. **Answer Generation:** The retrieved context is combined with your question into a prompt template and sent to the Hugging Face large language model endpoint.
7. **Response:** The model's answer is displayed in the app.


