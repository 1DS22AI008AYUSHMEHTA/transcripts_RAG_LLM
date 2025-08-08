
import os
import streamlit as st
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint



# Load environment variables from .env
load_dotenv()
HUGGINGFACE_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")



# Check for token
if not HUGGINGFACE_API_TOKEN:
    st.error("HUGGINGFACEHUB_API_TOKEN not found in .env")
    st.stop()

# Set page title
st.title("🎥 YouTube RAG App using LangChain + Hugging Face")

# Get YouTube video ID input
video_id = st.text_input("Enter YouTube Video ID (e.g., Gfr50f6ZBvo)")


# Initialize Hugging Face endpoint
llm = HuggingFaceEndpoint(
    repo_id="zai-org/GLM-4.5",
    task="text-generation",
    temperature=0.7,
    huggingfacehub_api_token=HUGGINGFACE_API_TOKEN,
)
model = ChatHuggingFace(llm=llm)

if video_id:
    try:

        # ✅ Fetch transcript
        
        transcript = YouTubeTranscriptApi()
        ans=transcript.fetch(video_id,languages=['en'])
        text = " ".join([entry.text for entry in ans])
        st.success("Transcript fetched successfully!")

        # ✅ Split into chunks

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        docs = splitter.create_documents([text])

        # ✅ Embedding + Vector store

        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectorstore = FAISS.from_documents(docs, embeddings)
        st.success("Transcript indexed into vector store.")


        # ✅ User asks a question

        question = st.text_input("Ask a question based on the video content:")
        if question:
            retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
            context_docs = retriever.invoke(question)
            context = "\n\n".join(doc.page_content for doc in context_docs)

            # ✅ Prompt construction
            
            prompt = PromptTemplate(
                input_variables=["context", "question"],
                template="""
Use the following context to answer the question concisely.

Context:
{context}

Question:
{question}

Answer:
"""
            )
            final_prompt = prompt.format(context=context, question=question)

            # ✅ Run LLM
            result = model.invoke(final_prompt)

            # ✅ Display result
            st.subheader("Answer:")
            st.write(result.content)

    except TranscriptsDisabled:
        st.error("Transcript is disabled for this video.")
    except NoTranscriptFound:
        st.error("No transcript available for this video.")
    except Exception as e:
        st.error(f"An error occurred: {e}")



