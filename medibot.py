import os
import streamlit as st

from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

# ──────────────────────────────────────────────
# 🔑 API KEY HANDLING (unchanged)
# ──────────────────────────────────────────────
try:
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    from dotenv import load_dotenv
    load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    st.error("GROQ_API_KEY not found. Please add it to your Streamlit secrets or .env file.")
    st.stop()

DB_FAISS_PATH = "vectorstore/db_faiss"


CUSTOM_PROMPT_TEMPLATE = """
Use the pieces of information provided in the context to answer user's question.
If you dont know the answer, just say that you dont know, dont try to make up an answer.
Dont provide anything out of the given context.

Context: {context}
Question: {question}

Start the answer directly. No small talk please.
"""


def set_custom_prompt(custom_prompt_template):
    prompt = PromptTemplate(
        template=custom_prompt_template,
        input_variables=["context", "question"]
    )
    return prompt


@st.cache_resource
def get_vectorstore():
    embedding_model = HuggingFaceEmbeddings(
        model_name='sentence-transformers/all-MiniLM-L6-v2'
    )
    db = FAISS.load_local(
        DB_FAISS_PATH,
        embedding_model,
        allow_dangerous_deserialization=True
    )
    return db



@st.cache_resource
def get_qa_chain():
    vectorstore = get_vectorstore()
    qa_chain = RetrievalQA.from_chain_type(
        llm=ChatGroq(
            model_name="llama-3.1-8b-instant",
            temperature=0.0,
            groq_api_key=groq_api_key,
        ),
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={'k': 3}),
        return_source_documents=True,
        chain_type_kwargs={
            'prompt': set_custom_prompt(CUSTOM_PROMPT_TEMPLATE)
        }
    )
    return qa_chain

# Takes out filename and page number (if available) from metadata, shows first 300 chars of the chunk, and formats it nicely.
# Shows source documents chunks upto 300 chars each, with filename and page number (if available) extracted from metadata.
# Deduplicates identical chunks from the same source and page to avoid redundancy.
# Markdown format decorations for better readability in Streamlit chat.

def format_source_documents(source_documents):
    """Format source docs into a clean, readable string."""
    if not source_documents:
        return ""

    formatted_parts = []
    seen = set()  # deduplicate identical chunks

    for i, doc in enumerate(source_documents, 1):
        # Extract metadata
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", None)

        # Get a clean snippet (first 300 chars)
        snippet = doc.page_content.strip()
        if len(snippet) > 300:
            snippet = snippet[:300] + "..."

        # Deduplicate
        dedup_key = f"{source}-{page}-{snippet[:100]}"
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        # Format the source entry
        # Extract just the filename from the full path
        filename = os.path.basename(source) if source != "Unknown" else "Unknown"
        page_info = f" | Page {int(page) + 1}" if page is not None else ""

        formatted_parts.append(
            f"**Source {i}:** `{filename}`{page_info}\n"
            f"> {snippet}"
        )

    return "\n\n".join(formatted_parts)


def main():
    
    st.set_page_config(
        page_title="MediBot — Medical Q&A",
        page_icon="🩺",
        layout="centered"
    )
    st.title("🩺 MediBot")
    st.caption("Ask medical questions — answers are grounded in uploaded documents only.")

    with st.sidebar:
        st.header("⚙️ System Info")
        st.markdown(f"""
        - **LLM:** Llama 3.1 8B (via Groq)
        - **Embeddings:** all-MiniLM-L6-v2
        - **Vector Store:** FAISS
        - **Retrieval:** Top-3 chunks
        - **Chain Type:** stuff
        """)

        # Clear chat button
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Chat history
    if 'messages' not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        st.chat_message(message['role']).markdown(message['content'])

    prompt = st.chat_input("Ask a medical question...")
    # Display User  message and store history.
    # Invoke QA chain with the prompt, get response and source documents.
    # Get result and source documents from the response, format the sources nicely.
    # Write the result and sources to the chat, and save the assistant's response in history as well.
    
    if prompt:
        st.chat_message('user').markdown(prompt)
        st.session_state.messages.append({'role': 'user', 'content': prompt})

        try:
            
            qa_chain = get_qa_chain()

            with st.spinner("🔍 Searching documents & generating answer..."):
                response = qa_chain.invoke({'query': prompt})

            result = response["result"]
            source_documents = response["source_documents"]

            formatted_sources = format_source_documents(source_documents)

            result_to_show = result
            if formatted_sources:
                result_to_show += "\n\n---\n\n📚 **Sources:**\n\n" + formatted_sources

            st.chat_message('assistant').markdown(result_to_show)
            st.session_state.messages.append({
                'role': 'assistant',
                'content': result_to_show
            })

        except Exception as e:
            st.error(f"Error: {str(e)}")


if __name__ == "__main__":
    main()