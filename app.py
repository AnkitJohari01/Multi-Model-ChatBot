from dotenv import load_dotenv
import streamlit as st
import os

# LlamaIndex LLM Providers
from llama_index.llms.groq import Groq
from llama_index.llms.openai import OpenAI
from llama_index.llms.gemini import Gemini

# LlamaIndex Chat Message Format
from llama_index.core.llms import ChatMessage, MessageRole

load_dotenv()


st.set_page_config(
    page_title="Multi-Model Chatbot",
    layout="centered"
)

st.title("🧐 Multi-Model Chatbot")


provider = st.selectbox(
    "Select Provider",
    ["Groq", "Gemini"]
)

# Mapping providers → models
model_dict = {
    "Groq": [
        "llama-3.1-8b-instant",      # ⚡ super fast + free
        "llama-3.3-70b-versatile"    # 🧠 powerful + still free on Groq
    ],
    "Gemini": [
        "gemini-2.5-flash"           # ⚡ free + fast (best choice)
    ]
}

# Model selection based on provider
model = st.selectbox("Select Model", model_dict[provider])


if "chat_history" not in st.session_state:
    # Stores conversation like:
    # [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    st.session_state.chat_history = []


for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Load LLM Dynamically (LlamaIndex)

def load_llm(provider, model):

    # Groq Models
    if provider == "Groq":
        return Groq(
            model=model,
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0.7
        )

    # Gemini Models
    elif provider == "Gemini":
        return Gemini(
            model=model,
            api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0.7
        )


# Initialize selected LLM
llm = load_llm(provider, model)

user_prompt = st.chat_input("Ask something...")


if user_prompt:

    # Display user message instantly
    st.chat_message("user").markdown(user_prompt)

    # Store user message in session history
    st.session_state.chat_history.append({
        "role": "user",
        "content": user_prompt
    })


    messages = []

    # Add system message (fixed behavior)
    messages.append(
        ChatMessage(
            role=MessageRole.SYSTEM,
            content="You are a helpful assistant."
        )
    )

    for msg in st.session_state.chat_history:

        if msg["role"] == "user":
            role = MessageRole.USER
        else:
            role = MessageRole.ASSISTANT

        messages.append(
            ChatMessage(
                role=role,
                content=msg["content"]
            )
        )


    response = llm.chat(messages)

    # Extract assistant reply
    assistant_response = response.message.content

    st.session_state.chat_history.append({
        "role": "assistant",
        "content": assistant_response
    })


    # -------------------------------
    # Display Assistant Response
    # -------------------------------

    with st.chat_message("assistant"):
        st.markdown(assistant_response)