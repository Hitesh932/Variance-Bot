import os
from typing import Optional
from urllib import response
from litellm import completion
from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint,HuggingFaceEmbeddings
from src.util.vector_db import initialize_vector_db, get_vector_db

load_dotenv()
OLLAMA_URL = os.environ.get("OLLAMA_URL","http://localhost:11434/api/generate")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL","http://localhost:11434")
model_name = os.environ.get("MODEL_NAME", "ollama/phi4")
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Who is balaji, in SmartRecon?"}
]


# def call_llm(messages, model_name: Optional[str] = "ollama/phi4"):
#     if not model_name:
#         model_name = os.environ.get("MODEL_NAME", "ollama/phi4")
#     print("Model Name: ", model_name)
#     print("OLLAMA_URL: ", OLLAMA_URL)
#     response = completion(
#         model=model_name, 
#         messages=messages,
#         api_base=OLLAMA_URL,
#         temperature=0.2,
#         seed=12345,
#         max_tokens=10000
#     )
#     print(response)
#     return response.choices[0].message.content
def call_llm(messages):
    llm=HuggingFaceEndpoint(
        model="moonshotai/Kimi-K2.5",
        task="conversational",
        max_new_tokens=512,
        temperature=0.1
    )
    model = ChatHuggingFace(llm=llm)
    response = model.invoke(messages)
    return response.content

def get_similarity(query):
    """Normalize the input and perform a similarity search.

    Accepts:
    - a plain string query
    - a list of Message models or dicts (will prefer the last user message)
    - a single Message model or dict
    Returns a list of (chunk, score) tuples or an empty list on error.
    """
    try:
        # Normalize query to a text string
        text_query = None

        # List of messages (pydantic models or dicts)
        if isinstance(query, list):
            # Try to find the last user message
            last_user = None
            for item in reversed(query):
                if hasattr(item, "role") and getattr(item, "role") == "user" and hasattr(item, "content"):
                    last_user = item.content
                    break
                if isinstance(item, dict) and item.get("role") == "user" and "content" in item:
                    last_user = item["content"]
                    break

            if last_user:
                text_query = last_user
            else:
                # Fallback: join all message contents
                parts = []
                for item in query:
                    if hasattr(item, "content"):
                        parts.append(item.content)
                    elif isinstance(item, dict) and "content" in item:
                        parts.append(item["content"])
                    else:
                        parts.append(str(item))
                text_query = " ".join(parts).strip()

        # Single pydantic model or dict with content
        elif hasattr(query, "content"):
            text_query = query.content
        elif isinstance(query, dict) and "content" in query:
            text_query = query["content"]
        else:
            # Assume it's already a string or convertible to one
            text_query = str(query)

        vector_db = get_vector_db()
        results = vector_db.similarity_search(text_query, k=3)
        return results
    except Exception as e:
        print(f"Error getting similarity: {e}")
        return []
