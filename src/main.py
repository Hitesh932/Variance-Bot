from fastapi import FastAPI
from enum import Enum
from fastapi.responses import JSONResponse, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.middleware.base import RequestResponseEndpoint
from starlette.datastructures import UploadFile as StarletteUploadFile
from pydantic import BaseModel, Field
from typing import List, Optional
import time
from src.util.chatbot import call_llm, get_similarity
from src.util.vector_db import initialize_vector_db, get_vector_db
from src.chat_template.chattemp import build_system_prompt

app = FastAPI(title="Variance Bot", version="0.1.0", description="AI Chatbot API")

# ==================== Startup Event ====================
@app.on_event("startup")
async def startup_event():
    """Initialize vector DB on app startup"""
    initialize_vector_db()
    print("✓ Vector DB initialized on startup")

# ==================== Pydantic Models ====================
class Message(BaseModel):
    role: str = Field(..., description="Role of the sender: 'user' or 'system'")
    content: str = Field(..., description="Message content")

class ChatRequest(BaseModel):
    messages: List[Message] = Field(..., description="List of messages in conversation")
    model: Optional[str] = Field(default="ollama/phi4", description="Model name to use")

class ChatRequest2(BaseModel):
    messages: List[Message] = Field(..., description="List of messages in conversation")


class ChatResponse(BaseModel):
    status: str = Field(default="success", description="Response status")
    message: str = Field(..., description="Chatbot response")

# ==================== Vector Search Models ====================
class SimilaritySearchRequest(BaseModel):
    query: str = Field(..., description="Search query")
    k: int = Field(default=3, description="Number of results to return")

class SearchResult(BaseModel):
    chunk: str = Field(..., description="Retrieved document chunk")
    score: float = Field(..., description="Similarity score (0-1)")

class SimilaritySearchResponse(BaseModel):
    status: str = Field(default="success")
    query: str = Field(..., description="Original query")
    results: List[SearchResult] = Field(..., description="List of similar chunks")

class RAGChatRequest(BaseModel):
    messages: List[Message] = Field(..., description="List of messages in conversation")
    model: Optional[str] = Field(default="ollama/phi4", description="Model name to use")
    use_context: bool = Field(default=True, description="Whether to retrieve context from variance.txt")

class RAGChatResponse(BaseModel):
    status: str = Field(default="success")
    message: str = Field(..., description="Chatbot response")
    model: str = Field(..., description="Model used")
    context: Optional[str] = Field(None, description="Retrieved context from variance.txt")

# ==================== Middleware ====================

class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint):
        # Capture request start time
        start_time = time.time()

        # Capture request details
        request_body = {}
        if request.headers.get("content-type", "").startswith("multipart/form-data"):
            # This is a hack becasue fastapi has limitation that once request.form is read in middleware we cannot re-read it again in api
            await request.body() # This is a hack
            form = await request.form()
            request_body = [{"filename": file.filename, "content_type": file.content_type}
                for key, file in form.items() 
                if type(file) == StarletteUploadFile]
            
        else:
            request_body = await request.body()
        query_params = dict(request.query_params)

        # Proceed with request
        response = await call_next(request)

        # Calculate request processing time
        duration = time.time() - start_time

        # Log response details
        response_body = ""
        if hasattr(response, "body_iterator"):
            response_body = b"".join([chunk async for chunk in response.body_iterator])
            response.body_iterator = iter([response_body])  # Recreate iterator for downstream consumption
        
        # Handle request body for logging
        if isinstance(request_body, bytes):
            logged_request_body = request_body.decode('utf-8', errors='replace')
        else:
            logged_request_body = str(request_body)  # Convert dict to string for logging

        log_data = {
            "timestamp": time.time(),
            # "log_index": LOG_INDEX,
            "request": {
                "method": request.method,
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": logged_request_body,
                "query_params": query_params,
            },
            "response": {
                "status_code": response.status_code,
                "headers": dict(response.headers),
                "body": response_body.decode('utf-8', errors='replace'),
            },
            "duration": duration,
        }

        # Send log to OpenObserve
        print(log_data)

        # Return the response
        # return response
        return Response(
            content=response_body,
            status_code=response.status_code,
            headers=dict(response.headers),
            media_type=response.media_type
        )

@app.get("/ping")
def ping():
    return {"message": "pong"}

@app.get("/error")
def error():
    return JSONResponse(status_code=500, content={"message": "Internal Server Error"})

@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/v1/ask", response_model=ChatResponse, tags=["Chat"])
async def ask_endpoint(request: ChatRequest2):
    try:
        result=get_similarity(request.messages)
        print("Similarity Search Results: ", result)
        # Convert Pydantic models to dict for call_llm
        content_parts = [item[0] for item in result]
        context_text = "\n\n".join(content_parts)
        messages_list = [{"role": msg.role, "content": msg.content} for msg in request.messages]
        # Append context to the last user message
        messages_list[-1]["content"] += f"\n\nContext: {context_text}"
        systemprompt = build_system_prompt(context_text)
        messages_list = [
            {"role": "system", "content": systemprompt},
            {"role": "user", "content": messages_list},
        ]
        print ("Final messages sent to LLM: ", messages_list)
        # Call the LLM
        response_content = call_llm(messages_list)
        
        # Return success response
        return ChatResponse(
            status="success",
            message=response_content
        )
    
    except Exception as e:
        # Return error response
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "message": f"Error processing request: {str(e)}"
            }
        )
    