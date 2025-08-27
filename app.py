# main.py
# Import necessary libraries
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx  # For making asynchronous API calls
import os
from dotenv import load_dotenv # To load environment variables from a .env file

# Load environment variables from .env file
load_dotenv()

# --- Pydantic Models for Request & Response ---
# These models define the expected data structure for API requests,
# ensuring that incoming data is valid.

class TextGenerationRequest(BaseModel):
    prompt: str

class CodeGenerationRequest(BaseModel):
    requirement: str
    language: str

class BugFixRequest(BaseModel):
    code: str
    language: str

class SummarizeRequest(BaseModel):
    code: str
    language: str

class TestGenerationRequest(BaseModel):
    code: str
    language: str
    
class ClassifyRequest(BaseModel):
    text: str

# --- FastAPI Application Initialization ---
app = FastAPI(
    title="Sustainable Smart City Assistant API (IBM Granite)",
    description="A Python backend providing AI-powered services using IBM Granite models via Hugging Face.",
    version="1.1.0",
)

# --- CORS Middleware ---
# This allows the frontend application (running on a different domain)
# to communicate with this backend API without being blocked by browser security.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods (GET, POST, etc.)
    allow_headers=["*"],  # Allows all headers
)

# --- Environment Variable for API Key ---
# It's best practice to load secrets like API keys from environment variables.
# This code now uses a Hugging Face API Token.
HF_API_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN")
# Using a code-instruct model from the Granite family, suitable for the app's tasks.
MODEL_NAME = "ibm-granite/granite-8b-code-instruct" 
HF_API_URL = f"https://api-inference.huggingface.co/models/{MODEL_NAME}"


# --- Helper Function for Calling Hugging Face Inference API ---
async def call_llm_api(prompt: str):
    """
    An asynchronous helper function to call the Hugging Face Inference API for a model.
    It handles the request formatting, API call, and basic error handling.
    """
    if not HF_API_TOKEN:
        raise HTTPException(status_code=500, detail="HUGGINGFACE_API_TOKEN environment variable not set.")

    headers = {"Authorization": f"Bearer {HF_API_TOKEN}"}
    payload = {"inputs": prompt, "parameters": {"max_new_tokens": 1024}} # Increased token limit

    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            response = await client.post(HF_API_URL, headers=headers, json=payload)
            
            # Handle model loading state on Hugging Face
            if response.status_code == 503:
                estimated_time = response.json().get("estimated_time", "a moment")
                raise HTTPException(status_code=503, detail=f"Model is currently loading, please try again in {estimated_time} seconds.")

            response.raise_for_status()  # Raises an exception for other bad status codes
            
            result = response.json()
            
            # Safely extract the generated text from the response
            generated_text = result[0].get("generated_text")
            if generated_text:
                # The model often returns the prompt along with the result, so we clean it.
                if generated_text.startswith(prompt):
                    return generated_text[len(prompt):].strip()
                return generated_text.strip()
            else:
                raise HTTPException(status_code=500, detail="Invalid response structure from Hugging Face API.")
        except httpx.RequestError as e:
            raise HTTPException(status_code=503, detail=f"Error calling Hugging Face API: {e}")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")


# --- API Endpoints ---

@app.get("/", summary="Health Check")
async def read_root():
    """A simple health check endpoint to confirm the API is running."""
    return {"status": "API is running"}

@app.post("/generate-code", summary="Generate Code from Requirement")
async def generate_code(request: CodeGenerationRequest):
    """
    Endpoint for the Code Generator.
    Takes a natural language requirement and a programming language.
    """
    prompt = f"Generate a complete and well-commented code snippet in {request.language} that satisfies the following functional requirement: \"{request.requirement}\". The code should be self-contained and runnable."
    generated_code = await call_llm_api(prompt)
    return {"code": generated_code}

@app.post("/fix-bugs", summary="Fix Bugs in Code")
async def fix_bugs(request: BugFixRequest):
    """
    Endpoint for the Bug Fixer.
    Takes a block of buggy code and its language.
    """
    prompt = f"Review and fix any bugs in the following {request.language} code. Provide only the corrected, well-commented code inside a single markdown code block.\n\n```{request.language}\n{request.code}\n```"
    fixed_code = await call_llm_api(prompt)
    return {"fixed_code": fixed_code}

@app.post("/summarize-code", summary="Summarize Code")
async def summarize_code(request: SummarizeRequest):
    """
    Endpoint for the Code Summarizer.
    Takes a block of code and its language.
    """
    prompt = f"Provide a concise, high-level summary of what the following {request.language} code does. **Bold** key technical terms, function names, and important concepts.\n\n```{request.language}\n{request.code}\n```"
    summary = await call_llm_api(prompt)
    return {"summary": summary}
    
@app.post("/generate-tests", summary="Generate Unit Tests")
async def generate_tests(request: TestGenerationRequest):
    """
    Endpoint for the Unit Test Generator.
    Takes a block of code and its language to generate test cases.
    """
    prompt = f"Generate comprehensive unit tests for the following {request.language} code. Use standard testing frameworks for the language (e.g., unittest for Python, Jest for JavaScript). Ensure the tests cover edge cases and normal functionality.\n\n```{request.language}\n{request.code}\n```"
    tests = await call_llm_api(prompt)
    return {"tests": tests}

@app.post("/classify-requirements", summary="Classify Software Requirements")
async def classify_requirements(request: ClassifyRequest):
    """
    Endpoint for the Requirement Classifier.
    Classifies text into SDLC phases.
    """
    prompt = f"Given the following software requirements, classify each one into an SDLC phase: 'Requirements Analysis', 'Design', 'Development', 'Testing', or 'Deployment'. **Bold** the SDLC phase for each requirement.\n\nRequirements:\n\"{request.text}\""
    classification = await call_llm_api(prompt)
    return {"classification": classification}

@app.post("/chat", summary="Conversational Chat Assistant")
async def chat(request: TextGenerationRequest):
    """
    Endpoint for the Chat Assistant.
    Takes a user's question about SDLC.
    """
    prompt = f"You are an AI assistant specialized in Software Development Life Cycle (SDLC) concepts. Answer the following question concisely and professionally. **Bold** important keywords and concepts in your answer. Question: \"{request.prompt}\""
    response = await call_llm_api(prompt)
    return {"response": response}
