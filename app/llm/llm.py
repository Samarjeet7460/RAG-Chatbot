from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from dotenv import load_dotenv
import logging
from langchain_google_genai import ChatGoogleGenerativeAI
import os

#---------------Loading environment variables---------------------
try:
    load_dotenv()
except Exception as e:
    raise RuntimeError(f"Error while loading the environment variables: {e}")


#---------------initializing model(LLM)---------------------
try:
    model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.5)
except Exception as e:
    logging.error(f"Error while initializing the model: {e}")
    raise RuntimeError(f"Failed to initialize model: {e}")
