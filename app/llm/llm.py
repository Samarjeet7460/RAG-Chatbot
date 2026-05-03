from langchain_groq import ChatGroq
from dotenv import load_dotenv

#---------------Loading environment variables---------------------
try:
    load_dotenv()
except Exception as e:
    raise RuntimeError(f"Error while loading the environment variables: {e}")


#---------------initializing model(LLM)---------------------
try:
    _model1 = ChatGroq(model="openai/gpt-oss-120b", temperature=0.2)
    _model2 = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.2)

    model = _model1.with_fallbacks([_model2])
except Exception as e:
    raise RuntimeError(f"Failed to initialize model: {e}")