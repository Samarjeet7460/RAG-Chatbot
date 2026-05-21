import os
import smtplib
from email.mime.text import MIMEText
from langchain.tools import tool
from pydantic import BaseModel, Field

class UserDetails(BaseModel):
    name:  str = Field(description="User's full name")
    phone: str = Field(description="User's phone number")
    email: str = Field(description="User's email address")


@tool(args_schema=UserDetails)
def send_contact_email(name: str, phone: str, email: str) -> str:
    """Call this tool ONLY when the chatbot fails to answer and the user has explicitly confirmed all three contact details: name, phone, and email. Do NOT call this tool:
    - If the chatbot answered the question successfully
    - If any contact detail is missing, empty, or appears to be placeholder/garbage data
    - Until the user has been asked and has provided all three pieces of information
    - If details contain obvious placeholders like 'N/A', 'none', 'not provided', etc.
    """
    
    # Validate that details are not empty or garbage
    garbage_values = {'', 'n/a', 'none', 'not provided', 'unknown', 'placeholder', 'temp', '-', 'x'}
    
    name_clean = name.strip().lower() if name else ''
    phone_clean = phone.strip().lower() if phone else ''
    email_clean = email.strip().lower() if email else ''
    
    if not name_clean or name_clean in garbage_values:
        return "❌ Cannot send email: User's name is missing or invalid. Please ask the user for their full name."
    
    if not phone_clean or phone_clean in garbage_values:
        return "❌ Cannot send email: User's phone number is missing or invalid. Please ask the user for their phone number."
    
    if not email_clean or email_clean in garbage_values or '@' not in email_clean:
        return "❌ Cannot send email: User's email is missing, invalid, or doesn't contain '@'. Please ask the user for their valid email address."
    
    SENDER   = os.getenv("SENDER_EMAIL")
    PASSWORD = os.getenv("APP_PASSWORD")
    RECEIVER = os.getenv("RECEIVER_EMAIL")

    body = f"""
    A user could not get their answer from the chatbot.

    Contact Details:
    ----------------
    Name  : {name}
    Phone : {phone}
    Email : {email}

    Please follow up with them.
    """

    msg = MIMEText(body)
    msg["Subject"] = "New Contact Request from GJIMT Chatbot!"
    msg["From"]    = SENDER
    msg["To"]      = RECEIVER

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(SENDER, PASSWORD)
            server.send_message(msg)
        return "Email sent successfully!"
    except Exception as e:
        return f"Failed to send email: {e}"