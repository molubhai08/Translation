from sarvamai import SarvamAI
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
import time

load_dotenv()

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
os.environ['GROQ_API_KEY'] = os.getenv("GROQ_API_KEY")

llm = ChatGroq(model="llama-3.3-70b-versatile" , api_key= os.environ['GROQ_API_KEY'])


# Initialize Sarvam AI
sarvam_client = SarvamAI(api_subscription_key=SARVAM_API_KEY)


a  = input("Enter Text : ")

with open('output.txt' , 'w') as file:
    file.write("")

while a != 'exit':

    start = time.time()

    with open('output.txt' , 'a') as file:
        file.write(f'\n{a}')

    response = llm.invoke(a)

    translation = sarvam_client.text.translate(
            input=response.content,
            source_language_code="en-IN",
            target_language_code="hi-IN",
            speaker_gender="Male"
        )
    
    with open('output.txt', 'a', encoding='utf-8') as file:
        file.write(f'\n{translation.translated_text}')
    
    end = time.time()

    print(f'Time Taken = {end - start} seconds')

    
    a  = input("Enter Text : ")
