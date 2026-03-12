import os
import time
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

def generate_ads(prompt):
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo-0125",
            messages=[{
                "role": "user",
                "content": f"""Create 5 sports shoe ads about {prompt}:
                - Target: Teen athletes
                - Focus: Comfort and style
                - Tone: Energetic"""
            }],
            temperature=0.7,
            max_tokens=150
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error: {str(e)}"

print("🌟 Sports Shoe Ad Generator 🌟")
user_prompt = input("Describe your shoe features: ")

# Rate limit handling
for attempt in range(3):
    print(f"\nAttempt {attempt+1}/3: Generating...")
    result = generate_ads(user_prompt)
    if "Error" not in result:
        print("\n" + result)
        break
    time.sleep(5)  # Wait 5 seconds between attempts
else:
    print("Failed after 3 attempts. Check billing/network.")