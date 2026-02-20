"""Interactive chatbot using CampusAI API and OpenAI client."""
import os
from dotenv import load_dotenv
from openai import OpenAI


def main():
    """Main function to run the interactive chatbot."""
    load_dotenv()
    CAMPUSAI_API_KEY = os.getenv("CAMPUSAI_API_KEY")
    CAMPUSAI_MODEL = os.getenv("CAMPUSAI_MODEL")
    CAMPUSAI_API_URL = os.getenv("CAMPUSAI_API_URL")

    client = OpenAI(
        api_key=CAMPUSAI_API_KEY,
        base_url=CAMPUSAI_API_URL
    )

    history = [{"role": "system", "content": "You are a helpful assistant."}]

    print("Enter 'exit' to end the session.")
    while True:
        # Prompt the user
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break
        
        history.append({"role": "user", "content": user_input})
        response = client.chat.completions.create(
            model=CAMPUSAI_MODEL,
            messages=history,
            stream=False  # explicitly disable streaming
        )
        reply = response.choices[0].message.content
        print(f"Assistant: {reply}\n" + "-" * 40)
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
