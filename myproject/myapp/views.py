from django.shortcuts import render
from django.http import JsonResponse
import json
from .chatbot_utils import ask_bot



def chat_api(request):
    if request.method == "POST":
        data = json.loads(request.body)
        question = data.get("question", "")
        answer = ask_bot(question)  # Make sure you have this function
        return JsonResponse({"answer": answer})
    else:
        return JsonResponse({"error": "Only POST allowed"}, status=405)


def home(request):
    return render(request, 'home.html', {'message': 'hello'})
