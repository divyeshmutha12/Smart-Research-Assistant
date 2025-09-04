# chatapp/views.py
import json
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from .llm_pipeline import ask_agent
from django.shortcuts import render

def home(request):
    return render(request, "index.html")


@csrf_exempt
def chat(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST only"}, status=405)

    try:
        data = json.loads(request.body.decode("utf-8"))
    except Exception:
        return JsonResponse({"error": "Invalid JSON"}, status=400)

    conversation_id = data.get("conversation_id", "default")
    message = data.get("message", "").strip()
    if not message:
        return JsonResponse({"error": "Message is required"}, status=400)

    try:
        answer = ask_agent(conversation_id, message)
        return JsonResponse({"answer": answer})
    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)

