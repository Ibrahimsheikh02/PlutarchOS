"""Chat / LLM tutor views (slide chatbot, streaming chatbot, history)."""

import pickle
from decimal import Decimal

import openai
from asgiref.sync import sync_to_async
from channels.layers import get_channel_layer
from django.contrib.auth import get_user
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse, StreamingHttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from langchain.callbacks import get_openai_callback
from langchain.chains.question_answering import load_qa_chain
from langchain.chat_models import ChatOpenAI

from ..models import Course, Lecture, Message, Slide_Messages
from .config import openai_api_key


# Chat with LLM
@login_required(login_url='login')
def chat(request, lecture_id):
    lecture = get_object_or_404(Lecture, pk=lecture_id)
    messages = Message.objects.filter(lecture=lecture, user=request.user, is_deleted=False).order_by('-timestamp')[:50][::-1]
    context = {
        'lecture': lecture,
        'messages': messages,
    }
    return render(request, 'chat.html', context)


def create_and_return_message(user, course, lecture, question_body, response_body, is_user_response=True):
    Message.objects.create(user=user, course=course, lecture=lecture, body=question_body, is_user=is_user_response, reply=response_body)


@login_required(login_url='login')
def slides_chatbot(request, lecture_id):
    model = "gpt-4o"
    if request.method == 'POST':
        lecture = Lecture.objects.get(id=lecture_id)
        slides_messages = Slide_Messages.objects.filter(lecture=lecture, user=request.user, is_deleted=False).order_by('-timestamp')[:5][::-1]
        course = Course.objects.get(lecture=lecture)
        message_context = [{"role": "system", "content": "You are a course tutor"}]
        question = request.POST.get('question')
        page_num = request.POST.get('page_number')
        page_num = int(page_num)
        for message in slides_messages:
            message_context.append([{'role': 'user', 'content': message.body}])
            message_context.append([{'role': 'system', 'content': message.reply}])
        message_context.append([{'role': 'user', 'content': question}])
        slides_desciptions = lecture.slides_text
        slide_in_question = slides_desciptions.get(str(page_num), None)
        slide_before_description = slides_desciptions.get(str(page_num - 1), None)
        slide_after_description = slides_desciptions.get(str(page_num + 1), None)

        message_to_send = f"""
You are a course tutor for {course.name}. Students are chatting with you.
Your job is to clarify lecture slides for a lecture titled {lecture.name}.
For context, you are provided with the user's previous interaction.
The question that follows can be a follow up or a new question.
Your job is to use the description of the slides provided to answer the question.
The question relates to slide number {page_num}.
For more context and if possible, you will be provided with details of the slide before
and after the slide in question.
If the user's question
cannot be answered through the slide descriptions provided, please say
"This question cannot be answered." Do not make stuff up and do not go beyond the content provided.
Your previous interaction with the user (you are the system in this conversation) {str(message_context)}.
The description of the slide before: {slide_before_description}.
The description of the slide in question: {slide_in_question}.
The description of the slide after: {slide_after_description}.
The user's new question: {question}.
Try to give short responses unless otherwise specified by the user.
"""
        conversation = [{"role": "user", "content": message_to_send}]
        response = openai.ChatCompletion.create(
            model="gpt-4o",
            messages=conversation,
            max_tokens=300
        )
        response = response['choices'][0]['message']['content']

        Slide_Messages.objects.create(user=request.user, course=course, lecture=lecture, body=question, reply=response)
        request.user.questions_asked += 1
        request.user.save()
        return JsonResponse({'messages': response})


@login_required(login_url='login')
def chatbot_second(request, lecture_id):
    model_name = 'gpt-4-1106-preview'
    input_token_cost = 0.000001
    output_token_cost = 0.000002

    if request.user.can_send_message == False:
        response = 'You have exceeded the rate limit. Please contact the administration'
        create_and_return_message(request.user, lecture.course, lecture, question, response, True)
        messages = Message.objects.filter(lecture=lecture, user=request.user).order_by('-timestamp')[:50]
        context = {'lecture': lecture, 'messages': messages}
        return render(request, 'chat.html', context)

    if request.method == 'POST':
        question = request.POST.get('question')
        lecture = Lecture.objects.get(id=lecture_id)
        course = Course.objects.get(lecture=lecture)

        # Building Context
        previous_messages = Message.objects.filter(lecture=lecture, user=request.user, is_deleted=False).order_by('-timestamp')[:5][::-1]
        conversation = [{"role": "system", "content": "You are a helpful assistant"}]
        for message in previous_messages:
            role = "user" if message.is_user else "Assistant"
            conversation.append({"role": role, "content": message.body})

        previous_messages_content = "You are the 'Assistant' in this conversation.\n"

        for messages in previous_messages:
            previous_messages_content = previous_messages_content + "User: " + messages.body + "\n"
            previous_messages_content = previous_messages_content + "Assistant: " + messages.reply + "\n"

        if lecture.lecture_pdf is not None:
            embeddings = pickle.loads(lecture.embeddings)
            docs = embeddings.similarity_search(question, k=6)

        question_context_slides = f"""
You are a course tutor for {course.name} and you are interacting with a student. \
This question is about a lecture titled {lecture.name}. \
Your job is to answer the user's question by ONLY using the lecture material provided here as documents. \
IT IS VERY IMPORTANT to ensure that you use the documents as much as possible.
The question may be a new question or a follow up. \
For reference, you are provided with the user's previous interaction with you. \
Previous interaction: {previous_messages_content}. \
The user's new question is: {question}\
Again, please answer this question using the lecture material provided. IT IS VERY IMPORTANT.
"""
        # llm = ChatOpenAI(temperature = 0, max_tokens = 500, openai_api_key = openai_api_key,
        #                  model_name = model_name, streaming= True)
        # chain = load_qa_chain(llm = llm, chain_type = "stuff")
        # response = chain.run (input_documents = docs, question = question_context_slides)

        def openai_response_generator():
            llm = ChatOpenAI(temperature=0, max_tokens=500, openai_api_key=openai_api_key,
                            model_name=model_name, streaming=True)
            chain = load_qa_chain(llm=llm, chain_type="stuff")
            response = chain.run(input_documents=docs, question=question_context_slides)
            Message.objects.create(user=request.user, course=course, lecture=lecture, body=question, reply=response)
            messages = JsonResponse({'messages': response})
            yield f"data: {response}\n\n"

        with get_openai_callback() as cb:
            cost = round(Decimal(cb.total_cost), 10)
            completion_tokens = cb.total_tokens - cb.prompt_tokens
            request.user.question_asked_tokens += cb.prompt_tokens
            request.user.completion_tokens += completion_tokens
            request.user.expenditure += cost
            request.user.total_tokens += cb.total_tokens
            request.user.save()
        request.user.questions_asked += 1
        request.user.save()
        # Message.objects.create(user = request.user, course = course, lecture=lecture, body=question, reply = response)
        # messages = JsonResponse( { 'messages': response} )

        # return messages

        return StreamingHttpResponse(openai_response_generator(), content_type="text/event-stream")


def get_previous_messages(lecture, user):
    return list(Message.objects.filter(lecture=lecture, user=user, is_deleted=False).order_by('-timestamp')[:5][::-1])


async def chatbot(request, lecture_id):

    channel_layer = get_channel_layer()
    group_name = f'chat_{lecture_id}'
    model_name = 'gpt-4o'
    input_token_cost = 0.000001
    output_token_cost = 0.000002
    user = await sync_to_async(get_user)(request)

    if user.can_send_message == False:
        response = 'You have exceeded the rate limit. Please contact the administration'
        create_and_return_message(request.user, lecture.course, lecture, question, response, True)
        messages = Message.objects.filter(lecture=lecture, user=request.user).order_by('-timestamp')[:50]
        context = {'lecture': lecture, 'messages': messages}
        return render(request, 'chat.html', context)

    if request.method == 'POST':
        question = request.POST.get('question')
        lecture = await sync_to_async(Lecture.objects.get)(id=lecture_id)
        course = await sync_to_async(Course.objects.get)(lecture=lecture)

        # Building Context
        previous_messages = await sync_to_async(get_previous_messages)(lecture, user)
        conversation = [{"role": "system", "content": "You are a helpful assistant"}]
        for message in previous_messages:
            role = "user" if message.is_user else "Assistant"
            conversation.append({"role": role, "content": message.body})

        previous_messages_content = "You are the 'Assistant' in this conversation.\n"

        for messages in previous_messages:
            previous_messages_content = previous_messages_content + "User: " + messages.body + "\n"
            previous_messages_content = previous_messages_content + "Assistant: " + messages.reply + "\n"

        if lecture.lecture_pdf is not None:
            embeddings = pickle.loads(lecture.embeddings)
            docs = embeddings.similarity_search(question, k=4)  # Updated
            docs_text = ""
            for doc in docs:
                docs_text += doc.page_content

        question_context_slides = f"""
You are a course tutor for {course.name} and you are interacting with a student.
This question is about a lecture titled {lecture.name}.
Your job is to answer the user's question by ONLY using the lecture material provided here as documents.
IT IS VERY IMPORTANT to ensure that you use the documents as much as possible.
The question may be a new question or a follow up.
For reference, you are provided with the user's previous interaction with you.
Previous interaction: {previous_messages_content}.
The user's new question is: {question}
The relevant lecture material is: {docs_text}
Again, please answer this question using the lecture material provided. IT IS VERY IMPORTANT.
"""

        conversation = [{"role": "user", "content": question_context_slides}]
        response = openai.ChatCompletion.create(
            model=model_name,
            messages=conversation,
            max_tokens=800,
            stream=True
        )

        full_response = ""

        for chunk in response:
            choices = chunk.get('choices', [])
            if choices:
                first_choice = choices[0]
                stop_reason = first_choice['finish_reason']
                if isinstance(stop_reason, str) and stop_reason == 'stop':
                    break
                delta = first_choice.get('delta', {})
                content = delta.get('content')
                if content:
                    # Send message to group
                    await channel_layer.group_send(
                        group_name,
                        {
                            'type': 'chat_message',
                            'message': content
                        }
                    )

                    full_response += content

        await sync_to_async(Message.objects.create)(
            user=request.user,
            course=course,
            lecture=lecture,
            body=question,
            reply=full_response
        )

        return JsonResponse({'status': 'success', 'message': 'Message Complete'})


@login_required(login_url='login')
def clear_conversation(request, lecture_id):
    user_messages = Message.objects.filter(user=request.user, lecture=lecture_id)

    for message in user_messages:
        message.is_deleted = True
        message.save()

    return redirect('chat', lecture_id=lecture_id)
